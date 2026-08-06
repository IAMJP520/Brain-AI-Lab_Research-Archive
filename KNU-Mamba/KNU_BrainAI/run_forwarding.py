"""
Training/evaluation script for MambaVLA with ResNet18 Spatial Bypass.

ResNet18 layer3 features (spatial information before global avg-pool) are
extracted and concatenated to the global observation tokens, giving the
Mamba backbone a richer spatial signal for action generation.

Spatial bypass pipeline (per camera):
    img  ├── stem → layer1 → layer2 → layer3 ──► spatial_proj → spatial_tok
         └──────────────────────────────────── layer4 → avgpool → global_tok

Both global_tok and spatial_tok are passed as observation tokens to the
Mamba backbone (obs_tok_len = 2 × N_cameras).

Supports standard LIBERO and LIBERO-PRO perturbation benchmarks.
"""

import os
import sys

# Load real wandb before adding project to path (avoids shadowing by local ./wandb log folder)
_project_dir = os.path.dirname(os.path.abspath(__file__))
if _project_dir in sys.path:
    sys.path.remove(_project_dir)
import wandb
from wandb.errors import CommError, UsageError
if _project_dir not in sys.path:
    sys.path.insert(0, _project_dir)

import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as T
import einops

import multiprocessing as mp

try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    pass

os.environ['NUMEXPR_MAX_THREADS'] = '64'

from configs.config import (
    create_config,
    create_libero_object_config,
    create_libero_spatial_config,
    create_libero_goal_config,
    create_libero_10_config,
    create_libero_90_config,
)
from configs.factory import create_trainer, create_simulation, instantiate_from_config
from MambaVLA import MambaVLA

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _replace_bn_with_gn(module: nn.Module) -> None:
    """Replace all BatchNorm2d layers with GroupNorm in-place."""
    from MambaVLA.backbones.resnet.resnets import replace_submodules
    replace_submodules(
        root_module=module,
        predicate=lambda x: isinstance(x, nn.BatchNorm2d),
        func=lambda x: nn.GroupNorm(
            num_groups=x.num_features // 16,
            num_channels=x.num_features,
        ),
    )


# ---------------------------------------------------------------------------
# SpatialBypassResNetEncoder
# ---------------------------------------------------------------------------

class SpatialBypassResNetEncoder(nn.Module):
    """
    ResNet18 encoder with a spatial bypass branch that taps into layer3
    features before global average pooling.

    Returns a tuple (global_vec, spatial_vec) both of shape (B, latent_dim).

    Global path:   stem → layer1 → layer2 → layer3 → layer4 → avgpool → fc
    Spatial path:  stem → layer1 → layer2 → layer3 → spatial_proj
    """

    # ResNet18 channel sizes
    _LAYER3_CHANNELS = 256
    _LAYER4_CHANNELS = 512
    _SPATIAL_MID_CHANNELS = 128
    _SPATIAL_POOL_SIZE = 4  # AdaptiveAvgPool2d target (P×P)

    def __init__(
        self,
        latent_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = False,
    ):
        super().__init__()
        self.latent_dim = latent_dim

        backbone = models.resnet18(pretrained=pretrained)
        children = list(backbone.children())
        # children: [conv1, bn1, relu, maxpool, layer1, layer2, layer3, layer4, avgpool, fc]

        self.stem   = nn.Sequential(*children[:4])  # conv1, bn1, relu, maxpool
        self.layer1 = children[4]
        self.layer2 = children[5]
        self.layer3 = children[6]   # (B, 256, H/16, W/16)  ← bypass tap
        self.layer4 = children[7]
        self.avgpool = children[8]

        # Global path: 512 → latent_dim
        self.global_fc = nn.Linear(self._LAYER4_CHANNELS, latent_dim)

        # Spatial bypass: (B, 256, H/16, W/16) → (B, latent_dim)
        spatial_flat = self._SPATIAL_MID_CHANNELS * self._SPATIAL_POOL_SIZE ** 2
        self.spatial_proj = nn.Sequential(
            nn.Conv2d(self._LAYER3_CHANNELS, self._SPATIAL_MID_CHANNELS, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((self._SPATIAL_POOL_SIZE, self._SPATIAL_POOL_SIZE)),
            nn.Flatten(),
            nn.Linear(spatial_flat, latent_dim),
        )

        if freeze_backbone:
            for mod in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
                for p in mod.parameters():
                    p.requires_grad_(False)

        # Replace BN → GroupNorm for EMA / mixed-precision compatibility
        for mod in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
            _replace_bn_with_gn(mod)

    def _encode(self, x: torch.Tensor):
        """Encode a (B, C, H, W) batch. Returns (global_vec, spatial_vec)."""
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        feat3 = self.layer3(x)                           # (B, 256, H/16, W/16)
        feat4 = self.layer4(feat3)                       # (B, 512, H/32, W/32)

        global_feat = self.avgpool(feat4)                # (B, 512, 1, 1)
        global_feat = torch.flatten(global_feat, 1)      # (B, 512)
        global_vec  = self.global_fc(global_feat)        # (B, latent_dim)

        spatial_vec = self.spatial_proj(feat3)           # (B, latent_dim)
        return global_vec, spatial_vec

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W) or (B, T, C, H, W)
        Returns:
            global_vec:  (B, latent_dim) or (B, T, latent_dim)
            spatial_vec: (B, latent_dim) or (B, T, latent_dim)
        """
        batch_size = x.shape[0]
        time_series = False
        t_steps = 1

        if x.dim() == 5:
            t_steps = x.shape[1]
            x = einops.rearrange(x, 'b t c h w -> (b t) c h w')
            time_series = True

        global_vec, spatial_vec = self._encode(x)

        if time_series:
            global_vec  = einops.rearrange(global_vec,  '(b t) d -> b t d', b=batch_size, t=t_steps)
            spatial_vec = einops.rearrange(spatial_vec, '(b t) d -> b t d', b=batch_size, t=t_steps)

        return global_vec, spatial_vec


# ---------------------------------------------------------------------------
# SpatialBypassMultiImageObsEncoder
# ---------------------------------------------------------------------------

class SpatialBypassMultiImageObsEncoder(nn.Module):
    """
    Multi-camera encoder that uses SpatialBypassResNetEncoder per camera.

    Returns:
        obs_embed:     (B, N_cam, latent_dim)  – global tokens  (→ Mamba backbone)
        spatial_embed: (B, N_cam, latent_dim)  – spatial tokens (→ concatenated to obs)
    """

    def __init__(
        self,
        shape_meta: dict,
        latent_dim: int = 256,
        pretrained: bool = True,
        freeze_backbone: bool = False,
        imagenet_norm: bool = True,
    ):
        super().__init__()

        self.rgb_keys = sorted(
            k for k, v in shape_meta['obs'].items() if v.get('type') == 'rgb'
        )
        self.key_shape_map = {
            k: tuple(v['shape']) for k, v in shape_meta['obs'].items()
        }

        # Independent encoder per camera
        self.encoders = nn.ModuleDict({
            key: SpatialBypassResNetEncoder(
                latent_dim=latent_dim,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone,
            )
            for key in self.rgb_keys
        })

        # Image normalisation (ImageNet stats; input assumed in [0, 1])
        norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transforms = nn.ModuleDict({
            key: nn.Sequential(norm) if imagenet_norm else nn.Identity()
            for key in self.rgb_keys
        })

    def forward(self, obs_dict: dict, lang_cond=None):
        """
        Args:
            obs_dict: dict mapping camera key → image tensor (B, C, H, W)
            lang_cond: ignored (kept for API compatibility)
        Returns:
            obs_embed:     (B, N_cam, latent_dim)
            spatial_embed: (B, N_cam, latent_dim)
        """
        global_feats  = []
        spatial_feats = []

        for key in self.rgb_keys:
            img = obs_dict[key]
            img = self.transforms[key](img)
            g, s = self.encoders[key](img)
            global_feats.append(g)
            spatial_feats.append(s)

        obs_embed     = torch.stack(global_feats,  dim=1)   # (B, N_cam, D)
        spatial_embed = torch.stack(spatial_feats, dim=1)   # (B, N_cam, D)
        return obs_embed, spatial_embed


# ---------------------------------------------------------------------------
# SpatialBypassMambaVLA
# ---------------------------------------------------------------------------

class SpatialBypassMambaVLA(MambaVLA):
    """
    MambaVLA subclass that concatenates spatial bypass tokens to global
    observation tokens before passing to the Mamba backbone.

    Tokens seen by the backbone (per timestep):
        [global_cam0, global_cam1, spatial_cam0, spatial_cam1]
        → obs_tok_len = 2 × N_cameras

    The spatial bypass provides rich spatial-layout information
    (from ResNet18 layer3) that is otherwise discarded by global avg-pool,
    helping the backbone generate spatially-aware actions.
    """

    def _input_embeddings(self, obs_dict: dict):
        if "lang" in obs_dict:
            obs_dict["lang_emb"] = self.language_encoder(obs_dict["lang"]).float()

        lang_embed = obs_dict["lang_emb"]

        if self.cam_names is not None:
            B, T, C, H, W = obs_dict[f"{self.cam_names[0]}_image"].shape
            for camera in self.cam_names:
                obs_dict[f"{camera}_image"] = (
                    obs_dict[f"{camera}_image"].view(B * T, C, H, W)
                )

            # SpatialBypassMultiImageObsEncoder returns a tuple
            obs_embed, spatial_embed = self.img_encoder(obs_dict)
            # obs_embed:     (B*T, N_cam, latent_dim)
            # spatial_embed: (B*T, N_cam, latent_dim)

            # Concatenate along token axis → (B*T, 2*N_cam, latent_dim)
            full_obs_embed = torch.cat([obs_embed, spatial_embed], dim=1)
        else:
            raise NotImplementedError("Only image observations are supported.")

        if self.consider_robot_states and "robot_states" in obs_dict:
            robot_states = self.state_emb(obs_dict["robot_states"])
            full_obs_embed = torch.cat([full_obs_embed, robot_states], dim=1)

        return full_obs_embed, lang_embed


# ---------------------------------------------------------------------------
# Config & model factory helpers
# ---------------------------------------------------------------------------

def apply_spatial_bypass_config(cfg):
    """
    Adjust obs_tok_len in the backbone config to accommodate spatial bypass.
    With N cameras: obs_tok_len = N_cam (global) + N_cam (spatial) = 2 * N_cam.
    If consider_robot_states is True, add 1 extra token for robot state.
    """
    n_cams = len(cfg.camera_names)
    obs_tok_len = n_cams * 2 + (1 if cfg.consider_robot_states else 0)
    cfg.model_cfg.model.backbones.obs_tok_len = obs_tok_len
    log.info(f"  obs_tok_len set to {obs_tok_len} (2 × {n_cams} cameras + {'1 robot_state' if cfg.consider_robot_states else '0 robot_state'})")
    return cfg


def create_spatial_bypass_model(cfg):
    """
    Build SpatialBypassMambaVLA with a SpatialBypassMultiImageObsEncoder.
    The Mamba backbone is initialized with obs_tok_len = 2 * N_cameras,
    so call apply_spatial_bypass_config(cfg) before this function.
    """
    model_config = cfg.model_cfg

    # --- Backbone components (same as factory.create_model) ---------------
    encoder  = instantiate_from_config(model_config.model.backbones.encoder)
    backbone = instantiate_from_config(model_config.model.backbones, encoder=encoder)
    flow_model = instantiate_from_config(model_config.model, backbones=backbone)
    lang_encoder = instantiate_from_config(model_config.language_encoders)

    # --- Spatial bypass encoder -------------------------------------------
    shape_meta = {'obs': cfg.dataset.shape_meta.obs}
    bypass_encoder = SpatialBypassMultiImageObsEncoder(
        shape_meta=shape_meta,
        latent_dim=cfg.latent_dim,
        pretrained=True,
    )

    # --- Assemble SpatialBypassMambaVLA -----------------------------------
    model = SpatialBypassMambaVLA(
        model=flow_model,
        obs_encoders=bypass_encoder,
        language_encoders=lang_encoder,
        optimizer=model_config.optimizer,
        lr_scheduler=model_config.lr_scheduler,
        action_dim=cfg.action_dim,
        perception_seq_len=cfg.perception_seq_len,
        action_seq_len=cfg.action_seq_len,
        cam_names=cfg.camera_names,
        use_lr_scheduler=model_config.use_lr_scheduler,
        consider_robot_states=model_config.consider_robot_states,
        if_film_condition=model_config.if_film_condition,
        device=cfg.device,
        state_dim=cfg.state_dim,
        latent_dim=cfg.latent_dim,
        sampling_steps=cfg.num_sampling_steps,
    )

    model = model.to(cfg.device)
    return model


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def set_seed_everywhere(seed: int):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def init_wandb_logging(cfg, wandb_config: dict):
    wandb_cfg = cfg.wandb

    if not getattr(wandb_cfg, "enabled", True):
        return None

    project = os.getenv("WANDB_PROJECT", wandb_cfg.project)
    entity  = os.getenv("WANDB_ENTITY",  wandb_cfg.entity)
    mode    = os.getenv("WANDB_MODE",    wandb_cfg.mode or "")

    if mode:
        os.environ["WANDB_MODE"] = mode
    if project is None:
        return None

    init_kwargs = {"project": project, "group": cfg.group, "config": wandb_config}
    if entity:
        init_kwargs["entity"] = entity
    if getattr(wandb_cfg, "tags", None):
        init_kwargs["tags"] = wandb_cfg.tags

    try:
        return wandb.init(**init_kwargs)
    except (CommError, UsageError) as err:
        log.warning("W&B init failed (%s); continuing without remote logging.", err)
    except Exception as err:
        log.warning("Unexpected W&B error (%s).", err)

    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(
    benchmark_type: str = "libero_object",
    checkpoint_path: str | None = None,
) -> None:
    """
    Train or evaluate SpatialBypassMambaVLA.

    Args:
        benchmark_type: LIBERO task suite. Supports PRO perturbation suffixes
                        (_swap, _task, _lan, _object, _env, _temp).
        checkpoint_path: Path to a .pth file or directory. If provided,
                         skips training and runs evaluation directly.
    """
    # --- Benchmark resolution ---------------------------------------------
    pro_suffixes       = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]
    base_benchmarks_set = {"libero_object", "libero_spatial", "libero_goal",
                           "libero_10", "libero_90"}

    # Determine base benchmark (guard against name collisions like libero_object_object)
    if benchmark_type in base_benchmarks_set:
        base_benchmark = benchmark_type
        is_pro_task    = False
    else:
        base_benchmark = benchmark_type
        is_pro_task    = False
        for suffix in pro_suffixes:
            if benchmark_type.endswith(suffix):
                candidate = benchmark_type[: -len(suffix)]
                if candidate in base_benchmarks_set:
                    base_benchmark = candidate
                    is_pro_task    = True
                    break

    # --- Configuration ----------------------------------------------------
    _cfg_map = {
        "libero_object":  create_libero_object_config,
        "libero_spatial": create_libero_spatial_config,
        "libero_goal":    create_libero_goal_config,
        "libero_10":      create_libero_10_config,
        "libero_90":      create_libero_90_config,
    }
    cfg = _cfg_map.get(base_benchmark, create_config)()

    # Override for PRO evaluation
    if is_pro_task:
        cfg.dataset.benchmark_type    = benchmark_type
        cfg.simulation.benchmark_type = benchmark_type

    # Adjust backbone to accept spatial bypass tokens
    cfg = apply_spatial_bypass_config(cfg)

    set_seed_everywhere(cfg.seed)

    # --- W&B logging ------------------------------------------------------
    wandb_config = {
        "project":        cfg.wandb.project,
        "entity":         cfg.wandb.entity,
        "group":          cfg.group,
        "seed":           cfg.seed,
        "benchmark_type": benchmark_type,
        "base_benchmark": base_benchmark,
        "is_pro_task":    is_pro_task,
        "epoch":          cfg.epoch,
        "device":         cfg.device,
        # Spatial bypass info
        "encoder_type":   "ResNet18+SpatialBypass",
        "obs_tok_len":    cfg.model_cfg.model.backbones.obs_tok_len,
    }
    run = init_wandb_logging(cfg, wandb_config)

    # --- Output directory -------------------------------------------------
    import datetime
    now      = datetime.datetime.now()
    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H-%M-%S")

    experiment_name = f"{benchmark_type}_spatial_bypass"
    output_root     = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    run_output_dir  = os.path.join(output_root, experiment_name, date_dir, time_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # --- Model & Trainer --------------------------------------------------
    log.info("=" * 60)
    log.info("SpatialBypass ResNet18 – MambaVLA")
    log.info("=" * 60)
    log.info(f"  Benchmark   : {benchmark_type}")
    log.info(f"  Base bench  : {base_benchmark}")
    log.info(f"  Is PRO task : {is_pro_task}")
    log.info(f"  Encoder     : ResNet18 + layer3 spatial bypass")
    log.info(f"  obs_tok_len : {cfg.model_cfg.model.backbones.obs_tok_len}")
    log.info(f"  Checkpoint  : {checkpoint_path}")
    log.info(f"  Output dir  : {run_output_dir}")
    log.info("=" * 60)

    model              = create_spatial_bypass_model(cfg)
    model.working_dir  = run_output_dir

    trainer            = create_trainer(cfg)
    trainer.working_dir = run_output_dir

    model.get_params()
    log.info(f"  img_encoder : {type(model.img_encoder).__name__}")

    # --- Checkpoint or Training -------------------------------------------
    if checkpoint_path is not None:
        model.set_scaler(trainer.scaler)

        if os.path.isfile(checkpoint_path):
            state_dict = torch.load(checkpoint_path, weights_only=True)
            model.load_state_dict(state_dict)
            log.info(f"Loaded checkpoint from file: {checkpoint_path}")
        elif os.path.isdir(checkpoint_path):
            candidates = [
                os.path.join(checkpoint_path, "final_model.pth"),
                os.path.join(checkpoint_path, "model_state_dict.pth"),
            ]
            loaded = False
            for cand in candidates:
                if os.path.isfile(cand):
                    state_dict = torch.load(cand, weights_only=True)
                    model.load_state_dict(state_dict)
                    log.info(f"Loaded checkpoint from directory: {cand}")
                    loaded = True
                    break
            if not loaded:
                raise FileNotFoundError(
                    f"No checkpoint found in {checkpoint_path} "
                    "(looked for final_model.pth, model_state_dict.pth)"
                )
    else:
        log.info("No checkpoint provided – starting training.")
        trainer.main(model)

    # --- Evaluation -------------------------------------------------------
    env_sim = create_simulation(cfg)
    env_sim.get_task_embs(trainer.trainset.tasks)

    log.info(f"Starting evaluation on {benchmark_type} ...")
    env_sim.test_model(model, cfg.model_cfg, epoch=cfg.epoch)

    log.info("Evaluation done.")
    log.info(f"Results saved in {model.working_dir}")

    if run is not None:
        wandb.finish()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    base_benchmarks = ["libero_object", "libero_spatial", "libero_goal",
                       "libero_10", "libero_90"]
    pro_suffixes    = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]

    all_choices = list(base_benchmarks)
    for base in base_benchmarks:
        for suffix in pro_suffixes:
            all_choices.append(base + suffix)

    parser = argparse.ArgumentParser(
        description="Train/Eval MambaVLA with ResNet18 Spatial Bypass (LIBERO-PRO supported)"
    )
    parser.add_argument(
        "--benchmark_type",
        type=str,
        default="libero_object",
        choices=all_choices,
        help="Task suite for training/evaluation (supports PRO suffixes)",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint (.pth file or directory). Skips training if provided.",
    )

    args = parser.parse_args()
    main(
        benchmark_type=args.benchmark_type,
        checkpoint_path=args.checkpoint_path,
    )
