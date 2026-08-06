"""
Main training script using dataclass configuration instead of Hydra.
"""

import os
import sys
import logging
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import einops
import wandb
from wandb.errors import CommError, UsageError

import multiprocessing as mp

# Set multiprocessing start method to 'spawn' to avoid CUDA issues
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    # Already set, ignore
    pass


import os
os.environ['NUMEXPR_MAX_THREADS'] = '64'
# Add the current directory to Python path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config import (
    create_config,
    create_libero_object_config,
    create_libero_spatial_config,
    create_libero_goal_config,
    create_libero_90_config,
    create_libero_10_config,
    # [SPATIAL_FILM]
    create_libero_object_config_with_spatial_film,
    create_libero_spatial_config_with_spatial_film,
    create_libero_goal_config_with_spatial_film,
    create_libero_90_config_with_spatial_film,
    create_libero_10_config_with_spatial_film,
)
from configs.factory import create_model, create_trainer, create_simulation, instantiate_from_config
from MambaVLA import MambaVLA

# Set up logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS] Utility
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
# [SPATIAL_BYPASS] SpatialBypassResNetEncoder
# ---------------------------------------------------------------------------

class SpatialBypassResNetEncoder(nn.Module):
    """
    ResNet18 encoder with a spatial bypass branch that taps into layer3
    features before global average pooling.

    Returns a tuple (global_vec, spatial_vec) both of shape (B, latent_dim).

    Global path:   stem → layer1 → layer2 → layer3 → layer4 → avgpool → fc
    Spatial path:  stem → layer1 → layer2 → layer3 → spatial_proj
    """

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

        self.stem   = nn.Sequential(*children[:4])  # conv1, bn1, relu, maxpool
        self.layer1 = children[4]
        self.layer2 = children[5]
        self.layer3 = children[6]   # (B, 256, H/16, W/16) ← bypass tap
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
# [SPATIAL_BYPASS] SpatialBypassMultiImageObsEncoder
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

        self.encoders = nn.ModuleDict({
            key: SpatialBypassResNetEncoder(
                latent_dim=latent_dim,
                pretrained=pretrained,
                freeze_backbone=freeze_backbone,
            )
            for key in self.rgb_keys
        })

        norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transforms = nn.ModuleDict({
            key: nn.Sequential(norm) if imagenet_norm else nn.Identity()
            for key in self.rgb_keys
        })

    def forward(self, obs_dict: dict, lang_cond=None):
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
# [SPATIAL_BYPASS] SpatialBypassMambaVLA
# ---------------------------------------------------------------------------

class SpatialBypassMambaVLA(MambaVLA):
    """
    MambaVLA subclass that concatenates spatial bypass tokens to global
    observation tokens before passing to the Mamba backbone.

    Tokens seen by the backbone (per timestep):
        [global_cam0, global_cam1, spatial_cam0, spatial_cam1]
        → obs_tok_len = 2 × N_cameras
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

            obs_embed, spatial_embed = self.img_encoder(obs_dict)
            full_obs_embed = torch.cat([obs_embed, spatial_embed], dim=1)
        else:
            raise NotImplementedError("Only image observations are supported.")

        if self.consider_robot_states and "robot_states" in obs_dict:
            robot_states = self.state_emb(obs_dict["robot_states"])
            full_obs_embed = torch.cat([full_obs_embed, robot_states], dim=1)

        return full_obs_embed, lang_embed


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS] Config & model factory helpers
# ---------------------------------------------------------------------------

def apply_spatial_bypass_config(cfg):
    """
    Adjust obs_tok_len, num_global_tokens, num_spatial_tokens in the backbone config.

    Token layout in full_obs_embed:
        [global_cam0, ..., global_camN, spatial_cam0, ..., spatial_camN, robot_state(opt)]

    MambaVLAPolicy splits at num_global_tokens:
        global_states  = tokens[:num_global_tokens]  → Mamba sequence
        spatial_states = tokens[num_global_tokens:]  → FiLM conditioning
                         (includes spatial cams + robot_state if present)

    Note: run.py appends robot_state AFTER spatial tokens (vs run_pro.py which prepends).
          num_global_tokens = N_cam (global camera tokens only).
    """
    n_cams = len(cfg.camera_names)
    num_global = n_cams  # global camera tokens only (robot_state appended after spatial)
    obs_tok_len = n_cams * 2 + (1 if cfg.consider_robot_states else 0)
    bb = cfg.model_cfg.model.backbones
    bb.obs_tok_len        = obs_tok_len
    bb.num_global_tokens  = num_global
    bb.num_spatial_tokens = n_cams
    log.info(
        f"  obs_tok_len={obs_tok_len}  "
        f"num_global_tokens={num_global} ({n_cams} cams)  "
        f"num_spatial_tokens={n_cams}"
        + (f"  +1 robot_state in spatial conditioning" if cfg.consider_robot_states else "")
    )
    return cfg


def create_spatial_bypass_model(cfg):
    """
    Build SpatialBypassMambaVLA with a SpatialBypassMultiImageObsEncoder.
    Call apply_spatial_bypass_config(cfg) before this function.
    """
    model_config = cfg.model_cfg

    encoder    = instantiate_from_config(model_config.model.backbones.encoder)
    backbone   = instantiate_from_config(model_config.model.backbones, encoder=encoder)
    flow_model = instantiate_from_config(model_config.model, backbones=backbone)
    lang_encoder = instantiate_from_config(model_config.language_encoders)

    shape_meta = {'obs': cfg.dataset.shape_meta.obs}
    bypass_encoder = SpatialBypassMultiImageObsEncoder(
        shape_meta=shape_meta,
        latent_dim=cfg.latent_dim,
        pretrained=True,
    )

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

    return model.to(cfg.device)


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS + DINOV2] DINOv2SpatialBypassEncoder
# ---------------------------------------------------------------------------

class DINOv2SpatialBypassEncoder(nn.Module):
    """
    DINOv2 backbone with a spatial bypass branch.

    Global path:  CLS token → Linear(384, latent_dim)
    Spatial path: patch tokens (16×16) → AdaptiveAvgPool2d(4×4) → flatten → Linear(6144, latent_dim)

    Returns a tuple (global_vec, spatial_vec) both of shape (B, latent_dim).
    Mirrors SpatialBypassResNetEncoder interface for drop-in compatibility.

    DINOv2 backbone is optionally frozen (default: True, recommended).
    """

    _DINO_DIM     = 384  # dinov2-small hidden size
    _PATCH_GRID   = 16   # 16×16 patch grid for 224×224 input
    _SPATIAL_POOL = 4    # target pool size (4×4), matching ResNet bypass

    def __init__(
        self,
        latent_dim: int = 256,
        freeze_backbone: bool = True,
        model_name: str = "facebook/dinov2-small",
    ):
        super().__init__()
        try:
            from transformers import Dinov2Model as _Dino
        except ImportError:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

        self.latent_dim      = latent_dim
        self.freeze_backbone = freeze_backbone

        # DINOv2 backbone
        self.backbone = _Dino.from_pretrained(model_name)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        # Global path: CLS token (384) → latent_dim
        self.global_proj = nn.Linear(self._DINO_DIM, latent_dim)

        # Spatial path: patches reshaped to (B, 384, 16, 16)
        #   → AdaptiveAvgPool2d(4×4) → (B, 384, 4, 4)
        #   → flatten → (B, 6144) → Linear → (B, latent_dim)
        _spatial_flat = self._DINO_DIM * self._SPATIAL_POOL ** 2  # 384 * 16 = 6144
        self.spatial_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((self._SPATIAL_POOL, self._SPATIAL_POOL)),
            nn.Flatten(),
            nn.Linear(_spatial_flat, latent_dim),
        )

    def _preprocess_img(self, img: torch.Tensor) -> torch.Tensor:
        """Resize to 224×224 and apply ImageNet normalisation. Expects [0, 1] or [0, 255]."""
        if img.shape[-2:] != (224, 224):
            img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        if img.max() > 1.0:
            img = img / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
        return (img - mean) / std

    def _encode(self, x: torch.Tensor):
        """Encode a (B, C, H, W) batch. Returns (global_vec, spatial_vec)."""
        img_224 = self._preprocess_img(x)  # (B, 3, 224, 224)

        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(pixel_values=img_224)
        else:
            outputs = self.backbone(pixel_values=img_224)

        # last_hidden_state: (B, 257, 384) — index 0 is CLS, 1: are patches
        hidden       = outputs.last_hidden_state
        cls_token    = hidden[:, 0, :]    # (B, 384)
        patch_tokens = hidden[:, 1:, :]   # (B, 256, 384)

        # Global: CLS → latent_dim
        global_vec = self.global_proj(cls_token)  # (B, latent_dim)

        # Spatial: reshape patches to 2D grid, pool, project
        B = x.shape[0]
        patch_map   = patch_tokens.permute(0, 2, 1).reshape(
            B, self._DINO_DIM, self._PATCH_GRID, self._PATCH_GRID
        )  # (B, 384, 16, 16)
        spatial_vec = self.spatial_proj(patch_map)  # (B, latent_dim)

        return global_vec, spatial_vec

    def forward(self, x: torch.Tensor):
        """
        Args:
            x: (B, C, H, W) or (B, T, C, H, W)
        Returns:
            global_vec:  (B, latent_dim) or (B, T, latent_dim)
            spatial_vec: (B, latent_dim) or (B, T, latent_dim)
        """
        batch_size  = x.shape[0]
        time_series = False
        t_steps     = 1

        if x.dim() == 5:
            t_steps     = x.shape[1]
            x           = einops.rearrange(x, 'b t c h w -> (b t) c h w')
            time_series = True

        global_vec, spatial_vec = self._encode(x)

        if time_series:
            global_vec  = einops.rearrange(global_vec,  '(b t) d -> b t d', b=batch_size, t=t_steps)
            spatial_vec = einops.rearrange(spatial_vec, '(b t) d -> b t d', b=batch_size, t=t_steps)

        return global_vec, spatial_vec


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS + DINOV2] DINOv2SpatialBypassMultiImageObsEncoder
# ---------------------------------------------------------------------------

class DINOv2SpatialBypassMultiImageObsEncoder(nn.Module):
    """
    Multi-camera encoder using DINOv2SpatialBypassEncoder.

    DINOv2 backbone is shared across all cameras to avoid duplicating ~89M parameters.

    Returns:
        obs_embed:     (B, N_cam, latent_dim)  – global tokens  (→ Mamba backbone)
        spatial_embed: (B, N_cam, latent_dim)  – spatial tokens (→ concatenated to obs)
    """

    def __init__(
        self,
        shape_meta: dict,
        latent_dim: int = 256,
        freeze_backbone: bool = True,
    ):
        super().__init__()

        self.rgb_keys = sorted(
            k for k, v in shape_meta['obs'].items() if v.get('type') == 'rgb'
        )

        # Single shared backbone across all cameras (memory efficient)
        self.encoder = DINOv2SpatialBypassEncoder(
            latent_dim=latent_dim,
            freeze_backbone=freeze_backbone,
        )

    def forward(self, obs_dict: dict, lang_cond=None):
        global_feats  = []
        spatial_feats = []

        for key in self.rgb_keys:
            img = obs_dict[key]
            g, s = self.encoder(img)
            global_feats.append(g)
            spatial_feats.append(s)

        obs_embed     = torch.stack(global_feats,  dim=1)   # (B, N_cam, D)
        spatial_embed = torch.stack(spatial_feats, dim=1)   # (B, N_cam, D)
        return obs_embed, spatial_embed


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS + DINOV2] Model factory helper
# ---------------------------------------------------------------------------

def create_spatial_bypass_dinov2_model(cfg):
    """
    Build SpatialBypassMambaVLA with DINOv2SpatialBypassMultiImageObsEncoder.
    Call apply_spatial_bypass_config(cfg) before this function.

    Reuses SpatialBypassMambaVLA (generic — works with any bypass encoder that
    returns (obs_embed, spatial_embed)).
    """
    model_config = cfg.model_cfg

    encoder      = instantiate_from_config(model_config.model.backbones.encoder)
    backbone     = instantiate_from_config(model_config.model.backbones, encoder=encoder)
    flow_model   = instantiate_from_config(model_config.model, backbones=backbone)
    lang_encoder = instantiate_from_config(model_config.language_encoders)

    shape_meta     = {'obs': cfg.dataset.shape_meta.obs}
    bypass_encoder = DINOv2SpatialBypassMultiImageObsEncoder(
        shape_meta=shape_meta,
        latent_dim=cfg.latent_dim,
        freeze_backbone=True,
    )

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

    return model.to(cfg.device)


def set_seed_everywhere(seed):
    """Set random seed for reproducibility."""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def init_wandb_logging(cfg, wandb_config):
    """Initialise Weights & Biases logging if enabled in the config."""

    wandb_cfg = cfg.wandb

    if not getattr(wandb_cfg, "enabled", True):
        log.info("W&B logging disabled via configuration; skipping initialisation.")
        return None

    project = os.getenv("WANDB_PROJECT", wandb_cfg.project)
    entity = os.getenv("WANDB_ENTITY", wandb_cfg.entity)
    mode = os.getenv("WANDB_MODE", wandb_cfg.mode or "")

    if mode:
        os.environ["WANDB_MODE"] = mode

    if project is None:
        log.info("No W&B project specified; skipping remote logging.")
        return None

    init_kwargs = {
        "project": project,
        "group": cfg.group,
        "config": wandb_config,
    }

    if entity:
        init_kwargs["entity"] = entity

    if getattr(wandb_cfg, "tags", None):
        init_kwargs["tags"] = wandb_cfg.tags

    try:
        return wandb.init(**init_kwargs)
    except (CommError, UsageError) as err:
        log.warning("W&B initialisation failed (%s); continuing without remote logging.", err)
    except Exception as err:  # noqa: BLE001 - broad catch to keep training running
        log.warning("Unexpected error during W&B initialisation (%s). Continuing without remote logging.", err)

    return None


def main(
    benchmark_type: str = "libero_object",
    checkpoint_path: str | None = None,
    use_spatial_film: bool = False,
    use_spatial_bypass: bool = False,
    use_dinov2: bool = False,
) -> None:
    """
    Main training function.

    Args:
        benchmark_type: The task suite to use ('libero_object', 'libero_spatial', 'libero_goal', 'libero_90', 'libero_10')
        checkpoint_path: Path to checkpoint file or directory. If provided, skips training.
        use_spatial_film: Enable Spatial Token Separation + SpatialFiLM conditioning.
        use_spatial_bypass: Enable spatial bypass (obs_tok_len = 2 × N_cameras).
        use_dinov2: Use DINOv2 as vision encoder instead of ResNet-18.
                    Requires --use_spatial_bypass. Uses CLS token for global path
                    and 4×4-pooled patch tokens for spatial path.
    """

    # Config creators mapping
    config_creators = {
        "libero_object": create_libero_object_config,
        "libero_spatial": create_libero_spatial_config,
        "libero_goal": create_libero_goal_config,
        "libero_90": create_libero_90_config,
        "libero_10": create_libero_10_config,
    }

    # [SPATIAL_FILM] spatial_film config creators mapping
    config_creators_spatial_film = {
        "libero_object": create_libero_object_config_with_spatial_film,
        "libero_spatial": create_libero_spatial_config_with_spatial_film,
        "libero_goal": create_libero_goal_config_with_spatial_film,
        "libero_90": create_libero_90_config_with_spatial_film,
        "libero_10": create_libero_10_config_with_spatial_film,
    }

    # Create configuration based on task suite
    if use_spatial_film:
        if benchmark_type in config_creators_spatial_film:
            cfg = config_creators_spatial_film[benchmark_type]()
        else:
            cfg = create_config()
    elif benchmark_type in config_creators:
        cfg = config_creators[benchmark_type]()
    else:
        cfg = create_config()

    # [SPATIAL_BYPASS] adjust obs_tok_len before model is built
    if use_spatial_bypass:
        cfg = apply_spatial_bypass_config(cfg)

    set_seed_everywhere(cfg.seed)

    # Initialize wandb logger
    wandb_config = {
        "project": cfg.wandb.project,
        "entity": cfg.wandb.entity,
        "group": cfg.group,
        "seed": cfg.seed,
        "benchmark_type": cfg.dataset.benchmark_type,
        "demos_per_task": cfg.dataset.demos_per_task,
        "chunck_size": cfg.chunck_size,
        "perception_seq_len": cfg.perception_seq_len,
        "action_seq_len": cfg.action_seq_len,
        "train_batch_size": cfg.train_batch_size,
        "epoch": cfg.epoch,
        "device": cfg.device,
        "len_embd": cfg.len_embd,
        "latent_dim": cfg.latent_dim,
        "action_dim": cfg.action_dim,
        "state_dim": cfg.state_dim,
        # [SPATIAL_FILM]
        "use_spatial_film": use_spatial_film,
        # [SPATIAL_BYPASS]
        "use_spatial_bypass": use_spatial_bypass,
        # [DINOV2]
        "use_dinov2": use_dinov2,
    }

    run = init_wandb_logging(cfg, wandb_config)

    # Create output directory structure: runs/<benchmark_type>/<YYYYMMDD>/<HHMMSS>/
    import datetime
    now = datetime.datetime.now()
    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H-%M-%S")

    experiment_name = cfg.dataset.benchmark_type
    # [SPATIAL_FILM] reflect in output directory name
    if use_spatial_film:
        experiment_name = f"{experiment_name}_spatial_film"
    # [SPATIAL_BYPASS / DINOV2] reflect in output directory name
    if use_spatial_bypass and use_dinov2:
        experiment_name = f"{experiment_name}_dinov2_bypass"
    elif use_spatial_bypass:
        experiment_name = f"{experiment_name}_spatial_bypass"

    output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    run_output_dir = os.path.join(output_root, experiment_name, date_dir, time_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # [SPATIAL_BYPASS / DINOV2] select model builder
    if use_spatial_bypass and use_dinov2:
        model = create_spatial_bypass_dinov2_model(cfg)
    elif use_spatial_bypass:
        model = create_spatial_bypass_model(cfg)
    else:
        model = create_model(cfg)
    model.working_dir = run_output_dir
    
    # Create trainer and set its working_dir as well
    trainer = create_trainer(cfg)
    trainer.working_dir = run_output_dir
    
    # Get model parameters for logging
    model.get_params()

    # If a checkpoint is provided, load it and skip training
    if checkpoint_path is not None:
        # Set scaler from trainer to ensure inference works
        model.set_scaler(trainer.scaler)

        # Resolve checkpoint: file path or directory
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
                raise FileNotFoundError(f"No checkpoint file found in {checkpoint_path} (looked for final_model.pth, model_state_dict.pth)")
    else:
        # Train the model if no checkpoint provided
        trainer.main(model)
    
    # Create simulation environment
    env_sim = create_simulation(cfg)
    env_sim.get_task_embs(trainer.trainset.tasks)
    
    # Test the model
    env_sim.test_model(model, cfg.model_cfg, epoch=cfg.epoch)
    
    log.info("Training done")
    log.info("state_dict saved in {}".format(model.working_dir))

    if run is not None:
        wandb.finish()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train MambaVLA model")
    parser.add_argument(
        "--benchmark_type", 
        type=str, 
        default="libero_object",
        choices=["libero_object", "libero_spatial", "libero_goal", "libero_90", "libero_10"],
        help="Task suite to use for training"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint (.pth file or directory). If provided, skips training and evaluates with this checkpoint."
    )
    
    parser.add_argument(
        "--use_spatial_film",
        action="store_true",
        help="Enable Spatial Token Separation + SpatialFiLM conditioning."
    )
    parser.add_argument(
        "--use_spatial_bypass",
        action="store_true",
        help="Enable spatial bypass (obs_tok_len = 2 × N_cameras)."
    )
    parser.add_argument(
        "--use_dinov2",
        action="store_true",
        help=(
            "Use DINOv2 as vision encoder instead of ResNet-18. "
            "Requires --use_spatial_bypass. "
            "Global path: CLS token → Linear. "
            "Spatial path: 16×16 patches → AdaptiveAvgPool2d(4×4) → Linear."
        ),
    )

    args = parser.parse_args()
    main(
        args.benchmark_type,
        args.checkpoint_path,
        args.use_spatial_film,
        args.use_spatial_bypass,
        args.use_dinov2,
    )