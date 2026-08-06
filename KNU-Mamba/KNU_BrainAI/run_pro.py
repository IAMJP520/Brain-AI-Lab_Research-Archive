"""
Main training/evaluation script for MambaVLA (Enhanced for LIBERO-PRO).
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
import torch.nn.functional as F
import torchvision.models as models
import torchvision.transforms as T
import einops

import multiprocessing as mp

# Set multiprocessing start method to 'spawn' to avoid CUDA issues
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
    # [SPATIAL_FILM]
    _enable_spatial_film,
    # [BASELINE] disable spatial film for a clean ResNet18+GAP baseline
    _disable_spatial_film,
    # [SPATIAL_FILM_2D]
    _enable_spatial_film_2d,
    # [LANG_ATTN_POOL / SPATIAL_SKIP / SPATIAL_SCALE]
    _enable_lang_attn_pool,
    _enable_spatial_skip,
    _enable_spatial_scale,
    # [ENHANCED_SPATIAL_PROJ]
    _enable_enhanced_spatial_proj,
    # [SPATIAL_DIRECT_BYPASS]
    _enable_spatial_direct_bypass,
    # [SPATIAL_PERSTEP_COND]
    _enable_spatial_perstep_cond,
    # [DIRECT_REGRESSION]
    _enable_direct_regression,
    # [DEEP_ACTION_HEAD]
    _enable_deep_action_head,
)
from configs.factory import create_model, create_trainer, create_simulation, instantiate_from_config
from MambaVLA import MambaVLA
from MambaVLA.policy.policy import SpatialFiLM2D  # [SPATIAL_FILM_2D]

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
                   [SPATIAL_FILM_2D] optionally: → SpatialFiLM2D (before AdaptiveAvgPool2d)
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
        # [SPATIAL_FILM_2D] language-conditioned FiLM on 2D feature map (before GAP)
        use_spatial_film_2d: bool = False,
        lang_dim: int = 512,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.use_spatial_film_2d = use_spatial_film_2d  # [SPATIAL_FILM_2D]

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

        # [SPATIAL_FILM_2D] 2D FiLM layer: applied after spatial_proj[1] (ReLU), before GAP
        if use_spatial_film_2d:
            self.spatial_film_2d = SpatialFiLM2D(
                feature_dim=self._SPATIAL_MID_CHANNELS,
                lang_dim=lang_dim,
                init_scale=0.01,
            )
            log.info(
                f"  [SPATIAL_FILM_2D] enabled: "
                f"feature_dim={self._SPATIAL_MID_CHANNELS}, lang_dim={lang_dim}"
            )

        if freeze_backbone:
            for mod in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
                for p in mod.parameters():
                    p.requires_grad_(False)

        for mod in [self.stem, self.layer1, self.layer2, self.layer3, self.layer4]:
            _replace_bn_with_gn(mod)

    def _encode(self, x: torch.Tensor, lang_emb=None):
        """
        Encode a (B, C, H, W) batch. Returns (global_vec, spatial_vec).

        Args:
            x        : (B, C, H, W) image tensor
            lang_emb : (B, lang_dim) language embedding for SpatialFiLM2D;
                       ignored when use_spatial_film_2d=False or when None
        """
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        feat3 = self.layer3(x)                           # (B, 256, H/16, W/16)
        feat4 = self.layer4(feat3)                       # (B, 512, H/32, W/32)

        global_feat = self.avgpool(feat4)                # (B, 512, 1, 1)
        global_feat = torch.flatten(global_feat, 1)      # (B, 512)
        global_vec  = self.global_fc(global_feat)        # (B, latent_dim)

        # [SPATIAL_FILM_2D] step-by-step through spatial_proj with FiLM2D before GAP
        if self.use_spatial_film_2d and lang_emb is not None:
            sp = self.spatial_proj[0](feat3)             # Conv2d(256→128)  (B, 128, H', W')
            sp = self.spatial_proj[1](sp)                # ReLU             (B, 128, H', W')
            sp = self.spatial_film_2d(sp, lang_emb)      # SpatialFiLM2D    (B, 128, H', W')
            sp = self.spatial_proj[2](sp)                # AdaptiveAvgPool  (B, 128, P, P)
            sp = self.spatial_proj[3](sp)                # Flatten          (B, 128*P*P)
            sp = self.spatial_proj[4](sp)                # Linear           (B, latent_dim)
            spatial_vec = sp
        else:
            spatial_vec = self.spatial_proj(feat3)       # (B, latent_dim)

        return global_vec, spatial_vec

    def forward(self, x: torch.Tensor, lang_emb=None):
        """
        Args:
            x        : (B, C, H, W) or (B, T, C, H, W)
            lang_emb : (B, lang_dim) language embedding; used only when
                       use_spatial_film_2d=True. Pass None to disable FiLM2D.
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
            # [SPATIAL_FILM_2D] expand lang_emb to match (B*T, lang_dim)
            if lang_emb is not None:
                if lang_emb.dim() == 3:
                    lang_emb = lang_emb[:, 0, :]          # (B, lang_dim)
                lang_emb = einops.repeat(lang_emb, 'b d -> (b t) d', t=t_steps)

        global_vec, spatial_vec = self._encode(x, lang_emb=lang_emb)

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
        # [SPATIAL_FILM_2D] pass-through to each SpatialBypassResNetEncoder
        use_spatial_film_2d: bool = False,
        lang_dim: int = 512,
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
                use_spatial_film_2d=use_spatial_film_2d,  # [SPATIAL_FILM_2D]
                lang_dim=lang_dim,                         # [SPATIAL_FILM_2D]
            )
            for key in self.rgb_keys
        })

        norm = T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transforms = nn.ModuleDict({
            key: nn.Sequential(norm) if imagenet_norm else nn.Identity()
            for key in self.rgb_keys
        })

    def forward(self, obs_dict: dict, lang_cond=None):
        """
        Args:
            obs_dict  : dict of camera observations (already flat: B*T, C, H, W)
            lang_cond : (B, lang_dim) or (B*T, lang_dim) language embedding;
                        forwarded to each SpatialBypassResNetEncoder for FiLM2D.
                        Ignored if use_spatial_film_2d=False.
        """
        global_feats  = []
        spatial_feats = []

        # [SPATIAL_FILM_2D] ensure lang_cond has batch dim matching images (B*T)
        lang_emb = None
        if lang_cond is not None:
            first_img = obs_dict[self.rgb_keys[0]]
            bt = first_img.shape[0]
            lc = lang_cond
            if lc.dim() == 3:
                lc = lc[:, 0, :]               # (B, lang_dim)
            if lc.shape[0] != bt and bt % lc.shape[0] == 0:
                t = bt // lc.shape[0]
                lc = einops.repeat(lc, 'b d -> (b t) d', t=t)
            lang_emb = lc                      # (B*T, lang_dim)

        for key in self.rgb_keys:
            img = obs_dict[key]
            img = self.transforms[key](img)
            g, s = self.encoders[key](img, lang_emb=lang_emb)  # [SPATIAL_FILM_2D]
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

            # [SPATIAL_FILM_2D] always pass lang_embed; encoder uses it only when
            # use_spatial_film_2d=True (backward-compatible: ignored if False)
            obs_embed, spatial_embed = self.img_encoder(obs_dict, lang_embed)

            # [SPATIAL_BYPASS] token layout:
            #   [robot_state(opt), global_cam0, global_cam1, spatial_cam0, spatial_cam1]
            #   robot_state를 앞에 배치 → MambaVLAPolicy의 global/spatial 분리 시
            #   spatial_states = states[:, num_global_tokens:] 에 robot_state 미포함
            if self.consider_robot_states and "robot_states" in obs_dict:
                robot_states = self.state_emb(obs_dict["robot_states"])
                full_obs_embed = torch.cat([robot_states, obs_embed, spatial_embed], dim=1)
            else:
                full_obs_embed = torch.cat([obs_embed, spatial_embed], dim=1)
        else:
            raise NotImplementedError("Only image observations are supported.")

        return full_obs_embed, lang_embed


# ---------------------------------------------------------------------------
# [SPATIAL_BYPASS] Config & model factory helpers
# ---------------------------------------------------------------------------

def apply_spatial_bypass_config(cfg):
    """
    Adjust obs_tok_len and num_global_tokens in the backbone config.

    Token layout (in full_obs_embed):
        [robot_state(opt), global_cam0, ..., global_camN, spatial_cam0, ..., spatial_camN]

    MambaVLAPolicy splits at num_global_tokens:
        global_states  = tokens[:num_global_tokens]  → Mamba sequence
        spatial_states = tokens[num_global_tokens:]  → FiLM conditioning (visual only)

    num_global_tokens = N_cam (global) + 1 if robot_state (앞에 배치)
    obs_tok_len       = num_global_tokens + N_cam (spatial)
    """
    n_cams = len(cfg.camera_names)
    has_robot = cfg.consider_robot_states
    num_global = n_cams + (1 if has_robot else 0)   # robot_state + global cams
    obs_tok_len = num_global + n_cams                 # + spatial cams

    bb = cfg.model_cfg.model.backbones
    bb.obs_tok_len       = obs_tok_len
    bb.num_global_tokens = num_global
    bb.num_spatial_tokens = n_cams

    log.info(
        f"  obs_tok_len={obs_tok_len}  "
        f"num_global_tokens={num_global} (robot+{n_cams}cams)  "
        f"num_spatial_tokens={n_cams}"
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
    # [SPATIAL_FILM_2D] read flag from backbone config
    use_spatial_film_2d = getattr(model_config.model.backbones, 'use_spatial_film_2d', False)
    bypass_encoder = SpatialBypassMultiImageObsEncoder(
        shape_meta=shape_meta,
        latent_dim=cfg.latent_dim,
        pretrained=True,
        use_spatial_film_2d=use_spatial_film_2d,  # [SPATIAL_FILM_2D]
        lang_dim=cfg.lang_emb_dim,                # [SPATIAL_FILM_2D]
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
# [LANG_ATTN_POOL] Language-Guided Attention Pooling
# ---------------------------------------------------------------------------

class LanguageGuidedAttentionPool(nn.Module):
    """
    AdaptiveAvgPool2d를 대체하는 cross-attention 기반 pooling.

    Language embedding을 query로, DINOv2 patch tokens를 key/value로 사용해
    target object 관련 patch에 선택적으로 attention → 위치 정보 보존.

    물체 위치 변화 → attention 분포 변화 → spatial_vec 변화
    → FiLM conditioning 변화 → 다른 action 생성

    cold-start: Xavier uniform init (PyTorch 기본값 그대로) — 충분히 안정적.
    """

    def __init__(
        self,
        patch_dim: int = 384,    # DINOv2-small hidden dim
        lang_dim: int = 512,     # CLIP output dim (raw, before MambaVLAPolicy projection)
        output_dim: int = 256,   # latent_dim
        num_heads: int = 4,
    ):
        super().__init__()
        # language → patch_dim projection (query용)
        self.lang_proj = nn.Linear(lang_dim, patch_dim)
        # multi-head cross-attention: lang가 어떤 patch를 볼지 결정
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=patch_dim, num_heads=num_heads, batch_first=True
        )
        self.out_proj = nn.Linear(patch_dim, output_dim)
        self.norm = nn.LayerNorm(patch_dim)
        log.info(
            f"  [LANG_ATTN_POOL] LanguageGuidedAttentionPool: "
            f"patch_dim={patch_dim}, lang_dim={lang_dim}, "
            f"output_dim={output_dim}, num_heads={num_heads}"
        )

    def forward(
        self,
        patch_tokens: torch.Tensor,
        lang_emb: torch.Tensor,
    ):
        """
        Args:
            patch_tokens : (B, N_patches, patch_dim)  e.g. (B, 256, 384)
            lang_emb     : (B, lang_dim)               e.g. (B, 512)
        Returns:
            out          : (B, output_dim)
            attn_weights : (B, 1, N_patches)  — for heatmap visualisation
        """
        # lang → query (B, 1, patch_dim)
        query = self.lang_proj(lang_emb).unsqueeze(1)
        # cross-attention
        attn_out, attn_weights = self.cross_attn(
            query=query, key=patch_tokens, value=patch_tokens
        )  # attn_out: (B, 1, patch_dim), attn_weights: (B, 1, N_patches)
        # squeeze + norm + project
        attn_out = self.norm(attn_out.squeeze(1))   # (B, patch_dim)
        out = self.out_proj(attn_out)               # (B, output_dim)
        return out, attn_weights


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
    Note: SpatialFiLM2D is not applicable to DINOv2 (no 2D CNN feature map).
          Language conditioning is handled downstream via SpatialFiLM in the policy.
    """

    _DINO_DIM     = 384  # dinov2-small hidden size
    _PATCH_GRID   = 16   # 16×16 patch grid for 224×224 input
    _SPATIAL_POOL = 4    # target pool size (4×4), matching ResNet bypass

    def __init__(
        self,
        latent_dim: int = 256,
        freeze_backbone: bool = True,
        model_name: str = "facebook/dinov2-small",
        # [LANG_ATTN_POOL] replace AdaptiveAvgPool with language-guided cross-attention
        use_lang_attn_pool: bool = False,
        lang_dim: int = 512,  # raw CLIP output dim
    ):
        super().__init__()
        try:
            from transformers import Dinov2Model as _Dino
        except ImportError:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

        self.latent_dim         = latent_dim
        self.freeze_backbone    = freeze_backbone
        self.use_lang_attn_pool = use_lang_attn_pool  # [LANG_ATTN_POOL]

        # DINOv2 backbone
        self.backbone = _Dino.from_pretrained(model_name)
        if freeze_backbone:
            for p in self.backbone.parameters():
                p.requires_grad_(False)

        # Global path: CLS token (384) → latent_dim
        self.global_proj = nn.Linear(self._DINO_DIM, latent_dim)

        # Spatial path (baseline): patches reshaped to (B, 384, 16, 16)
        #   → AdaptiveAvgPool2d(4×4) → (B, 384, 4, 4)
        #   → flatten → (B, 6144) → Linear → (B, latent_dim)
        # Always created for checkpoint compatibility (missing key시 strict=False).
        _spatial_flat = self._DINO_DIM * self._SPATIAL_POOL ** 2  # 384 * 16 = 6144
        self.spatial_proj = nn.Sequential(
            nn.AdaptiveAvgPool2d((self._SPATIAL_POOL, self._SPATIAL_POOL)),
            nn.Flatten(),
            nn.Linear(_spatial_flat, latent_dim),
        )

        # [LANG_ATTN_POOL] Language-guided cross-attention pooling (replaces spatial_proj at runtime)
        if use_lang_attn_pool:
            self.lang_attn_pool = LanguageGuidedAttentionPool(
                patch_dim=self._DINO_DIM,
                lang_dim=lang_dim,
                output_dim=latent_dim,
                num_heads=4,
            )
        self._last_attn_weights = None  # (B, 1, N_patches) — set during forward when enabled

    def _preprocess_img(self, img: torch.Tensor) -> torch.Tensor:
        """Resize to 224×224 and apply ImageNet normalisation. Expects [0, 1] or [0, 255]."""
        if img.shape[-2:] != (224, 224):
            img = F.interpolate(img, size=(224, 224), mode="bilinear", align_corners=False)
        if img.max() > 1.0:
            img = img / 255.0
        mean = torch.tensor([0.485, 0.456, 0.406], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
        std  = torch.tensor([0.229, 0.224, 0.225], device=img.device, dtype=img.dtype).view(1, 3, 1, 1)
        return (img - mean) / std

    def _encode(self, x: torch.Tensor, lang_emb=None):
        """
        Encode a (B, C, H, W) batch. Returns (global_vec, spatial_vec).

        Args:
            x        : (B, C, H, W)
            lang_emb : (B, lang_dim) — used by LanguageGuidedAttentionPool when
                       use_lang_attn_pool=True. Ignored (baseline) otherwise.
        """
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

        # Spatial path
        # [LANG_ATTN_POOL] language-guided cross-attention when enabled and lang_emb provided
        if self.use_lang_attn_pool and lang_emb is not None:
            spatial_vec, attn_weights = self.lang_attn_pool(patch_tokens, lang_emb)
            self._last_attn_weights = attn_weights.detach()  # (B, 1, 256) — for heatmap viz
        else:
            # Baseline: reshape patches to 2D grid, pool, project
            B = x.shape[0]
            patch_map   = patch_tokens.permute(0, 2, 1).reshape(
                B, self._DINO_DIM, self._PATCH_GRID, self._PATCH_GRID
            )  # (B, 384, 16, 16)
            spatial_vec = self.spatial_proj(patch_map)  # (B, latent_dim)

        return global_vec, spatial_vec

    def forward(self, x: torch.Tensor, lang_emb=None):
        """
        Args:
            x        : (B, C, H, W) or (B, T, C, H, W)
            lang_emb : (B, lang_dim) or (B, 1, lang_dim) — raw CLIP output;
                       forwarded to LanguageGuidedAttentionPool when use_lang_attn_pool=True.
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
            # [LANG_ATTN_POOL] expand lang_emb to match (B*T, lang_dim)
            if lang_emb is not None:
                if lang_emb.dim() == 3:
                    lang_emb = lang_emb[:, 0, :]       # (B, lang_dim)
                lang_emb = einops.repeat(lang_emb, 'b d -> (b t) d', t=t_steps)
        else:
            # Flatten lang_emb if (B, 1, lang_dim)
            if lang_emb is not None and lang_emb.dim() == 3:
                lang_emb = lang_emb[:, 0, :]           # (B, lang_dim)

        global_vec, spatial_vec = self._encode(x, lang_emb=lang_emb)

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

    [LANG_ATTN_POOL] lang_cond is forwarded to the encoder when use_lang_attn_pool=True.
    When False, lang_cond is accepted but ignored (backward-compatible interface).

    Returns:
        obs_embed:     (B, N_cam, latent_dim)  – global tokens  (→ Mamba backbone)
        spatial_embed: (B, N_cam, latent_dim)  – spatial tokens (→ concatenated to obs)
    """

    def __init__(
        self,
        shape_meta: dict,
        latent_dim: int = 256,
        freeze_backbone: bool = True,
        # [LANG_ATTN_POOL] pass-through to DINOv2SpatialBypassEncoder
        use_lang_attn_pool: bool = False,
        lang_dim: int = 512,
    ):
        super().__init__()

        self.rgb_keys = sorted(
            k for k, v in shape_meta['obs'].items() if v.get('type') == 'rgb'
        )
        self.use_lang_attn_pool = use_lang_attn_pool  # [LANG_ATTN_POOL]

        # Single shared backbone across all cameras (memory efficient)
        self.encoder = DINOv2SpatialBypassEncoder(
            latent_dim=latent_dim,
            freeze_backbone=freeze_backbone,
            use_lang_attn_pool=use_lang_attn_pool,  # [LANG_ATTN_POOL]
            lang_dim=lang_dim,                       # [LANG_ATTN_POOL]
        )

    def forward(self, obs_dict: dict, lang_cond=None):
        """
        Args:
            obs_dict  : dict of camera observations (B*T, C, H, W per camera)
            lang_cond : (B, lang_dim) or (B, 1, lang_dim) raw CLIP output;
                        forwarded to encoder when use_lang_attn_pool=True.
        """
        global_feats  = []
        spatial_feats = []

        # [LANG_ATTN_POOL] prepare lang_emb: squeeze to (B*T, lang_dim)
        lang_emb = None
        if self.use_lang_attn_pool and lang_cond is not None:
            lc = lang_cond
            if lc.dim() == 3:
                lc = lc[:, 0, :]           # (B, lang_dim)
            # expand to B*T if needed
            first_img = obs_dict[self.rgb_keys[0]]
            bt = first_img.shape[0]
            b  = lc.shape[0]
            if bt != b and bt % b == 0:
                t = bt // b
                lc = einops.repeat(lc, 'b d -> (b t) d', t=t)
            lang_emb = lc                  # (B*T, lang_dim)

        for key in self.rgb_keys:
            img = obs_dict[key]
            g, s = self.encoder(img, lang_emb=lang_emb)   # [LANG_ATTN_POOL]
            global_feats.append(g)
            spatial_feats.append(s)

        obs_embed     = torch.stack(global_feats,  dim=1)   # (B*T, N_cam, D)
        spatial_embed = torch.stack(spatial_feats, dim=1)   # (B*T, N_cam, D)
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

    shape_meta = {'obs': cfg.dataset.shape_meta.obs}
    # [LANG_ATTN_POOL] read flag from backbone config
    use_lang_attn_pool = getattr(model_config.model.backbones, 'use_lang_attn_pool', False)
    bypass_encoder = DINOv2SpatialBypassMultiImageObsEncoder(
        shape_meta=shape_meta,
        latent_dim=cfg.latent_dim,
        freeze_backbone=True,
        use_lang_attn_pool=use_lang_attn_pool,  # [LANG_ATTN_POOL]
        lang_dim=cfg.lang_emb_dim,              # [LANG_ATTN_POOL] raw CLIP dim (512)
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
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def init_wandb_logging(cfg, wandb_config):
    wandb_cfg = cfg.wandb

    if not getattr(wandb_cfg, "enabled", True):
        return None

    project = os.getenv("WANDB_PROJECT", wandb_cfg.project)
    entity = os.getenv("WANDB_ENTITY", wandb_cfg.entity)
    mode = os.getenv("WANDB_MODE", wandb_cfg.mode or "")

    if mode:
        os.environ["WANDB_MODE"] = mode

    if project is None:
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
        log.warning("W&B initialisation failed (%s)", err)
    except Exception as err:
        log.warning("Unexpected W&B error (%s)", err)

    return None


# ---------------------------------------------------------------------------
# [SPATIAL_EQUIV] EquivTrainer 생성 헬퍼
# ---------------------------------------------------------------------------

def _create_equiv_trainer(
    cfg,
    equiv_pairs_path: str,
    equiv_prob: float,
    equiv_perturbations,
    equiv_lambda_max: float,
    equiv_warmup: int,
    equiv_on_action: bool = False,
    equiv_action_weight: float = 1.0,
    equiv_margin: float = 0.0,
):
    """
    LiberoEquivDataset + EquivTrainer를 생성.
    configs/factory.py의 create_trainer()를 미러링.
    """
    from pathlib import Path
    from MambaVLA.benchmark.libero.libero_equiv_dataset import LiberoEquivDataset
    from MambaVLA.main import EquivTrainer

    trainer_config = cfg.trainer

    dataset = LiberoEquivDataset(
        data_directory=Path(cfg.dataset.dataset_path),
        device=cfg.device,
        obs_dim=cfg.obs_dim,
        action_dim=cfg.action_dim,
        state_dim=cfg.state_dim,
        max_len_data=cfg.dataset.max_len_data,
        chunck_size=cfg.chunck_size,
        demos_per_task=cfg.dataset.demos_per_task,
        benchmark_type=cfg.dataset.benchmark_type,
        # equiv-specific
        equiv_pairs_path=equiv_pairs_path,
        equiv_prob=equiv_prob,
        perturbations=equiv_perturbations,
    )

    trainer = EquivTrainer(
        training_dataset=dataset,
        validation_dataset=dataset,
        training_batch_size=trainer_config.train_batch_size,
        validation_batch_size=trainer_config.val_batch_size,
        dataloader_workers=trainer_config.num_workers,
        device=trainer_config.device,
        total_epochs=trainer_config.epoch,
        enable_data_scaling=trainer_config.scale_data,
        data_scaler_type=trainer_config.scaling_type,
        evaluation_frequency=trainer_config.eval_every_n_epochs,
        observation_sequence_length=trainer_config.perception_seq_len,
        ema_decay_rate=trainer_config.decay_ema,
        enable_ema=trainer_config.if_use_ema,
        checkpoint_frequency=trainer_config.save_every_n_epochs,
        # equiv-specific
        equiv_lambda_max=equiv_lambda_max,
        equiv_warmup=equiv_warmup,
        equiv_on_action=equiv_on_action,
        equiv_action_weight=equiv_action_weight,
        equiv_margin=equiv_margin,
    )

    return trainer


def main(
    benchmark_type: str = "libero_object",
    checkpoint_path: str | None = None,
    use_spatial_film: bool = False,
    no_spatial_film: bool = False,   # [BASELINE] force clean ResNet18+GAP baseline
    use_spatial_bypass: bool = False,
    use_spatial_film_2d: bool = False,   # [SPATIAL_FILM_2D]
    use_dinov2: bool = False,            # [DINOV2]
    use_lang_attn_pool: bool = False,    # [LANG_ATTN_POOL]
    use_spatial_skip: bool = False,      # [SPATIAL_SKIP]
    use_spatial_scale: bool = False,     # [SPATIAL_SCALE]
    use_enhanced_spatial_proj: bool = False,  # [ENHANCED_SPATIAL_PROJ]
    use_spatial_direct_bypass: bool = False,  # [SPATIAL_DIRECT_BYPASS]
    use_spatial_perstep_cond: bool = False,   # [SPATIAL_PERSTEP_COND]
    use_direct_regression: bool = False,      # [DIRECT_REGRESSION]
    use_deep_action_head: bool = False,       # [DEEP_ACTION_HEAD]
    # [SPATIAL_EQUIV]
    use_spatial_equiv: bool = False,          # Spatial Equivariance Loss 활성화
    equiv_pairs_path: str = "/home/HDD/LIBERO-PRO/equiv_pairs/",
    equiv_lambda: float = 0.5,               # equivariance loss 최대 가중치
    equiv_warmup: int = 20,                  # lambda warmup epochs
    equiv_prob: float = 0.5,                 # batch 중 equiv pair 사용 비율
    equiv_perturbations: list | None = None,  # 사용할 섭동 목록 (None → 전체)
    equiv_on_action: bool = False,            # [EQUIV_ON_ACTION] 최종 action output에 equiv loss 추가
    equiv_action_weight: float = 1.0,         # [EQUIV_ON_ACTION] loss weight
    equiv_margin: float = 0.0,                # [EQUIV_MARGIN] cos_sim margin (0.0 = 기존 동작)
) -> None:
    """
    Main function for training and evaluation.
    Supports standard LIBERO tasks and LIBERO-PRO perturbation tasks.
    """

    # 1. Configuration Setup
    # LIBERO-PRO perturbation types
    pro_suffixes = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]
    temp_scale_variants = [
        "_temp_x0.1", "_temp_x0.2", "_temp_x0.3", "_temp_x0.4", "_temp_x0.5",
        "_temp_y0.1", "_temp_y0.2", "_temp_y0.3", "_temp_y0.4", "_temp_y0.5",
    ]

    # All PRO benchmarks
    pro_benchmarks = []
    for base in ["libero_object", "libero_spatial", "libero_goal", "libero_10", "libero_90"]:
        for suffix in pro_suffixes:
            pro_benchmarks.append(base + suffix)
    for variant in temp_scale_variants:
        pro_benchmarks.append("libero_object" + variant)

    # Determine base benchmark type
    base_benchmarks = ["libero_object", "libero_spatial", "libero_goal", "libero_10", "libero_90"]
    base_benchmark = benchmark_type
    if benchmark_type in pro_benchmarks:
        # Check temp scale variants first (longer suffix, must come before _temp)
        for variant in temp_scale_variants:
            if benchmark_type.endswith(variant):
                base_benchmark = "libero_object"
                break
        else:
            for suffix in pro_suffixes:
                if benchmark_type.endswith(suffix):
                    candidate = benchmark_type[:-len(suffix)]
                    if candidate in base_benchmarks:
                        base_benchmark = candidate
                        break

    # Create config based on base benchmark
    if base_benchmark == "libero_object":
        cfg = create_libero_object_config()
    elif base_benchmark == "libero_spatial":
        cfg = create_libero_spatial_config()
    elif base_benchmark == "libero_goal":
        cfg = create_libero_goal_config()
    elif base_benchmark == "libero_10":
        cfg = create_libero_10_config()
    elif base_benchmark == "libero_90":
        cfg = create_libero_90_config()
    else:
        cfg = create_config()

    # [BASELINE] Disable spatial film for a clean ResNet18+GAP baseline (C0).
    # Takes priority over use_spatial_film (the dataclass default is True, so a
    # plain run is otherwise a broken spatial-film model fed by a non-spatial encoder).
    if no_spatial_film:
        _disable_spatial_film(cfg)
        log.info("[BASELINE] SpatialFiLM disabled — clean ResNet18+GAP baseline")
    # [SPATIAL_FILM] Enable spatial film if requested
    elif use_spatial_film:
        _enable_spatial_film(cfg)

    # [SPATIAL_FILM_2D] Enable 2D FiLM if requested
    if use_spatial_film_2d:
        _enable_spatial_film_2d(cfg)

    # [LANG_ATTN_POOL] Enable Language-Guided Attention Pooling if requested
    if use_lang_attn_pool:
        _enable_lang_attn_pool(cfg)

    # [SPATIAL_SKIP] Enable Spatial→Action Skip Connection if requested
    if use_spatial_skip:
        _enable_spatial_skip(cfg)

    # [SPATIAL_SCALE] Enable learnable spatial scale if requested
    if use_spatial_scale:
        _enable_spatial_scale(cfg)

    # [ENHANCED_SPATIAL_PROJ] Enable language-guided concat projection if requested
    if use_enhanced_spatial_proj:
        _enable_enhanced_spatial_proj(cfg)

    # [SPATIAL_DIRECT_BYPASS] Enable direct spatial → action bypass if requested
    if use_spatial_direct_bypass:
        _enable_spatial_direct_bypass(cfg)

    # [SPATIAL_PERSTEP_COND] Enable per-step spatial conditioning if requested
    if use_spatial_perstep_cond:
        _enable_spatial_perstep_cond(cfg)

    # [DIRECT_REGRESSION] Enable direct regression head if requested
    if use_direct_regression:
        _enable_direct_regression(cfg)

    # [DEEP_ACTION_HEAD] Replace action_pred_direct Linear → MLP
    if use_deep_action_head:
        _enable_deep_action_head(cfg)

    # Override benchmark_type for PRO evaluations
    if benchmark_type in pro_benchmarks:
        cfg.dataset.benchmark_type = benchmark_type
        cfg.simulation.benchmark_type = benchmark_type

    # [SPATIAL_BYPASS] adjust obs_tok_len before model is built
    if use_spatial_bypass:
        cfg = apply_spatial_bypass_config(cfg)

    set_seed_everywhere(cfg.seed)

    # 2. W&B and Output Directory Setup
    wandb_config = {
        "project": cfg.wandb.project,
        "entity": cfg.wandb.entity,
        "group": cfg.group,
        "seed": cfg.seed,
        "benchmark_type": benchmark_type,
        "epoch": cfg.epoch,
        "device": cfg.device,
        # [SPATIAL_FILM]
        "use_spatial_film": use_spatial_film,
        # [SPATIAL_BYPASS]
        "use_spatial_bypass": use_spatial_bypass,
        # [SPATIAL_FILM_2D]
        "use_spatial_film_2d": use_spatial_film_2d,
        # [DINOV2]
        "use_dinov2": use_dinov2,
        # [LANG_ATTN_POOL]
        "use_lang_attn_pool": use_lang_attn_pool,
        # [SPATIAL_SKIP]
        "use_spatial_skip": use_spatial_skip,
        # [SPATIAL_SCALE]
        "use_spatial_scale": use_spatial_scale,
        # [ENHANCED_SPATIAL_PROJ]
        "use_enhanced_spatial_proj": use_enhanced_spatial_proj,
        # [SPATIAL_DIRECT_BYPASS]
        "use_spatial_direct_bypass": use_spatial_direct_bypass,
        # [SPATIAL_PERSTEP_COND]
        "use_spatial_perstep_cond": use_spatial_perstep_cond,
        # [DIRECT_REGRESSION]
        "use_direct_regression": use_direct_regression,
        # [SPATIAL_EQUIV]
        "use_spatial_equiv": use_spatial_equiv,
        "equiv_lambda": equiv_lambda,
        "equiv_warmup": equiv_warmup,
        "equiv_prob": equiv_prob,
        # [EQUIV_ON_ACTION]
        "equiv_on_action": equiv_on_action,
        "equiv_action_weight": equiv_action_weight,
        # [EQUIV_MARGIN]
        "equiv_margin": equiv_margin,
        # [DEEP_ACTION_HEAD]
        "use_deep_action_head": use_deep_action_head,
    }

    run = init_wandb_logging(cfg, wandb_config)

    import datetime
    now = datetime.datetime.now()
    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H-%M-%S")
    output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    # [SPATIAL_FILM] reflect in output directory name
    if no_spatial_film:
        experiment_name = f"{benchmark_type}_baseline"
    elif use_spatial_film:
        experiment_name = f"{benchmark_type}_spatial_film"
    else:
        experiment_name = benchmark_type
    # [SPATIAL_BYPASS / DINOV2] reflect in output directory name
    if use_spatial_bypass and use_dinov2:
        experiment_name = f"{experiment_name}_dinov2_bypass"
    elif use_spatial_bypass:
        experiment_name = f"{experiment_name}_spatial_bypass"
    # [SPATIAL_FILM_2D] reflect in output directory name
    if use_spatial_film_2d:
        experiment_name = f"{experiment_name}_spatial_film_2d"
    # [LANG_ATTN_POOL / SPATIAL_SKIP / SPATIAL_SCALE] reflect in output directory name
    if use_lang_attn_pool:
        experiment_name = f"{experiment_name}_lang_attn_pool"
    if use_spatial_skip:
        experiment_name = f"{experiment_name}_spatial_skip"
    if use_spatial_scale:
        experiment_name = f"{experiment_name}_spatial_scale"
    # [ENHANCED_SPATIAL_PROJ] reflect in output directory name
    if use_enhanced_spatial_proj:
        experiment_name = f"{experiment_name}_enh_spatial_proj"
    # [SPATIAL_DIRECT_BYPASS] reflect in output directory name
    if use_spatial_direct_bypass:
        experiment_name = f"{experiment_name}_spatial_direct_bypass"
    # [SPATIAL_PERSTEP_COND] reflect in output directory name
    if use_spatial_perstep_cond:
        experiment_name = f"{experiment_name}_perstep_cond"
    # [DIRECT_REGRESSION] reflect in output directory name
    if use_direct_regression:
        experiment_name = f"{experiment_name}_direct_regr"
    # [DEEP_ACTION_HEAD] reflect in output directory name
    if use_deep_action_head:
        experiment_name = f"{experiment_name}_deep_head"
    # [SPATIAL_EQUIV] reflect in output directory name
    if use_spatial_equiv:
        experiment_name = f"{experiment_name}_equiv_l{equiv_lambda}_w{equiv_warmup}"
    # [EQUIV_ON_ACTION] reflect in output directory name
    if equiv_on_action:
        experiment_name = f"{experiment_name}_eoa_w{equiv_action_weight}"
    # [EQUIV_MARGIN] reflect in output directory name (default 0.0면 표기 생략)
    if equiv_margin > 0.0:
        experiment_name = f"{experiment_name}_m{equiv_margin}"
    run_output_dir = os.path.join(output_root, experiment_name, date_dir, time_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # 3. Model & Trainer Initialization
    # [SPATIAL_BYPASS / DINOV2] select model builder
    if use_spatial_bypass and use_dinov2:
        model = create_spatial_bypass_dinov2_model(cfg)
    elif use_spatial_bypass:
        model = create_spatial_bypass_model(cfg)
    else:
        model = create_model(cfg)
    model.working_dir = run_output_dir
    
    # [SPATIAL_EQUIV] EquivTrainer + LiberoEquivDataset 사용
    if use_spatial_equiv:
        trainer = _create_equiv_trainer(
            cfg=cfg,
            equiv_pairs_path=equiv_pairs_path,
            equiv_prob=equiv_prob,
            equiv_perturbations=equiv_perturbations,
            equiv_lambda_max=equiv_lambda,
            equiv_warmup=equiv_warmup,
            equiv_on_action=equiv_on_action,
            equiv_action_weight=equiv_action_weight,
            equiv_margin=equiv_margin,
        )
        log.info(
            "[SPATIAL_EQUIV] EquivTrainer initialized "
            "(lambda_max=%.3f, warmup=%d, prob=%.2f, pairs_path=%s, "
            "equiv_on_action=%s, equiv_action_weight=%.3f, equiv_margin=%.3f)",
            equiv_lambda, equiv_warmup, equiv_prob, equiv_pairs_path,
            equiv_on_action, equiv_action_weight, equiv_margin,
        )
    else:
        trainer = create_trainer(cfg)
    trainer.working_dir = run_output_dir

    model.get_params()

    # 4. Checkpoint Loading or Training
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
                raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")
    else:
        trainer.main(model)
    
    # 5. Simulation Environment & Task Loading
    env_sim = create_simulation(cfg)
    
    env_sim.get_task_embs(trainer.trainset.tasks)
    
    # 6. Run Evaluation
    log.info(f"Starting evaluation on {benchmark_type}...")
    env_sim.test_model(model, cfg.model_cfg, epoch=cfg.epoch)
    
    log.info("Evaluation done.")
    log.info(f"Results saved in {model.working_dir}")

    if run is not None:
        wandb.finish()


if __name__ == "__main__":
    import argparse
    
    # Generate all valid benchmark choices
    base_benchmarks = ["libero_object", "libero_spatial", "libero_goal", "libero_10", "libero_90"]
    pro_suffixes = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]
    temp_scale_variants = [
        "_temp_x0.1", "_temp_x0.2", "_temp_x0.3", "_temp_x0.4", "_temp_x0.5",
        "_temp_y0.1", "_temp_y0.2", "_temp_y0.3", "_temp_y0.4", "_temp_y0.5",
    ]

    all_choices = base_benchmarks.copy()
    for base in base_benchmarks:
        for suffix in pro_suffixes:
            all_choices.append(base + suffix)
    for variant in temp_scale_variants:
        all_choices.append("libero_object" + variant)
    
    parser = argparse.ArgumentParser(description="Train/Eval MambaVLA model")
    parser.add_argument(
        "--benchmark_type", 
        type=str, 
        default="libero_object",
        choices=all_choices,
        help="Task suite for training/evaluation"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to checkpoint (.pth file or directory)."
    )
    
    parser.add_argument(
        "--use_spatial_film",
        action="store_true",
        help="Enable Spatial Token Separation + SpatialFiLM conditioning."
    )
    parser.add_argument(
        "--no_spatial_film",
        action="store_true",
        help=(
            "[BASELINE] Force a clean ResNet18+GAP baseline (C0): disable SpatialFiLM. "
            "Needed because use_spatial_film defaults to True in the config, so a "
            "no-flag run is a broken spatial-film model with an empty spatial split "
            "(base success collapses to 0). Takes priority over --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_spatial_bypass",
        action="store_true",
        help="Enable ResNet18 layer3 spatial bypass (obs_tok_len = 2 × N_cameras)."
    )
    parser.add_argument(
        "--use_spatial_film_2d",
        action="store_true",
        help="Enable 2D FiLM language conditioning before GAP in SpatialBypassResNetEncoder."
    )
    parser.add_argument(
        "--use_dinov2",
        action="store_true",
        help=(
            "Use DINOv2 as vision encoder instead of ResNet-18. "
            "Requires --use_spatial_bypass. "
            "Global path: CLS token → Linear. "
            "Spatial path: 16×16 patches → AdaptiveAvgPool2d(4×4) → Linear. "
            "Note: --use_spatial_film_2d has no effect when --use_dinov2 is set "
            "(DINOv2 has no 2D CNN feature map; language conditioning via SpatialFiLM in policy)."
        ),
    )
    parser.add_argument(
        "--use_lang_attn_pool",
        action="store_true",
        help=(
            "[LANG_ATTN_POOL] Replace DINOv2 AdaptiveAvgPool with language-guided cross-attention pooling. "
            "Uses CLIP lang embedding as query over DINOv2 patch tokens to selectively preserve "
            "object-relevant spatial information. Requires --use_dinov2 --use_spatial_bypass --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_spatial_skip",
        action="store_true",
        help=(
            "[SPATIAL_SKIP] Add spatial→action skip connection: concat spatial_cond directly to Mamba output "
            "before action prediction head, bypassing Mamba's spatial信号 dilution. "
            "Requires --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_spatial_scale",
        action="store_true",
        help=(
            "[SPATIAL_SCALE] Add learnable scale factor (init=2.0, clamp=[0.5,5.0]) to spatial FiLM conditioning. "
            "Amplifies spatial token influence in Mamba sequence. Requires --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_enhanced_spatial_proj",
        action="store_true",
        help=(
            "[ENHANCED_SPATIAL_PROJ] Replace mean+Linear spatial_proj with "
            "LanguageGuidedSpatialProj: concat(cam0,cam1) + language gate + MLP + residual. "
            "Preserves inter-camera spatial difference before FiLM conditioning. "
            "Requires --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_spatial_direct_bypass",
        action="store_true",
        help=(
            "[SPATIAL_DIRECT_BYPASS] Connect LangAttnPool output directly to the action "
            "prediction head, bypassing Mamba SSM dilution. "
            "spatial_direct_proj: LayerNorm→Linear(latent_dim,embed_dim)→GELU. "
            "action_pred_direct: Linear(embed_dim+embed_dim, action_dim). "
            "Requires --use_spatial_film. Takes priority over --use_spatial_skip."
        ),
    )
    parser.add_argument(
        "--use_spatial_perstep_cond",
        action="store_true",
        help=(
            "[SPATIAL_PERSTEP_COND] Re-inject spatial feature additively into decoded_actions "
            "at each denoising step (after Mamba, before action head). "
            "spatial_perstep_proj: LayerNorm(latent_dim)→Linear(latent_dim,embed_dim). "
            "Additive injection: decoded_actions += spatial_perstep_feat. "
            "Cold start: linear init std=0.01. "
            "Requires --use_spatial_film."
        ),
    )
    parser.add_argument(
        "--use_direct_regression",
        action="store_true",
        help=(
            "[DIRECT_REGRESSION] Bypass flow matching denoising entirely. "
            "Adds direct_regression_head: LayerNorm→Linear→GELU→Linear (pre_action_feat→action). "
            "Training: zero action tokens + MSE loss. "
            "Inference: single forward pass, no denoising loop. "
            "DEBUGGING/ABLATION USE ONLY — cannot model multimodal distributions."
        ),
    )
    # [SPATIAL_EQUIV]
    parser.add_argument(
        "--use_spatial_equiv",
        action="store_true",
        help=(
            "[SPATIAL_EQUIV] Spatial Equivariance Loss 활성화. "
            "물체가 이동하면 action도 해당 방향으로 변해야 한다는 constraint를 학습에 추가. "
            "L_equiv = relu(-cosine_similarity(delta_action_pos, delta_object)).mean(). "
            "사전에 generate_equiv_pairs.py를 실행해 equiv_pairs_path에 HDF5를 생성해야 함. "
            "--use_direct_regression과 함께 사용 권장."
        ),
    )
    parser.add_argument(
        "--equiv_pairs_path",
        type=str,
        default="/home/HDD/LIBERO-PRO/equiv_pairs/",
        help="[SPATIAL_EQUIV] generate_equiv_pairs.py로 생성한 HDF5 디렉토리 경로.",
    )
    parser.add_argument(
        "--equiv_lambda",
        type=float,
        default=0.5,
        help="[SPATIAL_EQUIV] Equivariance loss 최대 가중치 (warmup 후 적용).",
    )
    parser.add_argument(
        "--equiv_warmup",
        type=int,
        default=20,
        help="[SPATIAL_EQUIV] Equivariance lambda warmup epochs (0→lambda_max까지 선형 증가).",
    )
    parser.add_argument(
        "--equiv_prob",
        type=float,
        default=0.5,
        help="[SPATIAL_EQUIV] 각 batch sample에 equiv pair를 적용할 확률 (0~1).",
    )
    parser.add_argument(
        "--equiv_perturbations",
        nargs="+",
        default=None,
        help=(
            "[SPATIAL_EQUIV] 사용할 섭동 목록 "
            "(예: x0.1 x0.2 y0.1). None이면 HDF5 내 전체 섭동 사용."
        ),
    )
    parser.add_argument(
        "--equiv_on_action",
        action="store_true",
        help=(
            "[EQUIV_ON_ACTION] 최종 action output에 독립적인 equiv loss 추가. "
            "delta_action_pos vs delta_object cosine similarity constraint를 "
            "action_pred head에 직접 전달. --equiv_action_weight로 가중치 조절. "
            "--use_spatial_equiv와 독립적으로 on/off 가능."
        ),
    )
    parser.add_argument(
        "--equiv_action_weight",
        type=float,
        default=1.0,
        help="[EQUIV_ON_ACTION] equiv_on_action loss 가중치 (default=1.0).",
    )
    parser.add_argument(
        "--equiv_margin",
        type=float,
        default=0.0,
        help=(
            "[EQUIV_MARGIN] equiv loss의 cos_sim margin. "
            "0.0 (default) → F.relu(-cos_sim) (기존 동작; cos_sim>0 dead zone). "
            ">0      → F.relu(margin - cos_sim) — cos_sim이 margin 이상이어야 loss=0. "
            "예: 0.5 → 약한 양의 정렬에도 gradient 유지 (action head 붕괴 방지)."
        ),
    )
    parser.add_argument(
        "--use_deep_action_head",
        action="store_true",
        help=(
            "[DEEP_ACTION_HEAD] action_pred_direct를 Linear(512,7) → MLP(512,256,7)로 교체. "
            "Linear(512,256) → LayerNorm(256) → GELU → Linear(256,7). "
            "--use_spatial_direct_bypass와 함께 사용. "
            "checkpoint 로드 시 strict=False이므로 새 layer는 random init."
        ),
    )

    args = parser.parse_args()
    main(
        args.benchmark_type,
        args.checkpoint_path,
        args.use_spatial_film,
        args.no_spatial_film,
        args.use_spatial_bypass,
        args.use_spatial_film_2d,
        args.use_dinov2,
        args.use_lang_attn_pool,
        args.use_spatial_skip,
        args.use_spatial_scale,
        args.use_enhanced_spatial_proj,
        args.use_spatial_direct_bypass,
        args.use_spatial_perstep_cond,
        args.use_direct_regression,
        args.use_deep_action_head,
        # [SPATIAL_EQUIV]
        args.use_spatial_equiv,
        args.equiv_pairs_path,
        args.equiv_lambda,
        args.equiv_warmup,
        args.equiv_prob,
        args.equiv_perturbations,
        args.equiv_on_action,
        args.equiv_action_weight,
        args.equiv_margin,
    )