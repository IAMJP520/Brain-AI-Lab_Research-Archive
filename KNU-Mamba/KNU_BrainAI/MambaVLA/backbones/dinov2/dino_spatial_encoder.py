"""
DINOv2 + Language-guided Attention based vision encoder for robot imitation learning.

Enables explicit spatial localization of target objects mentioned in language instructions.

Requires: pip install transformers
"""

from typing import Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
try:
    from transformers import Dinov2Model
except ImportError:
    Dinov2Model = None  # type: ignore


# ImageNet normalization for DINOv2
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# DINOv2-small specs
DINOV2_HIDDEN_SIZE = 384
DINOV2_PATCH_SIZE = 14
DINOV2_NUM_PATCHES_224 = 256  # 16x16 for 224x224 input


class DINOv2SpatialEncoder(nn.Module):
    """
    DINOv2 backbone + Language-guided spatial attention.

    목적: 언어 instruction에서 언급된 타겟 물체의 위치를 명시적으로 파악

    Args:
        vision_dim: 출력 feature 차원 (기본 256)
        lang_dim: 언어 임베딩 차원 (기본 512, CLIP)
        freeze_backbone: DINOv2 가중치 고정 여부
        model_name: HuggingFace DINOv2 모델명

    입력:
        img: (B, 3, 128, 128) - 내부에서 224로 resize
        lang_feat: (B, 1, 512) - CLIP text embedding

    출력:
        feat: (B, 256) - downstream용 vision feature
        coord: (B, 2) - 타겟 물체 좌표 [-1, 1] 범위
        attn_map: (B, 256) - 16×16 패치별 attention (시각화용)
    """

    def __init__(
        self,
        vision_dim: int = 256,
        lang_dim: int = 512,
        freeze_backbone: bool = True,
        model_name: str = "facebook/dinov2-small",
    ):
        super().__init__()
        if Dinov2Model is None:
            raise ImportError(
                "transformers library required. Install with: pip install transformers"
            )

        self.vision_dim = vision_dim
        self.lang_dim = lang_dim
        self.freeze_backbone = freeze_backbone
        self.num_patches = DINOV2_NUM_PATCHES_224
        self.patch_h = self.patch_w = 16

        # DINOv2 backbone
        self.backbone = Dinov2Model.from_pretrained(model_name)
        if freeze_backbone:
            for param in self.backbone.parameters():
                param.requires_grad = False

        # Image preprocessing done in _preprocess_img

        # Spatial coordinate embedding for 16x16 grid (normalized to [-1, 1])
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1.0, 1.0, self.patch_h),
            torch.linspace(-1.0, 1.0, self.patch_w),
            indexing="ij",
        )
        # Flatten: (16, 16) -> (256,) each
        coord_x = grid_x.reshape(-1)  # (256,)
        coord_y = grid_y.reshape(-1)  # (256,)
        self.register_buffer("coord_x", coord_x)
        self.register_buffer("coord_y", coord_y)

        # Language-guided cross-attention
        # Query: language (B, 1, 512), Key/Value: patch tokens (B, 256, 384)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=DINOV2_HIDDEN_SIZE,
            num_heads=6,
            dropout=0.0,
            batch_first=True,
        )
        self.lang_proj = nn.Linear(lang_dim, DINOV2_HIDDEN_SIZE)

        # Feature aggregation: attention-weighted patch features -> vision_dim
        self.feat_proj = nn.Sequential(
            nn.Linear(DINOV2_HIDDEN_SIZE, vision_dim),
            nn.GELU(),
            nn.Linear(vision_dim, vision_dim),
        )

    def _preprocess_img(self, img: torch.Tensor) -> torch.Tensor:
        """Resize to 224x224 and apply ImageNet normalization. Expects input in [0, 1]."""
        if img.shape[-2:] != (224, 224):
            img = F.interpolate(
                img, size=(224, 224), mode="bilinear", align_corners=False
            )
        if img.max() > 1.0:
            img = img / 255.0
        mean = torch.tensor(
            IMAGENET_MEAN, device=img.device, dtype=img.dtype
        ).view(1, 3, 1, 1)
        std = torch.tensor(
            IMAGENET_STD, device=img.device, dtype=img.dtype
        ).view(1, 3, 1, 1)
        return (img - mean) / std

    def forward(
        self,
        img: torch.Tensor,
        lang_feat: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            img: (B, 3, 128, 128) or (B, 3, 224, 224)
            lang_feat: (B, 1, 512)

        Returns:
            feat: (B, vision_dim)
            coord: (B, 2) in [-1, 1]
            attn_map: (B, 256)
        """
        B = img.shape[0]
        device = img.device

        # Preprocess image
        img_224 = self._preprocess_img(img)

        # DINOv2 forward
        if self.freeze_backbone:
            with torch.no_grad():
                outputs = self.backbone(pixel_values=img_224)
        else:
            outputs = self.backbone(pixel_values=img_224)

        # Patch tokens only (exclude CLS): (B, 256, 384)
        patch_tokens = outputs.last_hidden_state[:, 1:, :]

        # Project language to same dim as patches
        lang_proj = self.lang_proj(lang_feat)  # (B, 1, 384)

        # Cross-attention: Query=lang, Key/Value=patches
        # Returns attention weights for coordinate regression
        attn_output, attn_weights = self.cross_attn(
            query=lang_proj,
            key=patch_tokens,
            value=patch_tokens,
            need_weights=True,
            average_attn_weights=True,
        )
        # attn_weights: (B, 1, 256) - one query (lang) attending to 256 patches
        attn_map = attn_weights.squeeze(1)  # (B, 256)

        # Coordinate regression: weighted sum of spatial coordinates
        # attn_map: (B, 256), coord_x/coord_y: (256,)
        coord_x = torch.einsum("bn,n->b", attn_map, self.coord_x)  # (B,)
        coord_y = torch.einsum("bn,n->b", attn_map, self.coord_y)  # (B,)
        coord = torch.stack([coord_x, coord_y], dim=1)  # (B, 2)

        # Feature aggregation: attention-weighted patch features
        # attn_output: (B, 1, 384) - aggregated by language attention
        attn_out = attn_output.squeeze(1)  # (B, 384)
        feat = self.feat_proj(attn_out)  # (B, vision_dim)

        return feat, coord, attn_map


class DINOv2MultiImageEncoder(nn.Module):
    """
    기존 MultiImageObsEncoder 대체용.

    두 카메라(agentview, eye_in_hand)에 DINOv2SpatialEncoder 적용하여
    기존 파이프라인과 호환되는 (B, 2, 256) 출력 제공.

    입력:
        obs_dict: {
            "agentview_image": (B, 3, 128, 128),
            "eye_in_hand_image": (B, 3, 128, 128)
        }
        lang_feat: (B, 1, 512)

    출력:
        obs_embed: (B, 2, 256) - 기존과 동일한 형태
        coords: (B, 2, 2) - 각 카메라에서 추정한 타겟 좌표
        attn_maps: (B, 2, 256) - 각 카메라 attention map
    """

    def __init__(
        self,
        vision_dim: int = 256,
        lang_dim: int = 512,
        freeze_backbone: bool = True,
        camera_names: Optional[list] = None,
    ):
        super().__init__()
        self.camera_names = camera_names or ["agentview", "eye_in_hand"]
        self.vision_dim = vision_dim

        # Share single encoder for both cameras (or use separate - sharing saves memory)
        self.spatial_encoder = DINOv2SpatialEncoder(
            vision_dim=vision_dim,
            lang_dim=lang_dim,
            freeze_backbone=freeze_backbone,
        )

    def forward(
        self,
        obs_dict: Dict[str, torch.Tensor],
        lang_feat: Optional[torch.Tensor] = None,
        return_aux: bool = False,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        Args:
            obs_dict: keys "agentview_image", "eye_in_hand_image"
            lang_feat: (B, 1, 512). If None, uses zeros (no language guidance).
            return_aux: If True, return (obs_embed, coords, attn_maps).
                        If False, return only obs_embed (MambaVLA compatibility).

        Returns:
            obs_embed: (B, 2, 256)
            coords: (B, 2, 2) - only when return_aux=True
            attn_maps: (B, 2, 256) - only when return_aux=True
        """
        B = next(iter(obs_dict.values())).shape[0]
        device = next(iter(obs_dict.values())).device

        if lang_feat is None:
            lang_feat = torch.zeros(B, 1, 512, device=device, dtype=torch.float32)

        feats_list = []
        coords_list = []
        attn_maps_list = []

        for cam_name in self.camera_names:
            key = f"{cam_name}_image"
            if key not in obs_dict:
                raise KeyError(f"Expected '{key}' in obs_dict")
            img = obs_dict[key]

            feat, coord, attn_map = self.spatial_encoder(img, lang_feat)
            feats_list.append(feat)
            coords_list.append(coord)
            attn_maps_list.append(attn_map)

        obs_embed = torch.stack(feats_list, dim=1)  # (B, 2, 256)
        if return_aux:
            coords = torch.stack(coords_list, dim=1)  # (B, 2, 2)
            attn_maps = torch.stack(attn_maps_list, dim=1)  # (B, 2, 256)
            return obs_embed, coords, attn_maps
        return obs_embed


if __name__ == "__main__":
    # Test DINOv2SpatialEncoder
    print("Testing DINOv2SpatialEncoder...")
    encoder = DINOv2SpatialEncoder(vision_dim=256, lang_dim=512, freeze_backbone=True)
    img = torch.randn(2, 3, 128, 128)
    lang = torch.randn(2, 1, 512)
    feat, coord, attn = encoder(img, lang)
    assert feat.shape == (2, 256), f"feat shape: {feat.shape}"
    assert coord.shape == (2, 2), f"coord shape: {coord.shape}"
    assert attn.shape == (2, 256), f"attn shape: {attn.shape}"
    print(f"  feat: {feat.shape}, coord: {coord.shape}, attn: {attn.shape}")

    # Test DINOv2MultiImageEncoder
    print("Testing DINOv2MultiImageEncoder...")
    multi_encoder = DINOv2MultiImageEncoder(vision_dim=256, lang_dim=512)
    obs_dict = {
        "agentview_image": torch.randn(2, 3, 128, 128),
        "eye_in_hand_image": torch.randn(2, 3, 128, 128),
    }
    lang = torch.randn(2, 1, 512)
    obs_embed, coords, attns = multi_encoder(obs_dict, lang, return_aux=True)
    assert obs_embed.shape == (2, 2, 256), f"obs_embed shape: {obs_embed.shape}"
    assert coords.shape == (2, 2, 2), f"coords shape: {coords.shape}"
    assert attns.shape == (2, 2, 256), f"attns shape: {attns.shape}"
    print(f"  obs_embed: {obs_embed.shape}, coords: {coords.shape}, attns: {attns.shape}")
    print("All tests passed!")
