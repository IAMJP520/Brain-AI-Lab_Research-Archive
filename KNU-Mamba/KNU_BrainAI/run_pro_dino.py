"""
Main training/evaluation script for MambaVLA with DINOv2 encoder (Enhanced for LIBERO-PRO).
Use this script to evaluate DINOv2-trained checkpoints on LIBERO-PRO perturbation tasks.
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
    DINOv2ObsEncoderConfig,
)
from configs.factory import create_model, create_trainer, create_simulation
from MambaVLA.policy.vision_lang_grounding import LanguageGuidedAttention, CrossModalAttention

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


class GroundedDINOv2Encoder(nn.Module):
    """
    DINOv2MultiImageEncoder + vision_lang_grounding 모듈을 결합한 encoder.

    Pipeline:
        img ──► DINOv2SpatialEncoder (내부 lang cross-attn)
                       │
                       ▼ obs_embed (B, N_cam, vision_dim)
                       │
        lang_feat ──► LanguageGuidedAttention  (or CrossModalAttention)
                       │
                       ▼ grounded_obs_embed (B, N_cam, vision_dim)
                       │
                  FiLM 블록 (sigma 조건)

    DINOv2의 이미지 레벨 grounding 이후, 출력 vision token에 대해
    LanguageGuidedAttention을 추가로 적용하여 FiLM 진입 전
    vision-lang alignment를 강화합니다.

    Args:
        dinov2_encoder: 기존 DINOv2MultiImageEncoder 인스턴스
        vision_dim: vision token 차원 (기본 256)
        lang_dim: 언어 임베딩 차원 (기본 512, CLIP)
        grounding_type: "language_guided" | "cross_modal"
    """

    def __init__(
        self,
        dinov2_encoder: nn.Module,
        vision_dim: int = 256,
        lang_dim: int = 512,
        grounding_type: str = "language_guided",
    ):
        super().__init__()
        self.dinov2_encoder = dinov2_encoder

        if grounding_type == "language_guided":
            self.lang_grounding = LanguageGuidedAttention(
                vision_dim=vision_dim,
                lang_dim=lang_dim,
                hidden_dim=256,
            )
        elif grounding_type == "cross_modal":
            self.lang_grounding = CrossModalAttention(
                vision_dim=vision_dim,
                lang_dim=lang_dim,
                hidden_dim=256,
                num_heads=4,
            )
        else:
            raise ValueError(f"Unknown grounding_type: '{grounding_type}'. "
                             "Choose 'language_guided' or 'cross_modal'.")

    def forward(self, obs_dict, lang_feat=None):
        # 1단계: DINOv2 spatial cross-attention (이미 언어 grounding 포함)
        obs_embed = self.dinov2_encoder(obs_dict, lang_feat)  # (B, N_cam, vision_dim)

        # 2단계: FiLM 진입 전 vision tokens에 language grounding 추가 적용
        if lang_feat is not None:
            obs_embed, _ = self.lang_grounding(obs_embed, lang_feat)

        return obs_embed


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


def apply_dinov2_config(cfg, freeze_backbone: bool = True):
    """
    Apply DINOv2 encoder configuration to the model config.
    """
    dinov2_config = DINOv2ObsEncoderConfig()
    dinov2_config.freeze_backbone = freeze_backbone
    
    cfg.model_cfg.obs_encoders = dinov2_config
    cfg.model_cfg.if_film_condition = True  # Required for lang_embed passing
    
    return cfg


def main(
    benchmark_type: str = "libero_object",
    checkpoint_path: str | None = None,
    freeze_backbone: bool = True,
    grounding_type: str = "language_guided",
) -> None:
    """
    Main function for training and evaluation with DINOv2 encoder.
    Supports standard LIBERO tasks and LIBERO-PRO perturbation tasks.

    Args:
        benchmark_type: Task suite (supports PRO suffixes like libero_object_swap)
        checkpoint_path: Path to DINOv2-trained checkpoint
        freeze_backbone: Whether to freeze DINOv2 backbone
        grounding_type: vision-lang grounding 방식
            - "language_guided": LanguageGuidedAttention (gated 공간 attention)
            - "cross_modal": CrossModalAttention (multi-head cross-attention)
            - "none": grounding 미적용 (DINOv2 encoder만 사용)
    """
    
    # 1. Configuration Setup
    # LIBERO-PRO perturbation types
    pro_suffixes = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]

    # Valid base benchmarks (training용)
    base_benchmarks_set = {"libero_object", "libero_spatial", "libero_goal", "libero_10", "libero_90"}

    # All PRO benchmarks (evaluation용)
    pro_benchmarks = []
    for base in base_benchmarks_set:
        for suffix in pro_suffixes:
            pro_benchmarks.append(base + suffix)

    # Determine base benchmark type
    # base benchmark 자체인지 먼저 확인 → 아닐 때만 접미사 파싱
    # ("libero_object".endswith("_object") 충돌 방지)
    if benchmark_type in base_benchmarks_set:
        base_benchmark = benchmark_type
        is_pro_task = False
    else:
        base_benchmark = benchmark_type
        is_pro_task = False
        for suffix in pro_suffixes:
            if benchmark_type.endswith(suffix):
                candidate = benchmark_type[:-len(suffix)]
                if candidate in base_benchmarks_set:
                    base_benchmark = candidate
                    is_pro_task = True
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
    
    # Apply DINOv2 encoder configuration
    cfg = apply_dinov2_config(cfg, freeze_backbone=freeze_backbone)
    
    # Override benchmark_type for PRO evaluations
    if benchmark_type in pro_benchmarks:
        cfg.dataset.benchmark_type = benchmark_type
        cfg.simulation.benchmark_type = benchmark_type
    
    set_seed_everywhere(cfg.seed)
    
    # 2. W&B and Output Directory Setup
    wandb_config = {
        "project": cfg.wandb.project,
        "entity": cfg.wandb.entity,
        "group": cfg.group,
        "seed": cfg.seed,
        "benchmark_type": benchmark_type,
        "base_benchmark": base_benchmark,
        "is_pro_task": is_pro_task,
        "epoch": cfg.epoch,
        "device": cfg.device,
        # DINOv2 specific
        "encoder_type": "DINOv2",
        "freeze_backbone": freeze_backbone,
        # vision-lang grounding
        "grounding_type": grounding_type,
    }
    
    run = init_wandb_logging(cfg, wandb_config)
    
    import datetime
    now = datetime.datetime.now()
    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H-%M-%S")
    
    # Add dinov2 + grounding tag to output directory
    experiment_name = f"{benchmark_type}_dinov2"
    if grounding_type != "none":
        experiment_name += f"_{grounding_type}"
    
    output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    run_output_dir = os.path.join(output_root, experiment_name, date_dir, time_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # 3. Model & Trainer Initialization
    log.info("=" * 60)
    log.info("DINOv2 + vision_lang_grounding - LIBERO-PRO Evaluation")
    log.info("=" * 60)
    log.info(f"  Benchmark: {benchmark_type}")
    log.info(f"  Base benchmark: {base_benchmark}")
    log.info(f"  Is PRO task: {is_pro_task}")
    log.info(f"  Encoder: DINOv2-small")
    log.info(f"  Freeze backbone: {freeze_backbone}")
    log.info(f"  Grounding type: {grounding_type}")
    log.info(f"  Checkpoint: {checkpoint_path}")
    log.info(f"  Output dir: {run_output_dir}")
    log.info("=" * 60)

    model = create_model(cfg)
    model.working_dir = run_output_dir

    # vision-lang grounding: DINOv2 encoder를 GroundedDINOv2Encoder로 교체
    # FiLM 블록 진입 전 vision tokens에 language grounding 추가 적용
    if grounding_type != "none":
        model.img_encoder = GroundedDINOv2Encoder(
            dinov2_encoder=model.img_encoder,
            vision_dim=cfg.latent_dim,
            lang_dim=cfg.lang_emb_dim,
            grounding_type=grounding_type,
        ).to(cfg.device)
        log.info(f"  GroundedDINOv2Encoder 적용: {grounding_type}")
    else:
        log.info("  Grounding 미적용 (DINOv2 encoder 단독 사용)")

    trainer = create_trainer(cfg)
    trainer.working_dir = run_output_dir

    model.get_params()
    log.info(f"Encoder type: {type(model.img_encoder).__name__}")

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
        # Train the model if no checkpoint provided
        log.info("No checkpoint provided, starting training...")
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
    
    all_choices = base_benchmarks.copy()
    for base in base_benchmarks:
        for suffix in pro_suffixes:
            all_choices.append(base + suffix)
    
    parser = argparse.ArgumentParser(
        description="Train/Eval MambaVLA with DINOv2 encoder (LIBERO-PRO supported)"
    )
    parser.add_argument(
        "--benchmark_type", 
        type=str, 
        default="libero_object",
        choices=all_choices,
        help="Task suite for training/evaluation (supports PRO suffixes)"
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to DINOv2-trained checkpoint (.pth file or directory)."
    )
    parser.add_argument(
        "--freeze_backbone",
        action="store_true",
        default=True,
        help="Freeze DINOv2 backbone weights (default: True)"
    )
    parser.add_argument(
        "--finetune_backbone",
        action="store_true",
        help="Finetune DINOv2 backbone (overrides --freeze_backbone)"
    )
    parser.add_argument(
        "--grounding_type",
        type=str,
        default="language_guided",
        choices=["language_guided", "cross_modal", "none"],
        help=(
            "FiLM 진입 전 vision-lang grounding 방식 (default: language_guided)\n"
            "  language_guided: LanguageGuidedAttention (gated 공간 attention)\n"
            "  cross_modal:     CrossModalAttention (multi-head cross-attention)\n"
            "  none:            grounding 미적용"
        )
    )

    args = parser.parse_args()

    # Handle freeze/finetune logic
    freeze_backbone = not args.finetune_backbone

    main(
        benchmark_type=args.benchmark_type,
        checkpoint_path=args.checkpoint_path,
        freeze_backbone=freeze_backbone,
        grounding_type=args.grounding_type,
    )