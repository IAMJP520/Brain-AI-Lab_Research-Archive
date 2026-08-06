"""
Main training script with DINOv2 + Language-guided Attention encoder.
Based on run.py with DINOv2 integration.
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

import multiprocessing as mp

# Set multiprocessing start method to 'spawn' to avoid CUDA issues
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    # Already set, ignore
    pass


os.environ['NUMEXPR_MAX_THREADS'] = '64'

from configs.config import (
    create_config,
    create_libero_object_config,
    create_libero_spatial_config,
    create_libero_goal_config,
    create_libero_90_config,
    create_libero_10_config,
    DINOv2ObsEncoderConfig,
)
from configs.factory import create_model, create_trainer, create_simulation
from MambaVLA.policy.vision_lang_grounding import LanguageGuidedAttention, CrossModalAttention

# Set up logging
logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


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
    except Exception as err:
        log.warning("Unexpected error during W&B initialisation (%s). Continuing without remote logging.", err)

    return None


def apply_dinov2_config(cfg, freeze_backbone: bool = True):
    """
    Apply DINOv2 encoder configuration to the model config.
    
    Args:
        cfg: MainConfig object
        freeze_backbone: Whether to freeze DINOv2 weights
    """
    # Create DINOv2 encoder config
    dinov2_config = DINOv2ObsEncoderConfig()
    dinov2_config.freeze_backbone = freeze_backbone
    
    # Apply to model config
    cfg.model_cfg.obs_encoders = dinov2_config
    cfg.model_cfg.if_film_condition = True  # Required for lang_embed passing
    
    return cfg


def main(
    benchmark_type: str = "libero_object",
    checkpoint_path: str | None = None,
    freeze_backbone: bool = True,
    epochs: int | None = None,
) -> None:
    """
    Main training function with DINOv2 encoder.
    
    Args:
        benchmark_type: Task suite ('libero_object', 'libero_spatial', 'libero_goal', 'libero_90', 'libero_10')
        checkpoint_path: Path to checkpoint file or directory. If provided, skips training.
        freeze_backbone: Whether to freeze DINOv2 backbone weights
        epochs: Override number of training epochs (optional)
    """
    
    # Create base configuration
    config_creators = {
        "libero_object": create_libero_object_config,
        "libero_spatial": create_libero_spatial_config,
        "libero_goal": create_libero_goal_config,
        "libero_90": create_libero_90_config,
        "libero_10": create_libero_10_config,
    }
    
    if benchmark_type in config_creators:
        cfg = config_creators[benchmark_type]()
    else:
        cfg = create_config()
    
    # Apply DINOv2 encoder
    cfg = apply_dinov2_config(cfg, freeze_backbone=freeze_backbone)
    
    # Override epochs if specified
    if epochs is not None:
        cfg.epoch = epochs
        cfg.trainer.training.epoch = epochs
    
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
        # DINOv2 specific
        "encoder_type": "DINOv2",
        "freeze_backbone": freeze_backbone,
    }
    
    run = init_wandb_logging(cfg, wandb_config)
    
    # Create output directory structure
    import datetime
    now = datetime.datetime.now()
    date_dir = now.strftime("%Y-%m-%d")
    time_dir = now.strftime("%H-%M-%S")
    
    # Add DINOv2 tag to directory name
    experiment_name = f"{cfg.dataset.benchmark_type}_dinov2"
    if not freeze_backbone:
        experiment_name += "_finetune"
    
    output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs")
    run_output_dir = os.path.join(output_root, experiment_name, date_dir, time_dir)
    os.makedirs(run_output_dir, exist_ok=True)

    # Create model
    log.info("=" * 60)
    log.info("DINOv2 + Language-guided Attention Configuration")
    log.info("=" * 60)
    log.info(f"  Benchmark: {benchmark_type}")
    log.info(f"  Encoder: DINOv2-small (facebook/dinov2-small)")
    log.info(f"  Freeze backbone: {freeze_backbone}")
    log.info(f"  Epochs: {cfg.epoch}")
    log.info(f"  Output dir: {run_output_dir}")
    log.info("=" * 60)
    
    model = create_model(cfg)
    model.working_dir = run_output_dir
    
    # Create trainer
    trainer = create_trainer(cfg)
    trainer.working_dir = run_output_dir
    
    # Log model info
    model.get_params()
    log.info(f"Encoder type: {type(model.img_encoder).__name__}")

    # If a checkpoint is provided, load it and skip training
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
                    f"No checkpoint file found in {checkpoint_path} "
                    "(looked for final_model.pth, model_state_dict.pth)"
                )
    else:
        # Train the model
        trainer.main(model)
    
    # Create simulation environment and evaluate
    env_sim = create_simulation(cfg)
    env_sim.get_task_embs(trainer.trainset.tasks)
    
    # Test the model
    env_sim.test_model(model, cfg.model_cfg, epoch=cfg.epoch)
    
    log.info("Training done")
    log.info(f"Model saved in {model.working_dir}")

    if run is not None:
        wandb.finish()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Train MambaVLA with DINOv2 + Language-guided Attention encoder"
    )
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
        help="Path to checkpoint (.pth file or directory). If provided, skips training."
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
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs"
    )
    
    args = parser.parse_args()
    
    # Handle freeze/finetune logic
    freeze_backbone = not args.finetune_backbone
    
    main(
        benchmark_type=args.benchmark_type,
        checkpoint_path=args.checkpoint_path,
        freeze_backbone=freeze_backbone,
        epochs=args.epochs,
    )