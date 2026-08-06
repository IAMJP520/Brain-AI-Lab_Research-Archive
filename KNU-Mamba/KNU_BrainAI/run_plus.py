"""
Training entry-point for MambaVLA on LIBERO-plus RLDS (tfrecord) datasets.

Usage:
    python run_plus.py --benchmark_type libero_object
    python run_plus.py --benchmark_type libero_spatial
    python run_plus.py --benchmark_type libero_goal
    python run_plus.py --benchmark_type libero_10
    python run_plus.py --benchmark_type libero_object --checkpoint_path /path/to/model.pth

No tensorflow required — tfrecord parsing uses pure Python.
"""

import os
import sys
import logging
import random
import datetime
import types

import numpy as np
import torch
import multiprocessing as mp

try:
    import wandb
    from wandb.errors import CommError, UsageError
except ImportError:
    wandb = None
    CommError = Exception
    UsageError = Exception

try:
    mp.set_start_method("spawn", force=True)
except RuntimeError:
    pass

os.environ["NUMEXPR_MAX_THREADS"] = "64"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from configs.config_plus import (
    MainPlusConfig,
    create_libero_object_plus_config,
    create_libero_spatial_plus_config,
    create_libero_goal_plus_config,
    create_libero_10_plus_config,
    LIBERO_PLUS_ROOT,
    BDDL_ROOT,
)
from configs.factory import create_model, instantiate_from_config

logging.basicConfig(level=logging.INFO)
log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Seed
# ---------------------------------------------------------------------------

def set_seed_everywhere(seed: int) -> None:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


# ---------------------------------------------------------------------------
# W&B
# ---------------------------------------------------------------------------

def init_wandb_logging(cfg: MainPlusConfig, wandb_config: dict):
    wandb_cfg = cfg.wandb
    if not getattr(wandb_cfg, "enabled", True):
        return None

    project = os.getenv("WANDB_PROJECT", wandb_cfg.project)
    entity = os.getenv("WANDB_ENTITY", wandb_cfg.entity)
    mode = os.getenv("WANDB_MODE", wandb_cfg.mode or "")
    if mode:
        os.environ["WANDB_MODE"] = mode
    if project is None or wandb is None:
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
        log.warning("Unexpected W&B error (%s). Continuing without remote logging.", err)
    return None


# ---------------------------------------------------------------------------
# Dataset factory
# ---------------------------------------------------------------------------

def create_rlds_dataset(cfg: MainPlusConfig):
    """Instantiate LiberoRLDSDataset from cfg."""
    from MambaVLA.benchmark.libero.libero_plus_dataset import LiberoRLDSDataset
    from MambaVLA.utils.sim_path import sim_framework_path

    lang_emb_dir = sim_framework_path("language_embeddings")

    dataset = LiberoRLDSDataset(
        rlds_dir=cfg.dataset.rlds_dir,
        language_embeddings_dir=lang_emb_dir,
        benchmark_type=cfg.dataset.benchmark_type,
        bddl_dir=cfg.dataset.bddl_dir,
        device=cfg.device,
        action_dim=cfg.action_dim,
        state_dim=cfg.state_dim,
        max_len_data=cfg.max_len_data,
        chunck_size=cfg.chunck_size,
        demos_per_task=cfg.dataset.demos_per_task,
        image_size=cfg.dataset.image_size,
    )
    return dataset


# ---------------------------------------------------------------------------
# Trainer factory
# ---------------------------------------------------------------------------

def create_plus_trainer(cfg: MainPlusConfig, dataset):
    """Create Trainer with the RLDS dataset."""
    from MambaVLA.main import Trainer

    trainer_cfg = cfg.trainer
    trainer = Trainer(
        training_dataset=dataset,
        validation_dataset=dataset,
        training_batch_size=trainer_cfg.train_batch_size,
        validation_batch_size=trainer_cfg.val_batch_size,
        dataloader_workers=trainer_cfg.num_workers,
        device=trainer_cfg.device,
        total_epochs=trainer_cfg.epoch,
        enable_data_scaling=trainer_cfg.scale_data,
        data_scaler_type=trainer_cfg.scaling_type,
        evaluation_frequency=trainer_cfg.eval_every_n_epochs,
        observation_sequence_length=trainer_cfg.perception_seq_len,
        ema_decay_rate=trainer_cfg.decay_ema,
        enable_ema=trainer_cfg.if_use_ema,
        checkpoint_frequency=trainer_cfg.save_every_n_epochs,
    )
    return trainer


# ---------------------------------------------------------------------------
# Simulation factory
# ---------------------------------------------------------------------------

def create_plus_simulation(cfg: MainPlusConfig):
    """Create MultiTaskSim for LIBERO-plus evaluation."""
    from MambaVLA.benchmark.libero.libero_sim import MultiTaskSim

    sim_cfg = cfg.simulation
    sim = MultiTaskSim(
        rollouts=sim_cfg.rollouts,
        max_step_per_episode=sim_cfg.max_step_per_episode,
        benchmark_type=cfg.dataset.benchmark_type,
        use_eye_in_hand=sim_cfg.use_eye_in_hand,
        seed=cfg.seed,
        device=cfg.device,
        render_image=sim_cfg.render_image,
        n_cores=sim_cfg.n_cores,
        use_multiprocessing=sim_cfg.use_multiprocessing,
    )
    return sim


# ---------------------------------------------------------------------------
# Task-embedding expansion for evaluation
# ---------------------------------------------------------------------------

def build_eval_task_embs(base_tasks: dict, benchmark_type: str) -> dict:
    """
    Return a task-embedding dict whose keys include bddl file names
    (without extension) used by MultiTaskSim at evaluation time.

    LIBERO-plus bddl file names follow patterns like:
        <base>_table_N.bddl  /  <base>_tb_N.bddl  /  <base>_language_N.bddl

    We map each variant back to the same embedding as the base task.
    """
    import re
    from MambaVLA.benchmark.libero.libero_plus_dataset import expand_tasks_for_bddl

    bddl_dir = os.path.join(BDDL_ROOT, benchmark_type)
    return expand_tasks_for_bddl(base_tasks, bddl_dir)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main(benchmark_type: str = "libero_object", checkpoint_path=None) -> None:

    config_map = {
        "libero_object": create_libero_object_plus_config,
        "libero_spatial": create_libero_spatial_plus_config,
        "libero_goal": create_libero_goal_plus_config,
        "libero_10": create_libero_10_plus_config,
    }
    if benchmark_type not in config_map:
        raise ValueError(f"Unknown benchmark_type '{benchmark_type}'. "
                         f"Choose from {list(config_map.keys())}")

    cfg: MainPlusConfig = config_map[benchmark_type]()
    set_seed_everywhere(cfg.seed)

    # W&B
    wandb_config = {
        "project": cfg.wandb.project,
        "benchmark_type": cfg.dataset.benchmark_type,
        "demos_per_task": cfg.dataset.demos_per_task,
        "chunck_size": cfg.chunck_size,
        "train_batch_size": cfg.train_batch_size,
        "epoch": cfg.epoch,
        "device": cfg.device,
        "action_dim": cfg.action_dim,
        "state_dim": cfg.state_dim,
    }
    run = init_wandb_logging(cfg, wandb_config)

    # Output directory
    now = datetime.datetime.now()
    output_root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_plus")
    run_output_dir = os.path.join(
        output_root,
        cfg.dataset.benchmark_type,
        now.strftime("%Y-%m-%d"),
        now.strftime("%H-%M-%S"),
    )
    os.makedirs(run_output_dir, exist_ok=True)
    log.info("Output directory: %s", run_output_dir)

    # ---- Model ----
    model = create_model(cfg)
    model.working_dir = run_output_dir
    model.get_params()

    # ---- Dataset ----
    log.info("Loading RLDS dataset for '%s' ...", benchmark_type)
    dataset = create_rlds_dataset(cfg)
    log.info("Dataset loaded: %d slices", len(dataset))

    # ---- Trainer ----
    trainer = create_plus_trainer(cfg, dataset)
    trainer.working_dir = run_output_dir

    # ---- Checkpoint or Train ----
    if checkpoint_path is not None:
        model.set_scaler(trainer.scaler)
        if os.path.isfile(checkpoint_path):
            state_dict = torch.load(checkpoint_path, weights_only=True)
            model.load_state_dict(state_dict)
            log.info("Loaded checkpoint: %s", checkpoint_path)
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
                    log.info("Loaded checkpoint: %s", cand)
                    loaded = True
                    break
            if not loaded:
                raise FileNotFoundError(
                    f"No checkpoint found in {checkpoint_path} "
                    f"(looked for final_model.pth, model_state_dict.pth)"
                )
    else:
        trainer.main(model)

    # ---- Evaluation ----
    env_sim = create_plus_simulation(cfg)

    # Expand task embeddings so bddl file name variants also resolve
    eval_tasks = build_eval_task_embs(dataset.tasks, benchmark_type)
    env_sim.get_task_embs(eval_tasks)

    env_sim.test_model(model, cfg.model_cfg, epoch=cfg.epoch)

    log.info("Done. Weights saved in: %s", model.working_dir)

    if run is not None:
        wandb.finish()


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train MambaVLA on LIBERO-plus RLDS data")
    parser.add_argument(
        "--benchmark_type",
        type=str,
        default="libero_object",
        choices=["libero_object", "libero_spatial", "libero_goal", "libero_10"],
        help="Task suite to train/evaluate on",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default=None,
        help="Path to a .pth checkpoint file or directory. Skips training when provided.",
    )

    args = parser.parse_args()
    main(args.benchmark_type, args.checkpoint_path)
