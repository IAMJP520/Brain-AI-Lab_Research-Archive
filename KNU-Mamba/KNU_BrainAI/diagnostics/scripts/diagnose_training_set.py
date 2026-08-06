"""
Step 2-1: Training-set rollout diagnostic.

Loads the given checkpoint, then rolls out in the LIBERO simulator from the
SAME init states that produced the training demos (LIBERO eval init states are
also the train init states — `get_task_init_states` returns the 50 .init files
that were used to generate the 50 training demos).

For each (task, init_idx) it records:
  - success / episode length
  - all predicted actions during rollout (first 10 steps)

Then loads the matching demo HDF5 and pulls GT actions for the first 10 steps
of the same demo. Predicted actions come from `model.predict()` which already
applies `scaler.inverse_scale_output()`, so both pred and GT are in the raw
action space — directly comparable.

Output: diagnostics/baseline_recovery/training_set_eval.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import logging
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

# Disable wandb before any project imports
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")
os.environ.setdefault("NUMEXPR_MAX_THREADS", "64")

from configs.config import (
    create_libero_object_config,
    _enable_spatial_film,
    _enable_lang_attn_pool,
    _enable_spatial_direct_bypass,
    _enable_direct_regression,
    _enable_deep_action_head,
)
from configs.factory import create_trainer
from run_pro import (
    apply_spatial_bypass_config,
    create_spatial_bypass_dinov2_model,
)

logging.basicConfig(level=logging.WARNING)
log = logging.getLogger("diag_training_set")
log.setLevel(logging.INFO)


def build_model_and_load(checkpoint_path: str, device: str = "cuda"):
    """Replicate run_pro.main() up to and including checkpoint loading.

    The checkpoint name matches:
      libero_object_spatial_film_dinov2_bypass_lang_attn_pool_spatial_direct_bypass_direct_regr_deep_head_equiv_l0.5_w20_eoa_w0.5

    Active flags: spatial_film, dinov2, spatial_bypass, lang_attn_pool,
    spatial_direct_bypass, direct_regression, deep_action_head.
    (equiv_l0.5_w20 / eoa_w0.5 are loss-side only — no architectural change.)
    """
    cfg = create_libero_object_config()
    _enable_spatial_film(cfg)
    _enable_lang_attn_pool(cfg)
    _enable_spatial_direct_bypass(cfg)
    _enable_direct_regression(cfg)
    _enable_deep_action_head(cfg)
    cfg = apply_spatial_bypass_config(cfg)

    cfg.device = device
    cfg.trainer.device = device

    model = create_spatial_bypass_dinov2_model(cfg)
    trainer = create_trainer(cfg)  # builds dataset → fits scaler

    model.set_scaler(trainer.scaler)

    state_dict = torch.load(checkpoint_path, weights_only=True, map_location=device)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        log.warning("Missing keys: %d (sample=%s)", len(missing), missing[:3])
    if unexpected:
        log.warning("Unexpected keys: %d (sample=%s)", len(unexpected), unexpected[:3])

    model = model.to(device)
    model.eval()

    return model, cfg, trainer


def rollout_one_episode(env, model, task_emb_t, obs, max_steps: int):
    """Run one rollout. Returns (success, ep_len, pred_actions[T,7])."""
    model.reset()
    pred_actions = []

    for j in range(max_steps):
        agentview_rgb = (
            torch.from_numpy(obs["agentview_image"])
            .to(model.device)
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(0)
            / 255.0
        )
        eye_in_hand_rgb = (
            torch.from_numpy(obs["robot0_eye_in_hand_image"])
            .to(model.device)
            .float()
            .permute(2, 0, 1)
            .unsqueeze(0)
            .unsqueeze(0)
            / 255.0
        )

        joint_state = obs["robot0_joint_pos"]
        gripper_state = obs["robot0_gripper_qpos"]
        robot_states = (
            torch.from_numpy(np.concatenate([joint_state, gripper_state], axis=-1))
            .to(model.device)
            .float()
            .unsqueeze(0)
            .unsqueeze(0)
        )

        obs_dict = {
            "agentview_image": agentview_rgb,
            "eye_in_hand_image": eye_in_hand_rgb,
            "lang_emb": task_emb_t,
            "robot_states": robot_states,
        }

        action = model.predict(obs_dict).cpu().numpy()
        pred_actions.append(action.copy())

        obs, r, done, _ = env.step(action)

        if r == 1:
            return True, j + 1, np.array(pred_actions)

    return False, max_steps, np.array(pred_actions)


def load_gt_actions(hdf5_path: str, demo_idx: int, n_steps: int) -> np.ndarray:
    """Return first n_steps actions from demo `demo_idx` of the given HDF5 file."""
    with h5py.File(hdf5_path, "r") as f:
        demo_keys = list(f["data"].keys())
        # Sort numerically by demo_X suffix
        demo_keys = sorted(demo_keys, key=lambda k: int(k[5:]))
        if demo_idx >= len(demo_keys):
            return np.zeros((0, 7), dtype=np.float32)
        actions = f["data"][demo_keys[demo_idx]]["actions"][:n_steps]
        return np.asarray(actions, dtype=np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=os.path.join(
            PROJECT_ROOT,
            "runs/libero_object_spatial_film_dinov2_bypass_lang_attn_pool_spatial_direct_bypass_direct_regr_deep_head_equiv_l0.5_w20_eoa_w0.5/2026-04-02/05-09-30/final_model.pth",
        ),
    )
    parser.add_argument("--num_tasks", type=int, default=10, help="LIBERO has 10 tasks")
    parser.add_argument("--num_init_per_task", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=50)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument(
        "--output_json",
        type=str,
        default=os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/training_set_eval.json"),
    )
    args = parser.parse_args()

    print(f"[diag] checkpoint = {args.checkpoint}")
    print(f"[diag] tasks={args.num_tasks}  init/task={args.num_init_per_task}  max_steps={args.max_steps}")

    # 1. Build model + load weights + scaler
    print("[diag] loading model + scaler …")
    model, cfg, trainer = build_model_and_load(args.checkpoint, device=args.device)

    # 2. LIBERO benchmark setup
    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv

    benchmark_name = cfg.dataset.benchmark_type  # "libero_object"
    bm = libero_benchmark.get_benchmark_dict()[benchmark_name]()

    # task_embs from trainer.trainset.tasks (CLIP-encoded language)
    task_embs = trainer.trainset.tasks  # dict: file_name -> emb tensor

    dataset_dir = cfg.dataset.dataset_path  # "/home/HDD/LIBERO/libero/datasets/libero_object"

    n_tasks = min(args.num_tasks, 10)
    N_PRED_STEPS = 10  # action stat window (first 10 rollout steps)

    # Per-episode results
    results = []
    # All pred actions (across all rollouts), first 10 steps each
    pred_actions_for_stats = []  # list of (T<=10, 7)
    gt_actions_for_stats = []

    for task_id in range(n_tasks):
        task_bddl = bm.get_task_bddl_file_path(task_id)
        task_name = os.path.basename(task_bddl).split(".")[0]
        init_states = bm.get_task_init_states(task_id)

        task_emb_t = task_embs[task_name].to(args.device).unsqueeze(0).float()

        hdf5_file = os.path.join(dataset_dir, f"{task_name}_demo.hdf5")
        hdf5_exists = os.path.isfile(hdf5_file)
        if not hdf5_exists:
            print(f"[diag] WARN: HDF5 not found for {task_name} ({hdf5_file})")

        print(f"\n[task {task_id}] {task_name}")

        for init_idx in range(min(args.num_init_per_task, len(init_states))):
            env = OffScreenRenderEnv(
                bddl_file_name=task_bddl, camera_heights=128, camera_widths=128
            )
            env.seed(cfg.seed)
            env.reset()
            obs = env.set_init_state(init_state=init_states[init_idx])

            # 5-step physics warm-up (match libero_sim.py)
            dummy = np.zeros(7, dtype=np.float32)
            dummy[-1] = -1.0
            for _ in range(5):
                obs, _, _, _ = env.step(dummy)

            success, ep_len, preds = rollout_one_episode(
                env, model, task_emb_t, obs, args.max_steps
            )

            # GT actions for first N_PRED_STEPS
            if hdf5_exists:
                gt = load_gt_actions(hdf5_file, init_idx, N_PRED_STEPS)
            else:
                gt = np.zeros((0, 7), dtype=np.float32)

            preds_first = preds[:N_PRED_STEPS]
            results.append(
                {
                    "task_id": task_id,
                    "task_name": task_name,
                    "init_idx": init_idx,
                    "success": bool(success),
                    "episode_length": int(ep_len),
                    "pred_first_n_mean": preds_first.mean(axis=0).tolist() if len(preds_first) else None,
                    "pred_first_n_std": preds_first.std(axis=0).tolist() if len(preds_first) else None,
                    "gt_first_n_mean": gt.mean(axis=0).tolist() if len(gt) else None,
                    "gt_first_n_std": gt.std(axis=0).tolist() if len(gt) else None,
                }
            )

            if len(preds_first):
                pred_actions_for_stats.append(preds_first)
            if len(gt):
                gt_actions_for_stats.append(gt)

            print(
                f"  init {init_idx}: success={success}  ep_len={ep_len}  "
                f"pred[0]={preds[0].round(3).tolist() if len(preds) else None}  "
                f"gt[0]={gt[0].round(3).tolist() if len(gt) else None}"
            )

            env.close()

    # 3. Aggregate
    n_total = len(results)
    n_success = sum(r["success"] for r in results)
    avg_ep_len = float(np.mean([r["episode_length"] for r in results])) if n_total else 0.0

    # Action statistics across all rollouts (first 10 steps each)
    if pred_actions_for_stats:
        all_pred = np.concatenate(pred_actions_for_stats, axis=0).reshape(-1, 7)
    else:
        all_pred = np.zeros((0, 7))
    if gt_actions_for_stats:
        all_gt = np.concatenate(gt_actions_for_stats, axis=0).reshape(-1, 7)
    else:
        all_gt = np.zeros((0, 7))

    stats = {
        "n_episodes": n_total,
        "n_success": int(n_success),
        "success_rate": n_success / n_total if n_total else None,
        "avg_episode_length": avg_ep_len,
        "n_pred_samples": int(all_pred.shape[0]),
        "n_gt_samples": int(all_gt.shape[0]),
        "pred_mean_per_joint": all_pred.mean(axis=0).tolist() if len(all_pred) else None,
        "pred_std_per_joint": all_pred.std(axis=0).tolist() if len(all_pred) else None,
        "pred_min_per_joint": all_pred.min(axis=0).tolist() if len(all_pred) else None,
        "pred_max_per_joint": all_pred.max(axis=0).tolist() if len(all_pred) else None,
        "gt_mean_per_joint": all_gt.mean(axis=0).tolist() if len(all_gt) else None,
        "gt_std_per_joint": all_gt.std(axis=0).tolist() if len(all_gt) else None,
        "gt_min_per_joint": all_gt.min(axis=0).tolist() if len(all_gt) else None,
        "gt_max_per_joint": all_gt.max(axis=0).tolist() if len(all_gt) else None,
        "checkpoint": args.checkpoint,
        "max_steps": args.max_steps,
        "num_tasks": n_tasks,
        "num_init_per_task": args.num_init_per_task,
        "per_episode": results,
    }

    os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
    with open(args.output_json, "w") as fh:
        json.dump(stats, fh, indent=2)

    # 4. Pretty console summary
    print("\n=== Training Set Rollout ===")
    print(f"Total: {n_total} init states")
    print(f"Success: {n_success}/{n_total} ({stats['success_rate']:.3f})" if n_total else "no episodes")
    print(f"Avg episode length: {avg_ep_len:.1f}")

    if len(all_pred) and len(all_gt):
        print("\n=== Action Statistics (per joint, first 10 steps) ===")
        print(f"{'Joint':>7} | {'Pred mean':>10} | {'Pred std':>9} | {'GT mean':>9} | {'GT std':>8}")
        names = [f"joint{i+1}" for i in range(6)] + ["gripper"]
        for k, n in enumerate(names):
            print(
                f"{n:>7} | "
                f"{all_pred.mean(axis=0)[k]:10.4f} | "
                f"{all_pred.std(axis=0)[k]:9.4f} | "
                f"{all_gt.mean(axis=0)[k]:9.4f} | "
                f"{all_gt.std(axis=0)[k]:8.4f}"
            )

    print(f"\n[diag] saved → {args.output_json}")


if __name__ == "__main__":
    main()
