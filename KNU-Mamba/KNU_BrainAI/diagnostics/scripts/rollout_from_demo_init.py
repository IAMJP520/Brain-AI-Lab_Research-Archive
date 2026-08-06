"""
Decisive test: roll out from demo's OWN init_state (the actual training-time
init). If success > 50% → init mismatch is the dominant cause.
If success ~ 0% → pixel-level rendering gap is the real cause.
"""
from __future__ import annotations

import argparse, os, sys, json
from pathlib import Path

import h5py
import numpy as np
import torch

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"
OUT_DIR = os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/init_pool_analysis")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")

from configs.config import (
    create_libero_object_config,
    _enable_spatial_film,
    _enable_lang_attn_pool,
    _enable_spatial_direct_bypass,
    _enable_direct_regression,
    _enable_deep_action_head,
)
from configs.factory import create_trainer
from run_pro import apply_spatial_bypass_config, create_spatial_bypass_dinov2_model

CKPT = os.path.join(
    PROJECT_ROOT,
    "runs/libero_object_spatial_film_dinov2_bypass_lang_attn_pool_spatial_direct_bypass_direct_regr_deep_head_equiv_l0.5_w20_eoa_w0.5/2026-04-02/05-09-30/final_model.pth",
)


def build_model(device):
    cfg = create_libero_object_config()
    _enable_spatial_film(cfg); _enable_lang_attn_pool(cfg)
    _enable_spatial_direct_bypass(cfg); _enable_direct_regression(cfg)
    _enable_deep_action_head(cfg)
    cfg = apply_spatial_bypass_config(cfg)
    cfg.device = device; cfg.trainer.device = device
    model = create_spatial_bypass_dinov2_model(cfg)
    trainer = create_trainer(cfg)
    model.set_scaler(trainer.scaler)
    sd = torch.load(CKPT, weights_only=True, map_location=device)
    model.load_state_dict(sd, strict=True)
    model = model.to(device)
    return model, cfg, trainer


def rollout(env, model, task_emb_t, obs, max_steps, device):
    model.reset()
    pred_actions = []
    for j in range(max_steps):
        agent = (
            torch.from_numpy(obs["agentview_image"]).to(device).float()
            .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
        )
        eye = (
            torch.from_numpy(obs["robot0_eye_in_hand_image"]).to(device).float()
            .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
        )
        rs = torch.from_numpy(
            np.concatenate([obs["robot0_joint_pos"], obs["robot0_gripper_qpos"]], axis=-1)
        ).to(device).float().unsqueeze(0).unsqueeze(0)

        obs_dict = {"agentview_image": agent, "eye_in_hand_image": eye,
                    "lang_emb": task_emb_t, "robot_states": rs}
        action = model.predict(obs_dict).cpu().numpy()
        pred_actions.append(action.copy())
        obs, r, done, _ = env.step(action)
        if r == 1:
            return True, j + 1, np.array(pred_actions), obs
    return False, max_steps, np.array(pred_actions), obs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_tasks", type=int, default=10)
    parser.add_argument("--num_demos_per_task", type=int, default=3)
    parser.add_argument("--max_steps", type=int, default=200,
                        help="LIBERO standard eval = 600; 200 should reveal trends")
    parser.add_argument("--n_warm", type=int, default=5,
                        help="Dummy steps after set_init_state (matches libero_sim warm-up)")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--use_demo_init", action="store_true", default=True,
                        help="Use demo_X.attrs['init_state'] (default). "
                             "Set to False to use bm.get_task_init_states for sanity.")
    args = parser.parse_args()

    print(f"[diag] use_demo_init={args.use_demo_init}, n_warm={args.n_warm}, "
          f"max_steps={args.max_steps}")

    print("[diag] loading model …")
    model, cfg, trainer = build_model(args.device)

    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv
    bm = libero_benchmark.get_benchmark_dict()["libero_object"]()

    task_embs = trainer.trainset.tasks
    n_tasks = min(args.num_tasks, 10)

    results = []
    n_total = 0; n_success = 0
    pred_first_steps = []  # collect pred[0..9] across all rollouts

    for task_id in range(n_tasks):
        task_bddl = bm.get_task_bddl_file_path(task_id)
        task_name = os.path.basename(task_bddl).split(".")[0]
        bm_inits = bm.get_task_init_states(task_id)

        h5_path = os.path.join(DATASET_DIR, f"{task_name}_demo.hdf5")
        with h5py.File(h5_path, "r") as f:
            demo_keys = sorted(list(f["data"].keys()), key=lambda k: int(k[5:]))
            demo_init_states = [
                np.asarray(f["data"][dk].attrs["init_state"]) for dk in demo_keys
            ]
            # Also pull GT actions for first 10 steps of each demo for comparison
            gt_first_actions = [
                np.asarray(f["data"][dk]["actions"][:10], dtype=np.float32)
                for dk in demo_keys
            ]

        task_emb_t = task_embs[task_name].to(args.device).unsqueeze(0).float()

        print(f"\n[task {task_id}] {task_name}")
        for di in range(min(args.num_demos_per_task, len(demo_init_states))):
            init_state = (demo_init_states[di] if args.use_demo_init else bm_inits[di])
            env = OffScreenRenderEnv(
                bddl_file_name=task_bddl, camera_heights=128, camera_widths=128
            )
            env.seed(cfg.seed)
            env.reset()
            obs = env.set_init_state(init_state=init_state)

            dummy = np.zeros(7, dtype=np.float32); dummy[-1] = -1.0
            for _ in range(args.n_warm):
                obs, _, _, _ = env.step(dummy)

            success, ep_len, preds, _ = rollout(
                env, model, task_emb_t, obs, args.max_steps, args.device
            )
            env.close()

            n_total += 1
            if success:
                n_success += 1
            preds_first = preds[:10] if len(preds) >= 10 else preds
            if len(preds_first):
                pred_first_steps.append(preds_first.reshape(-1, 7))

            gt0 = gt_first_actions[di][0] if len(gt_first_actions[di]) else None
            results.append({
                "task_id": task_id, "task_name": task_name,
                "demo_idx": di, "success": bool(success), "episode_length": int(ep_len),
                "pred_step0": preds[0].squeeze().tolist() if len(preds) else None,
                "gt_step0": gt0.tolist() if gt0 is not None else None,
            })
            print(f"  demo {di}: success={success}  ep_len={ep_len}  "
                  f"pred[0]={[round(float(x),3) for x in preds[0].squeeze()] if len(preds) else None}  "
                  f"gt[0] ={[round(float(x),3) for x in gt0] if gt0 is not None else None}")

    if pred_first_steps:
        all_pred = np.concatenate(pred_first_steps, axis=0).reshape(-1, 7)
    else:
        all_pred = np.zeros((0, 7))

    out = {
        "config": {
            "num_tasks": n_tasks, "num_demos_per_task": args.num_demos_per_task,
            "max_steps": args.max_steps, "n_warm": args.n_warm,
            "use_demo_init": args.use_demo_init,
            "checkpoint": CKPT,
        },
        "n_total": n_total, "n_success": n_success,
        "success_rate": n_success / n_total if n_total else None,
        "avg_episode_length": float(np.mean([r["episode_length"] for r in results])) if results else None,
        "pred_first10_stats_per_joint": {
            "mean": all_pred.mean(axis=0).tolist() if len(all_pred) else None,
            "std":  all_pred.std(axis=0).tolist() if len(all_pred) else None,
        },
        "per_episode": results,
    }
    suffix = "demo_init" if args.use_demo_init else "bm_init"
    out_json = os.path.join(OUT_DIR, f"rollout_from_{suffix}.json")
    Path(os.path.dirname(out_json)).mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)

    print(f"\n=== Rollout from {suffix} ===")
    print(f"Success: {n_success}/{n_total} ({out['success_rate']:.3f})" if n_total else "no episodes")
    print(f"Avg episode length: {out['avg_episode_length']}")
    print(f"saved → {out_json}")


if __name__ == "__main__":
    main()
