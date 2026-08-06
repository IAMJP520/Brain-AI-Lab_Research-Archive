"""
Decisive test: load checkpoint, put in eval mode, feed HDF5-derived
training observations directly (no sim). Compute per-step MSE in
NORMALIZED action space. Should match training MSE (~0.0044) if the
loaded model is healthy.

If MSE on HDF5 obs is small → model is correct; the issue is solely
in sim obs distribution vs HDF5 obs distribution.
If MSE is large → train mode vs eval mode (Dropout/BN/etc.) breaks things.
"""
from __future__ import annotations

import os, sys, json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"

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
DEVICE = "cuda"


def build_model_strict():
    cfg = create_libero_object_config()
    _enable_spatial_film(cfg); _enable_lang_attn_pool(cfg)
    _enable_spatial_direct_bypass(cfg); _enable_direct_regression(cfg)
    _enable_deep_action_head(cfg)
    cfg = apply_spatial_bypass_config(cfg)
    cfg.device = DEVICE; cfg.trainer.device = DEVICE
    model = create_spatial_bypass_dinov2_model(cfg)
    trainer = create_trainer(cfg)
    model.set_scaler(trainer.scaler)
    state_dict = torch.load(CKPT, weights_only=True, map_location=DEVICE)
    model.load_state_dict(state_dict, strict=True)
    model = model.to(DEVICE)
    return model, cfg, trainer


def make_obs_from_hdf5_frame(h5_demo, t, lang_emb_t, device):
    """Build obs_dict (matching libero_sim format) from HDF5 demo at timestep t."""
    agent = h5_demo["obs"]["agentview_rgb"][t]                    # [H,W,3] uint8
    eye = h5_demo["obs"]["eye_in_hand_rgb"][t]                    # [H,W,3] uint8
    joint = np.asarray(h5_demo["obs"]["joint_states"][t], dtype=np.float32)
    grip  = np.asarray(h5_demo["obs"]["gripper_states"][t], dtype=np.float32)
    robot_states = np.concatenate([joint, grip], axis=-1)         # [state_dim]

    agent_t = (
        torch.from_numpy(agent).to(device).float()
        .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
    )
    eye_t = (
        torch.from_numpy(eye).to(device).float()
        .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
    )
    rs_t = torch.from_numpy(robot_states).to(device).float().unsqueeze(0).unsqueeze(0)

    return {
        "agentview_image": agent_t,
        "eye_in_hand_image": eye_t,
        "lang_emb": lang_emb_t,
        "robot_states": rs_t,
    }


@torch.no_grad()
def predict_normalized(model, obs_dict):
    """Forward → return action prediction in NORMALIZED space (no inverse_scale)."""
    obs_embed, lang_embed = model._input_embeddings(obs_dict)
    B = obs_embed.shape[0]
    zero_actions = torch.zeros(B, model.action_seq_len, model.action_dim,
                               device=obs_embed.device, dtype=obs_embed.dtype)
    zero_sigma = torch.zeros(B, device=obs_embed.device, dtype=obs_embed.dtype)
    pred = model.model.model(states=obs_embed, actions=zero_actions,
                             lang_cond=lang_embed, sigma=zero_sigma)
    return pred  # (B, T_a, 7) normalized


def main():
    print("[setup] loading model + scaler …")
    model, cfg, trainer = build_model_strict()
    model.eval()

    scaler = trainer.scaler
    tasks = trainer.trainset.tasks  # task_name -> embedding tensor

    n_total_steps = 0
    sum_sq_norm = 0.0
    sum_sq_raw = 0.0
    per_task_results = []

    files = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".hdf5")])

    for fname in files:
        task_name = fname[:-len("_demo.hdf5")]
        if task_name not in tasks:
            print(f"  skip (no lang emb): {task_name}")
            continue
        lang_emb_t = tasks[task_name].to(DEVICE).unsqueeze(0).float()

        path = os.path.join(DATASET_DIR, fname)
        with h5py.File(path, "r") as hf:
            demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k[5:]))
            # Use 5 demos per task, 10 timesteps each
            sse_norm_task = 0.0
            sse_raw_task = 0.0
            n_task = 0
            for di in range(min(5, len(demo_keys))):
                demo = hf["data"][demo_keys[di]]
                T = int(demo.attrs["num_samples"])
                T_use = min(T - cfg.action_seq_len, 10)
                for t in range(T_use):
                    obs_dict = make_obs_from_hdf5_frame(demo, t, lang_emb_t, DEVICE)
                    pred_norm = predict_normalized(model, obs_dict)         # (1, 5, 7)

                    # GT chunk (raw) [t : t+5]
                    gt_raw = np.asarray(
                        demo["actions"][t : t + cfg.action_seq_len], dtype=np.float32
                    )
                    gt_raw_t = torch.from_numpy(gt_raw).to(DEVICE).unsqueeze(0)
                    gt_norm_t = scaler.scale_output(gt_raw_t)               # (1, 5, 7)

                    # MSE in normalized space (matches training loss)
                    sse_norm_task += float(((pred_norm - gt_norm_t) ** 2).sum().item())

                    # Also denormalize pred and compare in raw space
                    pred_raw_t = scaler.inverse_scale_output(pred_norm)
                    sse_raw_task += float(((pred_raw_t - gt_raw_t) ** 2).sum().item())

                    n_task += pred_norm.numel()

        mse_norm = sse_norm_task / max(n_task, 1)
        mse_raw = sse_raw_task / max(n_task, 1)
        per_task_results.append({"task": task_name, "n_elements": n_task,
                                 "mse_norm": mse_norm, "mse_raw": mse_raw})
        print(f"  {task_name}: MSE(norm)={mse_norm:.6f}  MSE(raw)={mse_raw:.6f}  n={n_task}")
        sum_sq_norm += sse_norm_task
        sum_sq_raw += sse_raw_task
        n_total_steps += n_task

    overall_mse_norm = sum_sq_norm / max(n_total_steps, 1)
    overall_mse_raw = sum_sq_raw / max(n_total_steps, 1)

    print()
    print("=== Overall MSE on training-data observations (eval mode) ===")
    print(f"normalized space: {overall_mse_norm:.6f}  (training final reported = 0.00441)")
    print(f"raw [-1,1] space: {overall_mse_raw:.6f}")
    print(f"sqrt(MSE)       : norm RMSE = {overall_mse_norm**0.5:.4f}, "
          f"raw RMSE = {overall_mse_raw**0.5:.4f}")

    # Show one concrete example: pred vs GT for first frame of first demo of first task
    f0 = files[0]
    tn0 = f0[:-len("_demo.hdf5")]
    with h5py.File(os.path.join(DATASET_DIR, f0), "r") as hf:
        demo = hf["data"]["demo_0"]
        lang_emb_t = tasks[tn0].to(DEVICE).unsqueeze(0).float()
        obs_dict = make_obs_from_hdf5_frame(demo, 0, lang_emb_t, DEVICE)
        pred_norm = predict_normalized(model, obs_dict)
        pred_raw = scaler.inverse_scale_output(pred_norm)
        gt_raw = demo["actions"][0:5]
    print()
    print(f"=== Sample forward (HDF5 obs, demo_0 frame 0, task {tn0}) ===")
    print("pred[0] (raw):", pred_raw[0, 0].cpu().numpy().round(3).tolist())
    print("gt[0]   (raw):", gt_raw[0].round(3).tolist())
    print("pred[0..4] joint3:",
          pred_raw[0, :, 2].cpu().numpy().round(3).tolist())
    print("gt[0..4]   joint3:", gt_raw[:, 2].round(3).tolist())

    out = {
        "overall_mse_norm": overall_mse_norm,
        "overall_mse_raw": overall_mse_raw,
        "per_task": per_task_results,
        "training_loss_target": 0.00441,
        "interpretation": "if overall_mse_norm ≈ 0.0044, model is healthy and the "
                          "train→sim gap is due to sim obs distribution. "
                          "if overall_mse_norm >> 0.0044, train→eval mode flipping "
                          "(Dropout/BN/etc.) is the cause.",
    }
    out_json = os.path.join(PROJECT_ROOT,
                            "diagnostics/baseline_recovery/loaded_model_on_hdf5.json")
    Path(os.path.dirname(out_json)).mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"\nsaved → {out_json}")


if __name__ == "__main__":
    main()
