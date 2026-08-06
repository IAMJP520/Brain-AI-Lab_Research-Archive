"""
Open-loop evaluation on HDF5 training obs (no simulator).

For each (demo, time t), feed obs(t) to model, get 5-step pred chunk.
Compare to GT actions[t : t+5]. Compute MSE in NORMALIZED action space
(matches the training MSE 0.00441 reference).

Reports breakdowns:
  (1) Overall MSE per chunk position (0..4) → detects chunk asymmetry
  (2) MSE per joint                          → which dim is worst
  (3) MSE per (demo, t) range                → detects mid-episode degradation

Decision tree (per user spec):
  MSE_overall < 0.01     → pixel gap is the cause; augmentation #1
  MSE_overall > 0.1      → pixel gap not main; re-diagnose
  chunk_0 ≪ chunk_4      → chunk-level asymmetry
"""
from __future__ import annotations

import os, sys, json
from pathlib import Path

import h5py
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"
OUT_DIR = os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/open_loop_eval")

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
ACTION_SEQ_LEN = 5  # cfg.action_seq_len


def build_model():
    cfg = create_libero_object_config()
    _enable_spatial_film(cfg); _enable_lang_attn_pool(cfg)
    _enable_spatial_direct_bypass(cfg); _enable_direct_regression(cfg)
    _enable_deep_action_head(cfg)
    cfg = apply_spatial_bypass_config(cfg)
    cfg.device = DEVICE; cfg.trainer.device = DEVICE
    model = create_spatial_bypass_dinov2_model(cfg)
    trainer = create_trainer(cfg)
    model.set_scaler(trainer.scaler)
    sd = torch.load(CKPT, weights_only=True, map_location=DEVICE)
    model.load_state_dict(sd, strict=True)
    model = model.to(DEVICE).eval()
    return model, trainer


def make_obs_dict(demo, t, lang_emb_t):
    agent = demo["obs"]["agentview_rgb"][t]
    eye = demo["obs"]["eye_in_hand_rgb"][t]
    joint = np.asarray(demo["obs"]["joint_states"][t], dtype=np.float32)
    grip = np.asarray(demo["obs"]["gripper_states"][t], dtype=np.float32)
    rs = np.concatenate([joint, grip], axis=-1)
    return {
        "agentview_image": (
            torch.from_numpy(agent).to(DEVICE).float()
            .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
        ),
        "eye_in_hand_image": (
            torch.from_numpy(eye).to(DEVICE).float()
            .permute(2, 0, 1).unsqueeze(0).unsqueeze(0) / 255.0
        ),
        "lang_emb": lang_emb_t,
        "robot_states": torch.from_numpy(rs).to(DEVICE).float().unsqueeze(0).unsqueeze(0),
    }


@torch.no_grad()
def predict_chunk_normalized(model, obs_dict):
    """direct_regression forward → return pred (1, 5, 7) in NORMALIZED space."""
    obs_embed, lang_embed = model._input_embeddings(obs_dict)
    B = obs_embed.shape[0]
    zero_actions = torch.zeros(B, model.action_seq_len, model.action_dim,
                               device=obs_embed.device, dtype=obs_embed.dtype)
    zero_sigma = torch.zeros(B, device=obs_embed.device, dtype=obs_embed.dtype)
    pred = model.model.model(states=obs_embed, actions=zero_actions,
                             lang_cond=lang_embed, sigma=zero_sigma)
    return pred  # (1, 5, 7)


def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    print("[setup] loading model …")
    model, trainer = build_model()
    scaler = trainer.scaler
    tasks = trainer.trainset.tasks

    # Aggregators
    # Sum of squared errors per (chunk_pos, joint) and counts
    SSE_chunk_joint = np.zeros((ACTION_SEQ_LEN, 7), dtype=np.float64)
    N_chunk_joint = np.zeros((ACTION_SEQ_LEN, 7), dtype=np.int64)
    # Per-time-bin (early/mid/late episode)
    bin_edges = [0, 25, 75, 9999]
    SSE_bin = np.zeros(len(bin_edges) - 1, dtype=np.float64)
    N_bin = np.zeros(len(bin_edges) - 1, dtype=np.int64)
    # Per-task
    per_task = {}

    files = sorted([f for f in os.listdir(DATASET_DIR) if f.endswith(".hdf5")])
    DEMOS_PER_TASK = 5
    OBS_TIMESTEPS_PER_DEMO = 30  # first 30 obs of each demo

    for fname in files:
        task_name = fname[:-len("_demo.hdf5")]
        if task_name not in tasks:
            continue
        lang_t = tasks[task_name].to(DEVICE).unsqueeze(0).float()

        path = os.path.join(DATASET_DIR, fname)
        sse_task, n_task = 0.0, 0
        with h5py.File(path, "r") as hf:
            demo_keys = sorted(list(hf["data"].keys()), key=lambda k: int(k[5:]))
            for di in range(min(DEMOS_PER_TASK, len(demo_keys))):
                demo = hf["data"][demo_keys[di]]
                T = int(demo.attrs["num_samples"])
                T_use = min(T - ACTION_SEQ_LEN, OBS_TIMESTEPS_PER_DEMO)
                for t in range(T_use):
                    obs_d = make_obs_dict(demo, t, lang_t)
                    pred_norm = predict_chunk_normalized(model, obs_d)  # (1,5,7)

                    gt_raw = np.asarray(
                        demo["actions"][t : t + ACTION_SEQ_LEN], dtype=np.float32
                    )
                    gt_t = torch.from_numpy(gt_raw).to(DEVICE).unsqueeze(0)
                    gt_norm = scaler.scale_output(gt_t)  # identity for this dataset

                    sq = ((pred_norm - gt_norm) ** 2).cpu().numpy()  # (1,5,7)
                    sq_2d = sq[0]  # (5, 7)

                    SSE_chunk_joint += sq_2d
                    N_chunk_joint += 1
                    sse_task += float(sq_2d.sum())
                    n_task += sq_2d.size

                    # time-bin (per t)
                    for bi in range(len(bin_edges) - 1):
                        if bin_edges[bi] <= t < bin_edges[bi + 1]:
                            SSE_bin[bi] += float(sq_2d.sum())
                            N_bin[bi] += sq_2d.size
                            break

        per_task[task_name] = {
            "mse_norm": float(sse_task / max(n_task, 1)),
            "n_elements": int(n_task),
        }
        print(f"  {task_name}: MSE_norm={per_task[task_name]['mse_norm']:.6f}  n={n_task}")

    # ---- Aggregations ----
    mse_chunk_joint = SSE_chunk_joint / np.maximum(N_chunk_joint, 1)  # (5,7)
    # Per chunk_pos averaged over joints
    mse_chunk_pos = mse_chunk_joint.mean(axis=1)  # (5,)
    # Per joint averaged over chunk_pos
    mse_joint = mse_chunk_joint.mean(axis=0)  # (7,)
    mse_overall = mse_chunk_joint.mean()
    mse_bin = SSE_bin / np.maximum(N_bin, 1)

    print()
    print("=== Open-loop MSE on training obs (eval mode) ===")
    print(f"Overall MSE (normalized space) : {mse_overall:.6f}")
    print(f"Reference (training final loss): 0.00441")
    print()
    print("Per chunk position (predicting offset 0..4 ahead):")
    for cp in range(ACTION_SEQ_LEN):
        print(f"  chunk_pos {cp}: MSE = {mse_chunk_pos[cp]:.6f}  RMSE = {mse_chunk_pos[cp]**0.5:.4f}")
    print()
    joint_names = [f"joint{i+1}" for i in range(6)] + ["gripper"]
    print("Per joint (averaged over chunk_pos):")
    for j, name in enumerate(joint_names):
        print(f"  {name:>7}: MSE = {mse_joint[j]:.6f}  RMSE = {mse_joint[j]**0.5:.4f}")
    print()
    print("Per time-bin (timestep t within episode):")
    bin_labels = [f"t∈[{bin_edges[i]},{bin_edges[i+1]})" for i in range(len(bin_edges)-1)]
    for bi, lbl in enumerate(bin_labels):
        print(f"  {lbl}: MSE = {mse_bin[bi]:.6f}  (n_elements={N_bin[bi]})")

    # ---- Decision ----
    if mse_overall < 0.01:
        decision = "PIXEL_GAP_CONFIRMED"
        msg = (
            f"MSE_overall={mse_overall:.4f} < 0.01 → 모델이 학습 obs 분포에서는 "
            "GT를 정확히 예측. 따라서 sim에서의 실패는 obs distribution 차이 (픽셀 gap)에서 발생. "
            "**augmentation을 1순위 ablation으로 진행**."
        )
    elif mse_overall > 0.1:
        decision = "MODEL_BROKEN"
        msg = (
            f"MSE_overall={mse_overall:.4f} > 0.1 → 학습 obs에서도 모델이 GT를 못 맞춤. "
            "픽셀 gap은 부차. **학습 paradigm을 재진단해야 함**."
        )
    else:
        decision = "INTERMEDIATE"
        msg = (
            f"MSE_overall={mse_overall:.4f} ∈ [0.01, 0.1] — 결정적이지 않음. "
            "픽셀 gap이 일부 기여하나 모델도 완벽하지 않음."
        )

    chunk_asym = float(mse_chunk_pos[-1] / max(mse_chunk_pos[0], 1e-12))
    if chunk_asym > 5:
        chunk_msg = f"chunk_pos[4] / chunk_pos[0] = {chunk_asym:.1f}× → **chunk asymmetry 의심**"
    else:
        chunk_msg = f"chunk_pos[4] / chunk_pos[0] = {chunk_asym:.1f}× → chunk-level은 균형잡힘"

    print()
    print(f"=== Decision ===\n  [{decision}] {msg}\n  {chunk_msg}")

    # ---- Plot ----
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))

    axes[0].bar(range(ACTION_SEQ_LEN), mse_chunk_pos, color="tab:blue")
    axes[0].axhline(0.00441, color="black", ls="--", alpha=0.5, label="train loss")
    axes[0].axhline(0.01, color="green", ls=":", alpha=0.5, label="0.01 threshold")
    axes[0].set_xlabel("chunk position (offset ahead)")
    axes[0].set_ylabel("MSE (normalized)")
    axes[0].set_title("Per chunk position")
    axes[0].legend()

    axes[1].bar(joint_names, mse_joint, color="tab:orange")
    axes[1].axhline(0.00441, color="black", ls="--", alpha=0.5, label="train loss")
    axes[1].set_xticklabels(joint_names, rotation=45, ha="right")
    axes[1].set_xlabel("joint")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Per joint (avg over chunk)")

    axes[2].bar(bin_labels, mse_bin, color="tab:green")
    axes[2].axhline(0.00441, color="black", ls="--", alpha=0.5, label="train loss")
    axes[2].set_xticklabels(bin_labels, rotation=20, ha="right")
    axes[2].set_xlabel("episode timestep range")
    axes[2].set_ylabel("MSE")
    axes[2].set_title("Per timestep bin")

    fig.suptitle(f"Open-loop MSE on HDF5 obs — overall={mse_overall:.5f}  decision={decision}")
    fig.tight_layout()
    out_png = os.path.join(OUT_DIR, "open_loop_mse.png")
    fig.savefig(out_png, dpi=120)
    plt.close(fig)
    print(f"[plot] saved → {out_png}")

    out = {
        "decision": decision,
        "decision_message": msg,
        "chunk_asymmetry_message": chunk_msg,
        "config": {
            "demos_per_task": DEMOS_PER_TASK,
            "obs_timesteps_per_demo": OBS_TIMESTEPS_PER_DEMO,
            "action_seq_len": ACTION_SEQ_LEN,
            "checkpoint": CKPT,
        },
        "mse_overall_normalized": float(mse_overall),
        "training_loss_reference": 0.00441,
        "mse_per_chunk_position": mse_chunk_pos.tolist(),
        "mse_per_joint": dict(zip(joint_names, mse_joint.tolist())),
        "mse_per_chunk_pos_per_joint": {
            f"chunk_{cp}": dict(zip(joint_names, mse_chunk_joint[cp].tolist()))
            for cp in range(ACTION_SEQ_LEN)
        },
        "mse_per_timestep_bin": dict(zip(bin_labels, mse_bin.tolist())),
        "mse_per_task": per_task,
    }
    out_json = os.path.join(OUT_DIR, "open_loop_eval.json")
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] saved → {out_json}")


if __name__ == "__main__":
    main()
