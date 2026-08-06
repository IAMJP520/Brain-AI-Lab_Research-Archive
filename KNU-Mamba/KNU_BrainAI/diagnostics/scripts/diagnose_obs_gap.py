"""
Comprehensive obs-gap diagnostic.

Tests that disambiguate the cause of the HDF5↔SIM image mismatch.

(A) `bm.get_task_init_states(i)` vs `demo_i.attrs['init_state']`:
    are they the same set of init states or different?

(B) Render the sim from demo_i's OWN init_state (not benchmark's).
    Does that match HDF5 demo_i.frame0?

(C) Quantitative pixel diff for both agentview & eye_in_hand:
    - per-channel MAE
    - 4×4 region MAE (uniform global shift vs localized)
    - histogram comparison
    - edge-content correlation (geometry mismatch test)

Output:
  diagnostics/baseline_recovery/obs_gap/
    hdf5_vs_sim_agentview.png
    hdf5_vs_sim_eye_in_hand.png
    pixel_diff_analysis.json
"""
import os, sys, json
from pathlib import Path

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"
OUT_DIR = os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/obs_gap")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")

from libero.libero import benchmark as libero_benchmark
from libero.libero.envs import OffScreenRenderEnv

TASKS = [
    (0, "pick_up_the_alphabet_soup_and_place_it_in_the_basket"),
]


def per_channel_mae(a: np.ndarray, b: np.ndarray) -> dict:
    diff = a.astype(np.int32) - b.astype(np.int32)
    return {
        "mae_R": float(np.mean(np.abs(diff[..., 0]))),
        "mae_G": float(np.mean(np.abs(diff[..., 1]))),
        "mae_B": float(np.mean(np.abs(diff[..., 2]))),
        "mae_total": float(np.mean(np.abs(diff))),
        "mean_signed_R": float(np.mean(diff[..., 0])),
        "mean_signed_G": float(np.mean(diff[..., 1])),
        "mean_signed_B": float(np.mean(diff[..., 2])),
        "rmse_total": float(np.sqrt(np.mean(diff.astype(np.float32) ** 2))),
    }


def regional_mae(a: np.ndarray, b: np.ndarray, grid: int = 4) -> list:
    """Divide image into grid×grid cells, compute MAE per cell. Uniform = global shift."""
    H, W = a.shape[:2]
    h_step = H // grid
    w_step = W // grid
    rows = []
    for i in range(grid):
        row = []
        for j in range(grid):
            ya, yb = i * h_step, (i + 1) * h_step if i < grid - 1 else H
            xa, xb = j * w_step, (j + 1) * w_step if j < grid - 1 else W
            d = np.mean(np.abs(a[ya:yb, xa:xb].astype(np.int32) - b[ya:yb, xa:xb].astype(np.int32)))
            row.append(float(d))
        rows.append(row)
    return rows


def edge_corr(a: np.ndarray, b: np.ndarray) -> float:
    """Sobel edge magnitude correlation. Geometry-similar images → high corr (>0.9)."""
    from scipy.ndimage import sobel  # type: ignore
    ga = np.mean(a, axis=-1)
    gb = np.mean(b, axis=-1)
    ea = np.hypot(sobel(ga, 0), sobel(ga, 1))
    eb = np.hypot(sobel(gb, 0), sobel(gb, 1))
    ea = ea.flatten(); eb = eb.flatten()
    if ea.std() < 1e-9 or eb.std() < 1e-9:
        return 0.0
    return float(np.corrcoef(ea, eb)[0, 1])


def hist_overlap(a: np.ndarray, b: np.ndarray, bins: int = 32) -> dict:
    """Histogram overlap per channel (1.0 = identical, 0.0 = disjoint)."""
    out = {}
    for c, ch in enumerate(["R", "G", "B"]):
        ha, _ = np.histogram(a[..., c], bins=bins, range=(0, 256))
        hb, _ = np.histogram(b[..., c], bins=bins, range=(0, 256))
        ha = ha / ha.sum(); hb = hb / hb.sum()
        out[f"hist_overlap_{ch}"] = float(np.minimum(ha, hb).sum())
    return out


def render_init_state(bddl_file: str, state_vec: np.ndarray, n_warm: int = 0):
    """Set sim to given init state, optionally do n_warm dummy steps. Return obs."""
    env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()
    obs = env.set_init_state(init_state=state_vec)
    for _ in range(n_warm):
        dummy = np.zeros(7, dtype=np.float32); dummy[-1] = -1.0
        obs, _, _, _ = env.step(dummy)
    env.close()
    return obs


def make_panel(rows: list, out_path: str, title: str):
    """rows = list of (sub_title, image_uint8 [H,W,3] or None)."""
    n = len(rows)
    cols = max(len(r) - 1 for r in rows)  # rows entries: (label_str, *imgs)
    fig, axes = plt.subplots(n, cols, figsize=(cols * 3.2, n * 3.0))
    if n == 1:
        axes = [axes]
    for ri, (label, *imgs) in enumerate(rows):
        for ci in range(cols):
            ax = axes[ri][ci] if cols > 1 else axes[ri]
            ax.axis("off")
            if ci == 0:
                ax.text(0.0, 0.5, label, ha="left", va="center",
                        fontsize=9, family="monospace", transform=ax.transAxes)
                continue
            img_idx = ci - 1
            if img_idx < len(imgs) and imgs[img_idx] is not None:
                obj = imgs[img_idx]
                if isinstance(obj, tuple):
                    img, sub = obj
                else:
                    img, sub = obj, None
                ax.imshow(img)
                if sub:
                    ax.set_title(sub, fontsize=8)
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=120)
    plt.close(fig)


def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    bm = libero_benchmark.get_benchmark_dict()["libero_object"]()
    results = {}

    for task_id, task_name in TASKS:
        print(f"\n=== task {task_id}: {task_name} ===")
        bddl = bm.get_task_bddl_file_path(task_id)
        bm_init_states = bm.get_task_init_states(task_id)

        h5_path = os.path.join(DATASET_DIR, f"{task_name}_demo.hdf5")
        with h5py.File(h5_path, "r") as f:
            demo_keys = sorted(list(f["data"].keys()), key=lambda k: int(k[5:]))
            d0 = f["data"][demo_keys[0]]
            hdf5_agent_0 = d0["obs"]["agentview_rgb"][0].copy()
            hdf5_eye_0 = d0["obs"]["eye_in_hand_rgb"][0].copy()
            demo_init_state = np.asarray(d0.attrs["init_state"])

        # init state alignment check
        bm_init_state_0 = np.asarray(bm_init_states[0])
        align = {
            "demo_init_state_shape": list(demo_init_state.shape),
            "bm_init_state_shape": list(bm_init_state_0.shape),
            "first12_demo_init_state": demo_init_state[:12].tolist(),
            "first12_bm_init_state": bm_init_state_0[:12].tolist(),
            "L1_diff_demo_vs_bm0": float(np.abs(demo_init_state - bm_init_state_0).sum())
            if demo_init_state.shape == bm_init_state_0.shape else None,
        }

        # Find which bm_init_state matches demo_0 best
        if demo_init_state.shape == bm_init_state_0.shape:
            best_i, best_d = -1, np.inf
            for i, s in enumerate(bm_init_states):
                s_np = np.asarray(s)
                if s_np.shape != demo_init_state.shape:
                    continue
                d = float(np.abs(s_np - demo_init_state).sum())
                if d < best_d:
                    best_d = d; best_i = i
            align["bm_match_for_demo0"] = {"index": best_i, "L1": best_d}

        print(f"  alignment: {align}")

        # (A) Render sim with demo_0's OWN init_state (no warm-up) — should match HDF5 demo_0 frame 0
        sim_demo_init = render_init_state(bddl, demo_init_state, n_warm=0)
        sim_demo_agent = sim_demo_init["agentview_image"].copy()
        sim_demo_eye = sim_demo_init["robot0_eye_in_hand_image"].copy()

        # (B) Render sim with benchmark's init_states[0] (current eval path) — no warm-up
        sim_bm_init = render_init_state(bddl, bm_init_states[0], n_warm=0)
        sim_bm_agent = sim_bm_init["agentview_image"].copy()
        sim_bm_eye = sim_bm_init["robot0_eye_in_hand_image"].copy()

        # (C) Same as (B) but with 5 dummy steps (matches libero_sim.py warm-up)
        sim_bm_warm = render_init_state(bddl, bm_init_states[0], n_warm=5)
        sim_bm_warm_agent = sim_bm_warm["agentview_image"].copy()
        sim_bm_warm_eye = sim_bm_warm["robot0_eye_in_hand_image"].copy()

        # ---- Quant analysis ----
        agent_metrics = {
            "hdf5_vs_sim_demo_init": {
                **per_channel_mae(hdf5_agent_0, sim_demo_agent),
                "regional_mae_4x4": regional_mae(hdf5_agent_0, sim_demo_agent),
                "edge_corr": edge_corr(hdf5_agent_0, sim_demo_agent),
                **hist_overlap(hdf5_agent_0, sim_demo_agent),
            },
            "hdf5_vs_sim_bm_init": {
                **per_channel_mae(hdf5_agent_0, sim_bm_agent),
                "regional_mae_4x4": regional_mae(hdf5_agent_0, sim_bm_agent),
                "edge_corr": edge_corr(hdf5_agent_0, sim_bm_agent),
                **hist_overlap(hdf5_agent_0, sim_bm_agent),
            },
            "hdf5_vs_sim_bm_init_after_5_dummy": {
                **per_channel_mae(hdf5_agent_0, sim_bm_warm_agent),
                "regional_mae_4x4": regional_mae(hdf5_agent_0, sim_bm_warm_agent),
                "edge_corr": edge_corr(hdf5_agent_0, sim_bm_warm_agent),
                **hist_overlap(hdf5_agent_0, sim_bm_warm_agent),
            },
        }
        eye_metrics = {
            "hdf5_vs_sim_demo_init": {
                **per_channel_mae(hdf5_eye_0, sim_demo_eye),
                "edge_corr": edge_corr(hdf5_eye_0, sim_demo_eye),
                **hist_overlap(hdf5_eye_0, sim_demo_eye),
            },
            "hdf5_vs_sim_bm_init": {
                **per_channel_mae(hdf5_eye_0, sim_bm_eye),
                "edge_corr": edge_corr(hdf5_eye_0, sim_bm_eye),
                **hist_overlap(hdf5_eye_0, sim_bm_eye),
            },
            "hdf5_vs_sim_bm_init_after_5_dummy": {
                **per_channel_mae(hdf5_eye_0, sim_bm_warm_eye),
                "edge_corr": edge_corr(hdf5_eye_0, sim_bm_warm_eye),
                **hist_overlap(hdf5_eye_0, sim_bm_warm_eye),
            },
        }

        results[f"task_{task_id}"] = {
            "task_name": task_name,
            "init_state_alignment": align,
            "agentview_metrics": agent_metrics,
            "eye_in_hand_metrics": eye_metrics,
        }

        print()
        print("AGENTVIEW")
        for k, v in agent_metrics.items():
            print(f"  {k}: MAE={v['mae_total']:.2f}  edge_corr={v['edge_corr']:.3f}  "
                  f"hist_R={v['hist_overlap_R']:.2f}/G={v['hist_overlap_G']:.2f}/B={v['hist_overlap_B']:.2f}")
        print()
        print("EYE_IN_HAND")
        for k, v in eye_metrics.items():
            print(f"  {k}: MAE={v['mae_total']:.2f}  edge_corr={v['edge_corr']:.3f}  "
                  f"hist_R={v['hist_overlap_R']:.2f}/G={v['hist_overlap_G']:.2f}/B={v['hist_overlap_B']:.2f}")

        # Make panels
        def diff_img(a, b):
            return np.clip(np.abs(a.astype(np.int32) - b.astype(np.int32)), 0, 255).astype(np.uint8)

        agent_rows = [
            ("HDF5 frame 0",
             (hdf5_agent_0, "training-time obs")),
            ("SIM @ demo_0.init_state",
             (sim_demo_agent, "should match HDF5"),
             (diff_img(hdf5_agent_0, sim_demo_agent),
              f"|diff|, MAE={agent_metrics['hdf5_vs_sim_demo_init']['mae_total']:.1f}")),
            ("SIM @ bm.init_states[0]",
             (sim_bm_agent, "current eval init"),
             (diff_img(hdf5_agent_0, sim_bm_agent),
              f"|diff|, MAE={agent_metrics['hdf5_vs_sim_bm_init']['mae_total']:.1f}")),
            ("SIM @ bm.init_states[0] +5 dummy",
             (sim_bm_warm_agent, "after warm-up"),
             (diff_img(hdf5_agent_0, sim_bm_warm_agent),
              f"|diff|, MAE={agent_metrics['hdf5_vs_sim_bm_init_after_5_dummy']['mae_total']:.1f}")),
        ]
        make_panel(agent_rows, os.path.join(OUT_DIR, "hdf5_vs_sim_agentview.png"),
                   f"agentview comparison — {task_name}")

        eye_rows = [
            ("HDF5 frame 0", (hdf5_eye_0, "training-time obs")),
            ("SIM @ demo_0.init_state",
             (sim_demo_eye, "should match HDF5"),
             (diff_img(hdf5_eye_0, sim_demo_eye),
              f"|diff|, MAE={eye_metrics['hdf5_vs_sim_demo_init']['mae_total']:.1f}")),
            ("SIM @ bm.init_states[0]",
             (sim_bm_eye, "current eval init"),
             (diff_img(hdf5_eye_0, sim_bm_eye),
              f"|diff|, MAE={eye_metrics['hdf5_vs_sim_bm_init']['mae_total']:.1f}")),
            ("SIM @ bm.init_states[0] +5 dummy",
             (sim_bm_warm_eye, "after warm-up"),
             (diff_img(hdf5_eye_0, sim_bm_warm_eye),
              f"|diff|, MAE={eye_metrics['hdf5_vs_sim_bm_init_after_5_dummy']['mae_total']:.1f}")),
        ]
        make_panel(eye_rows, os.path.join(OUT_DIR, "hdf5_vs_sim_eye_in_hand.png"),
                   f"eye_in_hand comparison — {task_name}")

    out_json = os.path.join(OUT_DIR, "pixel_diff_analysis.json")
    with open(out_json, "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\n[json] saved → {out_json}")


if __name__ == "__main__":
    main()
