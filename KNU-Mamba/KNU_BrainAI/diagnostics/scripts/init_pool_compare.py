"""
Compare LIBERO benchmark eval init pool vs demo collection init pool.

For each task:
  - bm.get_task_init_states(task_id)        → 50 eval init states  (110-dim each)
  - f['data']['demo_X'].attrs['init_state'] → 50 demo init states  (110-dim each)

Compute:
  - within-pool min L1 distance between distinct states (sampling diversity)
  - cross-pool: nearest demo for each bm init, vice versa
  - element-wise std along sample dim → which dimensions vary across pool
"""
import os, sys, json
from pathlib import Path

import h5py
import numpy as np

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DATASET_DIR = "/home/HDD/LIBERO/libero/datasets/libero_object"
OUT_DIR = os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/init_pool_analysis")

if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
os.environ.setdefault("WANDB_MODE", "disabled")

from libero.libero import benchmark as libero_benchmark


def load_pools(task_id: int, task_name: str):
    bm = libero_benchmark.get_benchmark_dict()["libero_object"]()
    bm_inits = [np.asarray(s, dtype=np.float64) for s in bm.get_task_init_states(task_id)]

    demo_inits = []
    h5_path = os.path.join(DATASET_DIR, f"{task_name}_demo.hdf5")
    with h5py.File(h5_path, "r") as f:
        demo_keys = sorted(list(f["data"].keys()), key=lambda k: int(k[5:]))
        for k in demo_keys:
            demo_inits.append(
                np.asarray(f["data"][k].attrs["init_state"], dtype=np.float64)
            )
    return np.stack(bm_inits, axis=0), np.stack(demo_inits, axis=0)


def pool_stats(name: str, pool: np.ndarray):
    """std per dimension, min within-pool L1."""
    std_per_dim = pool.std(axis=0)
    n = pool.shape[0]
    pairwise_l1 = np.zeros((n, n))
    for i in range(n):
        for j in range(n):
            pairwise_l1[i, j] = np.abs(pool[i] - pool[j]).sum()
    upper = pairwise_l1[np.triu_indices(n, k=1)]
    return {
        "n": int(n),
        "dim": int(pool.shape[1]),
        "std_per_dim_first12": std_per_dim[:12].tolist(),
        "std_per_dim_max": float(std_per_dim.max()),
        "varying_dims_count": int((std_per_dim > 1e-6).sum()),
        "within_pool_L1_min": float(upper.min()),
        "within_pool_L1_mean": float(upper.mean()),
        "within_pool_L1_max": float(upper.max()),
    }


def cross_pool(bm: np.ndarray, demo: np.ndarray):
    """For each demo, find nearest bm init (L1) and vice versa."""
    nb, nd = bm.shape[0], demo.shape[0]
    cross = np.zeros((nd, nb))
    for i in range(nd):
        for j in range(nb):
            cross[i, j] = np.abs(demo[i] - bm[j]).sum()
    nearest_bm_for_each_demo = cross.argmin(axis=1)  # shape (nd,)
    nearest_dist_demo = cross.min(axis=1)
    nearest_demo_for_each_bm = cross.argmin(axis=0)
    nearest_dist_bm = cross.min(axis=0)

    # Are pools disjoint? (define exact match as L1 < 1e-3)
    threshold = 1e-3
    n_exact_overlap = int((cross < threshold).any(axis=1).sum())  # demos that match a bm

    return {
        "nearest_bm_for_demo_first10": nearest_bm_for_each_demo[:10].tolist(),
        "nearest_bm_dist_for_demo_first10": nearest_dist_demo[:10].tolist(),
        "demo_to_bm_min_dist_distribution": {
            "min": float(nearest_dist_demo.min()),
            "median": float(np.median(nearest_dist_demo)),
            "mean": float(nearest_dist_demo.mean()),
            "max": float(nearest_dist_demo.max()),
        },
        "n_demos_with_exact_bm_match (L1<1e-3)": n_exact_overlap,
        "are_pools_disjoint (no demo within L1 1e-3 of any bm)": n_exact_overlap == 0,
    }


def per_dim_breakdown(bm: np.ndarray, demo: np.ndarray, top_k: int = 10):
    """Find dimensions where the two pools differ the most (in mean) — these are
    the dims that distinguish bm pool from demo pool."""
    bm_mean = bm.mean(axis=0)
    demo_mean = demo.mean(axis=0)
    bm_std = bm.std(axis=0)
    demo_std = demo.std(axis=0)
    mean_shift = np.abs(bm_mean - demo_mean)
    top = np.argsort(-mean_shift)[:top_k]
    rows = []
    for idx in top:
        rows.append({
            "dim_index": int(idx),
            "bm_mean": float(bm_mean[idx]),
            "bm_std": float(bm_std[idx]),
            "demo_mean": float(demo_mean[idx]),
            "demo_std": float(demo_std[idx]),
            "mean_shift_abs": float(mean_shift[idx]),
            "shift_in_pooled_std_units": float(
                mean_shift[idx] / (0.5 * (bm_std[idx] + demo_std[idx]) + 1e-12)
            ),
        })
    return rows


def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)

    bm_check = libero_benchmark.get_benchmark_dict()["libero_object"]()
    n_tasks = 10
    task_names = [
        os.path.basename(bm_check.get_task_bddl_file_path(i)).split(".")[0]
        for i in range(n_tasks)
    ]

    summary = {}
    overall_demo_to_bm_min = []
    for task_id, task_name in enumerate(task_names):
        bm_pool, demo_pool = load_pools(task_id, task_name)
        bm_stats = pool_stats("bm", bm_pool)
        demo_stats = pool_stats("demo", demo_pool)
        cross = cross_pool(bm_pool, demo_pool)
        per_dim = per_dim_breakdown(bm_pool, demo_pool, top_k=10)

        summary[f"task_{task_id}"] = {
            "task_name": task_name,
            "bm_pool_stats": bm_stats,
            "demo_pool_stats": demo_stats,
            "cross_pool": cross,
            "top10_dims_with_largest_mean_shift": per_dim,
        }
        overall_demo_to_bm_min.append(
            cross["demo_to_bm_min_dist_distribution"]["mean"]
        )

        print(f"\n[task {task_id}] {task_name}")
        print(f"  bm pool: n={bm_stats['n']}, varying dims={bm_stats['varying_dims_count']}/{bm_stats['dim']}, "
              f"within-pool L1 mean={bm_stats['within_pool_L1_mean']:.3f}")
        print(f"  demo pool: n={demo_stats['n']}, varying dims={demo_stats['varying_dims_count']}/{demo_stats['dim']}, "
              f"within-pool L1 mean={demo_stats['within_pool_L1_mean']:.3f}")
        print(f"  cross: demo→bm nearest L1 mean = "
              f"{cross['demo_to_bm_min_dist_distribution']['mean']:.3f} "
              f"(median {cross['demo_to_bm_min_dist_distribution']['median']:.3f})")
        print(f"  pools disjoint (L1<1e-3 threshold): "
              f"{cross['are_pools_disjoint (no demo within L1 1e-3 of any bm)']}")
        print("  top dims with largest mean shift:")
        for r in per_dim[:5]:
            print(f"    dim {r['dim_index']:3d}: bm μ={r['bm_mean']:+.3f}±{r['bm_std']:.3f}  "
                  f"demo μ={r['demo_mean']:+.3f}±{r['demo_std']:.3f}  "
                  f"shift={r['mean_shift_abs']:.3f} ({r['shift_in_pooled_std_units']:.1f}σ)")

    summary["overall"] = {
        "n_tasks": n_tasks,
        "demo_to_bm_min_dist_mean_across_tasks": float(np.mean(overall_demo_to_bm_min)),
        "demo_to_bm_min_dist_max_across_tasks": float(np.max(overall_demo_to_bm_min)),
    }

    out_json = os.path.join(OUT_DIR, "init_pool_compare.json")
    with open(out_json, "w") as fh:
        json.dump(summary, fh, indent=2)
    print(f"\n[json] saved → {out_json}")


if __name__ == "__main__":
    main()
