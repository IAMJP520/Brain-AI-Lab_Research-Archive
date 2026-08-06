"""
Step 2-3: W&B curve inspection.

Pulls the run history for the failing checkpoint via wandb.Api(),
then plots / saves the loss curves needed to distinguish:
  - Loss imbalance (B-2): main loss tracks fine until equiv warmup, then degrades
  - Other training failure: main loss never converges
  - Loss-task mismatch: main loss converges to small value but eval still fails

Outputs:
  diagnostics/baseline_recovery/wandb_curves.json  — all extracted series
  diagnostics/baseline_recovery/wandb_curves.png   — multi-panel figure
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import wandb

PROJECT_ROOT = "/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI"
DEFAULT_RUN = "0520jjang-kyungpook-national-university/mamba_vla_jp/k0t6avw0"

# -----------------------------------------------------------------------------
# Fetch
# -----------------------------------------------------------------------------

KEYS_STEP_LEVEL = [
    "_step",
    "_runtime",
    "train/loss_main",
    "train/loss_equiv",
    "train/loss_equiv_action",
    "train/equiv_lambda",
    "spatial/cond_std",
    "spatial/proj_grad_norm",
    "spatial/state_film_scale_norm",
]
KEYS_EPOCH_LEVEL = ["train_loss"]


def fetch(run_path: str) -> dict:
    api = wandb.Api()
    run = api.run(run_path)
    print(f"[wandb] fetched: {run.name} ({run.state})  steps≈{run.summary.get('_step', '?')}")

    # Use scan_history (full, not sampled) for both step- and epoch-level keys
    rows = list(run.scan_history())
    print(f"[wandb] scan_history rows: {len(rows)}")

    series = {k: [] for k in KEYS_STEP_LEVEL + KEYS_EPOCH_LEVEL}
    series["__step__"] = []
    for r in rows:
        step = r.get("_step")
        series["__step__"].append(step)
        for k in KEYS_STEP_LEVEL + KEYS_EPOCH_LEVEL:
            series[k].append(r.get(k))

    return {
        "run_name": run.name,
        "run_id": run.id,
        "config": dict(run.config),
        "summary": dict(run.summary),
        "n_rows": len(rows),
        "series": series,
    }


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------

def _to_xy(steps, vals):
    """Filter (step, val) pairs where val is not None and step is not None."""
    s = []
    v = []
    for ss, vv in zip(steps, vals):
        if ss is None or vv is None:
            continue
        try:
            v.append(float(vv))
            s.append(int(ss))
        except (TypeError, ValueError):
            continue
    return np.asarray(s), np.asarray(v)


def _approx_steps_per_epoch(epoch_steps: np.ndarray, epoch_idx: np.ndarray) -> float | None:
    """Estimate steps-per-epoch from the epoch-level loss steps."""
    if len(epoch_steps) < 2:
        return None
    diffs = np.diff(epoch_steps)
    return float(np.median(diffs))


# -----------------------------------------------------------------------------
# Plot
# -----------------------------------------------------------------------------

def plot(data: dict, out_png: str) -> None:
    s = data["series"]
    steps = s["__step__"]

    main_x, main_y = _to_xy(steps, s["train/loss_main"])
    eq_x, eq_y = _to_xy(steps, s["train/loss_equiv"])
    eqa_x, eqa_y = _to_xy(steps, s["train/loss_equiv_action"])
    lam_x, lam_y = _to_xy(steps, s["train/equiv_lambda"])
    cond_x, cond_y = _to_xy(steps, s["spatial/cond_std"])
    proj_x, proj_y = _to_xy(steps, s["spatial/proj_grad_norm"])
    scl_x, scl_y = _to_xy(steps, s["spatial/state_film_scale_norm"])
    epoch_x, epoch_y = _to_xy(steps, s["train_loss"])

    fig, axes = plt.subplots(3, 2, figsize=(14, 12))

    # (1) main + epoch-level train_loss
    ax = axes[0, 0]
    if main_x.size:
        ax.plot(main_x, main_y, lw=0.8, alpha=0.7, label="train/loss_main (per 100 steps)", color="tab:blue")
    if epoch_x.size:
        ax.plot(epoch_x, epoch_y, "o-", lw=1.5, markersize=4, label="train_loss (per epoch)", color="black")
    ax.set_yscale("log")
    ax.set_xlabel("global step")
    ax.set_ylabel("loss")
    ax.set_title("(1) Main MSE loss")
    ax.grid(alpha=0.3)
    ax.legend()

    # (2) equiv + equiv_action curves with lambda
    ax = axes[0, 1]
    if eq_x.size:
        ax.plot(eq_x, eq_y, lw=0.8, alpha=0.7, label="train/loss_equiv", color="tab:orange")
    if eqa_x.size:
        ax.plot(eqa_x, eqa_y, lw=0.8, alpha=0.7, label="train/loss_equiv_action", color="tab:red")
    ax.set_xlabel("global step")
    ax.set_ylabel("equiv loss (raw)")
    ax.set_title("(2) Equiv losses (raw, before λ scaling)")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    ax2 = ax.twinx()
    if lam_x.size:
        ax2.plot(lam_x, lam_y, lw=1.0, color="tab:green", linestyle="--", label="equiv_lambda")
        ax2.set_ylabel("λ", color="tab:green")
        ax2.tick_params(axis="y", labelcolor="tab:green")

    # (3) ratio: (lambda*equiv + lambda_action*equiv_action) / main
    ax = axes[1, 0]
    if main_x.size and eq_x.size:
        # Align by step
        eq_action_w = float(data["config"].get("equiv_action_weight", 0.5))
        m_map = dict(zip(main_x.tolist(), main_y.tolist()))
        e_map = dict(zip(eq_x.tolist(), eq_y.tolist()))
        ea_map = dict(zip(eqa_x.tolist(), eqa_y.tolist()))
        lam_map = dict(zip(lam_x.tolist(), lam_y.tolist()))
        common = sorted(set(m_map) & set(e_map))
        rs, rv = [], []
        for cs in common:
            m = m_map[cs]
            e = e_map[cs]
            ea = ea_map.get(cs, 0.0) or 0.0
            lam = lam_map.get(cs, 0.0) or 0.0
            equiv_total = lam * e + eq_action_w * ea
            if m > 0:
                rs.append(cs)
                rv.append(equiv_total / m)
        if rs:
            ax.plot(rs, rv, lw=1.0, color="tab:purple")
            ax.axhline(1.0, color="grey", linestyle=":", alpha=0.5)
            ax.set_yscale("symlog", linthresh=0.01)
    ax.set_xlabel("global step")
    ax.set_ylabel("equiv_total / main_loss")
    ax.set_title("(3) Equiv_total : main loss ratio")
    ax.grid(alpha=0.3)

    # (4) spatial/cond_std
    ax = axes[1, 1]
    if cond_x.size:
        ax.plot(cond_x, cond_y, lw=0.8, color="tab:cyan")
    ax.set_xlabel("global step")
    ax.set_ylabel("cond_std")
    ax.set_title("(4) spatial conditioning std (≪0.1 = collapse)")
    ax.grid(alpha=0.3)

    # (5) gradient norm + scale norm
    ax = axes[2, 0]
    if proj_x.size:
        ax.plot(proj_x, proj_y, lw=0.8, label="spatial_proj grad norm", color="tab:brown")
    if scl_x.size:
        ax.plot(scl_x, scl_y, lw=0.8, label="state_film scale norm", color="tab:olive")
    ax.set_xlabel("global step")
    ax.set_ylabel("norm")
    ax.set_title("(5) Spatial pathway diagnostics")
    ax.grid(alpha=0.3)
    ax.legend()

    # (6) summary text
    ax = axes[2, 1]
    ax.axis("off")
    cfg = data["config"]
    summ = data["summary"]
    text_lines = [
        f"run: {data['run_name']}  ({data['run_id']})",
        f"epochs: {cfg.get('epoch')}",
        f"equiv_lambda(max)={cfg.get('equiv_lambda')}, warmup={cfg.get('equiv_warmup')}",
        f"equiv_on_action={cfg.get('equiv_on_action')}, equiv_action_weight={cfg.get('equiv_action_weight')}",
        f"equiv_prob={cfg.get('equiv_prob')}",
        "",
        f"final train_loss = {summ.get('train_loss')}",
        f"final train/loss_main = {summ.get('train/loss_main')}",
        f"final train/loss_equiv = {summ.get('train/loss_equiv')}",
        f"final train/loss_equiv_action = {summ.get('train/loss_equiv_action')}",
        f"final equiv_lambda = {summ.get('train/equiv_lambda')}",
        f"final epoch50_average_success = {summ.get('epoch50_average_success')}",
        f"final spatial/cond_std = {summ.get('spatial/cond_std')}",
        f"final spatial/proj_grad_norm = {summ.get('spatial/proj_grad_norm')}",
    ]
    ax.text(0.0, 1.0, "\n".join(text_lines), va="top", ha="left", family="monospace", fontsize=9)

    fig.suptitle(f"W&B curves — {data['run_name']} (id={data['run_id']})", fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out_png, dpi=120)
    print(f"[plot] saved → {out_png}")


# -----------------------------------------------------------------------------
# Stats / interpretation
# -----------------------------------------------------------------------------

def summarize(data: dict, out_json: str) -> dict:
    s = data["series"]
    steps = s["__step__"]

    main_x, main_y = _to_xy(steps, s["train/loss_main"])
    eq_x, eq_y = _to_xy(steps, s["train/loss_equiv"])
    eqa_x, eqa_y = _to_xy(steps, s["train/loss_equiv_action"])
    lam_x, lam_y = _to_xy(steps, s["train/equiv_lambda"])
    cond_x, cond_y = _to_xy(steps, s["spatial/cond_std"])
    epoch_x, epoch_y = _to_xy(steps, s["train_loss"])

    cfg = data["config"]
    eq_action_w = float(cfg.get("equiv_action_weight", 0.0) or 0.0)
    eq_warmup = int(cfg.get("equiv_warmup", 0) or 0)

    steps_per_epoch = _approx_steps_per_epoch(epoch_x, np.arange(len(epoch_x)))

    # Identify step where lambda first reaches max (warmup end)
    lam_max = float(cfg.get("equiv_lambda", 0.5) or 0.5)
    warmup_end_step = None
    if lam_x.size:
        for ss, vv in zip(lam_x, lam_y):
            if vv >= lam_max - 1e-9:
                warmup_end_step = int(ss)
                break

    # Snapshots of main loss at various points
    def loss_at(arr_x, arr_y, target_step):
        if arr_x.size == 0:
            return None
        i = int(np.argmin(np.abs(arr_x - target_step)))
        return {"step": int(arr_x[i]), "value": float(arr_y[i])}

    out = {
        "run": data["run_name"],
        "run_id": data["run_id"],
        "config_subset": {
            "epoch": cfg.get("epoch"),
            "equiv_lambda": cfg.get("equiv_lambda"),
            "equiv_warmup_epochs": cfg.get("equiv_warmup"),
            "equiv_on_action": cfg.get("equiv_on_action"),
            "equiv_action_weight": cfg.get("equiv_action_weight"),
            "equiv_prob": cfg.get("equiv_prob"),
        },
        "summary_subset": {
            "train_loss_final": data["summary"].get("train_loss"),
            "train/loss_main_final": data["summary"].get("train/loss_main"),
            "train/loss_equiv_final": data["summary"].get("train/loss_equiv"),
            "train/loss_equiv_action_final": data["summary"].get("train/loss_equiv_action"),
            "train/equiv_lambda_final": data["summary"].get("train/equiv_lambda"),
            "epoch50_average_success": data["summary"].get("epoch50_average_success"),
            "spatial/cond_std_final": data["summary"].get("spatial/cond_std"),
            "spatial/proj_grad_norm_final": data["summary"].get("spatial/proj_grad_norm"),
        },
        "approx_steps_per_epoch": steps_per_epoch,
        "warmup_end_step": warmup_end_step,
        "main_loss_snapshots": {
            "first": loss_at(main_x, main_y, 100),
            "at_step_5000": loss_at(main_x, main_y, 5000),
            "at_warmup_end": loss_at(main_x, main_y, warmup_end_step) if warmup_end_step else None,
            "at_step_50000": loss_at(main_x, main_y, 50000),
            "last": {"step": int(main_x[-1]), "value": float(main_y[-1])} if main_x.size else None,
        },
        "epoch_loss_snapshots": {
            "epoch_0": {"step": int(epoch_x[0]), "value": float(epoch_y[0])} if epoch_x.size else None,
            "epoch_10": {"step": int(epoch_x[10]), "value": float(epoch_y[10])} if epoch_x.size > 10 else None,
            "epoch_20": {"step": int(epoch_x[20]), "value": float(epoch_y[20])} if epoch_x.size > 20 else None,
            "epoch_30": {"step": int(epoch_x[30]), "value": float(epoch_y[30])} if epoch_x.size > 30 else None,
            "epoch_40": {"step": int(epoch_x[40]), "value": float(epoch_y[40])} if epoch_x.size > 40 else None,
            "epoch_last": {"step": int(epoch_x[-1]), "value": float(epoch_y[-1])} if epoch_x.size else None,
        },
        "equiv_loss_max": float(eq_y.max()) if eq_y.size else None,
        "equiv_action_loss_max": float(eqa_y.max()) if eqa_y.size else None,
        "equiv_total_over_main_max": None,  # computed below
    }

    # Compute equiv_total / main ratio peak
    if main_x.size and eq_x.size:
        m_map = dict(zip(main_x.tolist(), main_y.tolist()))
        e_map = dict(zip(eq_x.tolist(), eq_y.tolist()))
        ea_map = dict(zip(eqa_x.tolist(), eqa_y.tolist()))
        lam_map = dict(zip(lam_x.tolist(), lam_y.tolist()))
        ratios = []
        for cs in sorted(set(m_map) & set(e_map)):
            m = m_map[cs]
            e = e_map[cs]
            ea = ea_map.get(cs, 0.0) or 0.0
            lam = lam_map.get(cs, 0.0) or 0.0
            equiv_total = lam * e + eq_action_w * ea
            if m > 0:
                ratios.append((cs, equiv_total / m, equiv_total, m))
        if ratios:
            peak = max(ratios, key=lambda r: r[1])
            out["equiv_total_over_main_max"] = {
                "step": int(peak[0]),
                "ratio": float(peak[1]),
                "equiv_total": float(peak[2]),
                "main_loss": float(peak[3]),
            }
            # Also report ratio at end of training
            last = ratios[-1]
            out["equiv_total_over_main_at_end"] = {
                "step": int(last[0]),
                "ratio": float(last[1]),
                "equiv_total": float(last[2]),
                "main_loss": float(last[3]),
            }

    # Save per-step data too (for any later use)
    out["raw_series"] = {
        "step": list(steps),
        **{
            k: [None if v is None else (float(v) if not isinstance(v, str) else v) for v in s[k]]
            for k in KEYS_STEP_LEVEL + KEYS_EPOCH_LEVEL
        },
    }

    Path(os.path.dirname(out_json)).mkdir(parents=True, exist_ok=True)
    with open(out_json, "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"[json] saved → {out_json}")
    return out


# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default=DEFAULT_RUN, help="W&B run path entity/project/run_id")
    parser.add_argument(
        "--out_json",
        default=os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/wandb_curves.json"),
    )
    parser.add_argument(
        "--out_png",
        default=os.path.join(PROJECT_ROOT, "diagnostics/baseline_recovery/wandb_curves.png"),
    )
    args = parser.parse_args()

    data = fetch(args.run)
    summary = summarize(data, args.out_json)
    plot(data, args.out_png)

    # Pretty print decision-relevant numbers
    print("\n=== Loss interpretation ===")
    print(f"steps/epoch ≈ {summary['approx_steps_per_epoch']}")
    print(f"warmup_end_step = {summary['warmup_end_step']}")
    print(f"main_loss snapshots: {json.dumps(summary['main_loss_snapshots'], indent=2)}")
    print(f"epoch_loss snapshots: {json.dumps(summary['epoch_loss_snapshots'], indent=2)}")
    print(f"equiv_loss max = {summary['equiv_loss_max']}")
    print(f"equiv_action_loss max = {summary['equiv_action_loss_max']}")
    print(f"equiv_total/main max = {summary.get('equiv_total_over_main_max')}")
    print(f"equiv_total/main end = {summary.get('equiv_total_over_main_at_end')}")
    print(f"epoch50_average_success = {summary['summary_subset']['epoch50_average_success']}")


if __name__ == "__main__":
    main()
