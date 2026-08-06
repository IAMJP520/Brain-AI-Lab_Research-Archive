# ACCV 2026 draft — author notes

`main.tex` is a **diagnostic/analysis paper** draft (the "1순위" angle):
it argues that VLA object-swap failure is NOT a vision-encoder (GAP) problem
but a downstream grounding/conditioning bottleneck, and verifies this with a
controlled intervention battery + a layer-wise sensitivity diagnostic.
It mirrors the MambaOut paper's "hypothesis → controlled removal → verify"
structure.

## STATUS (2026-07): full C0–C5 sweep integrated
- **Table 1** (base/swap): REAL, LIBERO-object, 50 epochs, seed 42.
  base 76.2/61.4/89.2/94.0/90.0/90.0 ; swap 0.0/0.4/0.2/0.0/0.2/0.0.
- **Table 2** (stage-wise ρ sweep C0–C5): REAL, aggregated from
  `diagnostics/C0_baseline … C5_equiv` (10 tasks each, step 0, seed 42).
  Headline: visual-token ρ fans out 0.70–0.99, final-action ρ ≈0.98 for all.
- Diagnostic script now supports baseline/ResNet via encoder-type guards +
  `--no_spatial_film`.
- STILL TODO: task/lang/object/env perturbations, other suites, temp curves,
  equivariance-alignment table (Table 3), Fig 1 render, hyper-params.

## What is real vs. placeholder
- **Prose, framing, hypotheses, methodology, experiment design**: written and
  ready to keep.
- **REAL DATA (integrated):** Table 2 (`tab:profile`) and the abstract/intro
  numbers come from the actual `diagnose_bottleneck.py` run on config C5
  (dinov2_bypass + lang_attn_pool + direct_bypass + perstep_cond + equiv),
  libero_object, 10 tasks, step 0, seed 42. The three hypotheses (H1 encoder
  sees swap ρ≈0.71; H2 SSM dilutes ρ→0.95; H3 action head ignores shortcut
  ρ 0.78→0.98) are confirmed by this run.
- **Battery renumbered to C0–C5** (was C0–C6). Old C1 ("FiLM on GAP") was
  removed: FiLM needs spatial tokens, so it is degenerate without a bypass
  encoder and is folded into C1. The diagnosed config is now **C5**.
- **Still placeholder** (`\ph{...}`, red): Table 1 (C0–C5 success rates),
  Table 3 (equivariance alignment), hyper-parameters, temp curves. I did NOT
  invent results — fill from W&B (`mamba_vla_jp`).
- **Bibliography**: entries marked `\TODO{verify}` must be checked.

## Caveats to address before submission (the data is one config/seed/step)
1. **Add the C0 baseline profile** to Table 2 / Fig 1, so the dip is shown
   to exist even WITHOUT the strong DINOv2 encoder (rules out "the dip is
   just because the encoder is good"). Train the baseline with the new flag:
   `python run_pro.py --benchmark_type libero_object --no_spatial_film`
   (a no-flag run is a BROKEN spatial-film model → base 0%), then run
   `diagnose_bottleneck.py` on that checkpoint.
2. **Average over more episodes/steps**, not just step 0 / episode 0, and
   report mean±std (the per-task PNGs are already saved under
   `diagnostics/dinov2_bypass_lap_db_perstep_equiv/`).
3. Confirm the per-task failure-mode counts (5/2/2/1) from the JSON outputs.

## Must-do before submission
1. Replace `\documentclass{llncs}` + preamble with the **official ACCV 2026
   style file**. Page limit: confirm (you said 8p; ACCV main track is usually
   longer — check the CFP).
2. Fill Table 1 (`tab:main`), Table 2 (`tab:equiv`) from W&B.
3. Generate Figures:
   - `figures/sensitivity.pdf` via `diagnose_bottleneck.py` (base vs swap,
     `--sim_mode --all_tasks`), then uncomment the `\includegraphics`.
   - `figures/temp.pdf` — success + equivariance alignment vs displacement
     on `temp_x/y{0.1..0.5}`.
4. Fill all hyper-parameters (`\ph{$E$}`, `\ph{$B$}`, ...) from run configs.
5. Rewrite the "Summary of findings" paragraph in the indicative once numbers
   exist — **keep it faithful to the actual data** (the paper's value is its
   honesty; if some intervention DID move swap, say so and adjust H2).

## If results change the story
- If C0→C5 swap success is genuinely flat/non-monotonic → keep H2 as-is
  (strongest version of the paper).
- If one intervention (e.g. C5 shortcut or C6 equiv) clearly helps swap →
  soften H2 to "vision-side *enrichment* is insufficient, but bypassing the
  SSM / adding equivariance helps", and promote that into a contribution.
