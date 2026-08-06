# CLAUDE.md — MambaVLA Project Context

## Project Overview

MambaVLA is a **Mamba-based Vision-Language-Action (VLA) model** for robotic manipulation tasks. The core research goal is improving **object-level vision-language grounding** to enable robust spatial generalization when object positions, task structures, or environmental factors change at evaluation time.

- **Affiliation**: KNU (Kyungpook National University) BrainAI Lab
- **Researcher**: JP (undergraduate researcher)
- **Project Path**: `/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI/`
- **Server**: `brainai4090`
- **Conda Env**: `mambavla` (Python 3.10)
- **Experiment Tracking**: Weights & Biases (W&B)

## Evaluation Framework

- **LIBERO**: Base robotic manipulation benchmark
- **LIBERO-PRO**: Perturbation-augmented benchmark with 5 perturbation types:
  - `_swap` — object position exchange
  - `_task` — task structure variation
  - `_lang` — language instruction variation
  - `_object` — object appearance/type variation
  - `_env` — environment variation
- LIBERO base performance is strong (success rate ~1.0); LIBERO-PRO performance collapses, especially on `_swap` and `_task`.

## Architecture

### Current Pipeline
- **Vision Encoder**: ResNet-18 + Global Average Pooling (GAP) → single scene-level vector per camera
- **Language Encoder**: CLIP
- **Backbone**: Mamba SSM
- **Action Head**: Flow Matching
- **Existing Module**: `LanguageGuidedAttention` — operates over 2 camera tokens only (not patch-level)

### Key Architectural Problem
ResNet-18 + GAP compresses all spatial locations into a single vector, **destroying object-level spatial information**. This makes object-level grounding impossible regardless of downstream attention.

### Implemented Fix: SpatialBypass + SpatialFiLM
- Adds a spatial bypass pathway with FiLM-based language conditioning
- **Resolved bugs**:
  1. **Cold start in SigmaFiLMLayer**: zeros initialization → near-zero gradients. Fixed via separate `SpatialFiLMLayer` with `std=0.01` random init + `LayerNorm`.
  2. **pos_emb offset of 1**: `emb_t` prepending without positional encoding caused off-by-one. Fixed by setting `pos_emb` shape to `seq_size + 1`.

### Target Architecture (Next Step)
Replace ResNet-18 + GAP with **DINOv2 patch tokens** + patch-level language-guided attention for true object-level grounding.

- **Challenge**: Sequence length explosion (~523 tokens with DINOv2 vs ~13 with ResNet)
- **Mitigation strategies under consideration**:
  - Hierarchical Grounding (top-K patch selection)
  - Adaptive Pooling
  - Separated Spatial/Temporal Processing

## Research Contribution Framing

**"Object-level vision-language grounding for robust robotic manipulation"**

- Originally framed as "spatial generalization" — revised after perturbation-specific diagnosis revealed grounding as the true bottleneck.
- `_swap` and `_task` failures point to inability to bind language references to specific objects in the scene.
- `_task` failures may additionally require hierarchical planning or stronger language models (potentially a separate contribution axis).

## Key Principles

1. **GAP destroys spatial info** — any fix must happen before or instead of GAP, not after.
2. **Perturbation-specific diagnosis is essential** — aggregated scores mask real failure modes.
3. **Cold start risk with zero-initialized modules** — use small random std for new pathway parameters.
4. **Contribution framing follows experimental evidence** — don't over-claim; let ablations guide the narrative.
5. **Complexity scaling matters** — ResNet→DINOv2 is a ~40x token increase; plan mitigation before implementation.
6. **`_task` failures are architecturally distinct** — likely need hierarchical planning, not just better vision.

## Codebase Conventions

- **Minimal-change preference**: extend existing `if-elif` chains rather than refactoring to new patterns (e.g., CONFIG_FACTORY) unless necessary.
- **Backup convention**: `_keep.py` suffix for significant file modifications.
- **Code style**: standard PyTorch patterns; modifications are staged incrementally.
- **Debugging approach**: ablation-driven, grounded in actual training metrics (W&B) and code-level inspection.

## Tech Stack

| Component | Tool |
|-----------|------|
| Deep Learning | PyTorch |
| SSM Backbone | Mamba SSM |
| Action Generation | Flow Matching |
| Language Encoding | CLIP |
| Vision Encoding (target) | DINOv2 |
| Object Detection (explored) | Grounding DINO |
| Benchmarks | LIBERO, LIBERO-PRO |
| Experiment Tracking | W&B |
| Dev Server | brainai4090 |

## Key Paths

### Project
- **Project Root**: `/home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI/`

### Datasets
- **LIBERO**: `/home/HDD/LIBERO/`
- **LIBERO-PRO**: `/home/HDD/LIBERO-PRO/`

<!-- 
  TODO: 서버에서 하위 구조 확인 후 아래에 추가하세요.
  find /home/HDD/LIBERO/ -maxdepth 2 -type d
  find /home/HDD/LIBERO-PRO/ -maxdepth 2 -type d
  
  예시:
  - **BDDL Files**: `/home/HDD/LIBERO/xxx/bddl/`
  - **Init States**: `/home/HDD/LIBERO/xxx/init/`
  - **Assets**: `/home/HDD/LIBERO/xxx/assets/`
-->

### Checkpoints & Outputs
- **Model Checkpoints**: `KNU_BrainAI/runs/<run_name>/<date>/<time>/final_model.pth`
- **Eval Logs**: W&B (project: `mamba_vla_jp`)
- **Diagnostics Output**: `KNU_BrainAI/diagnostics/<name>/`

## Diagnostic Tool: `diagnose_bottleneck.py`

Base vs. swap 조건에서 각 레이어의 representation을 cosine similarity로 비교해 **bottleneck 위치를 판별**하는 도구.

- similarity 높게 유지 → 그 레이어는 swap을 구분 못하고 있음 (bottleneck)
- similarity 낮아짐 → 그 레이어가 swap을 감지하고 있음 (good)

### 핵심: swap 데이터는 hdf5 없음 → `--sim_mode` 필수

`/home/HDD/LIBERO-PRO/libero/datasets/libero_object/`에는 `.bddl`, `.init` 파일만 있고 hdf5 데모가 없음.
`libero_object_swap`은 LIBERO-PRO에 시뮬레이터 benchmark로만 등록되어 있으므로, 반드시 `--sim_mode`로 실행해야 함.

### 실행 예시 (DINOv2 + SpatialBypass + LangAttnPool + DirectBypass + DirectRegression)

```bash
cd /home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI
conda activate mambavla

python diagnose_bottleneck.py \
    --checkpoint "runs/<run_name>/<date>/<time>/final_model.pth" \
    --use_dinov2 --use_spatial_bypass --use_spatial_film \
    --use_lang_attn_pool --use_spatial_direct_bypass --use_direct_regression \
    --benchmark libero_object \
    --sim_mode \
    --base_benchmark libero_object \
    --swap_benchmark libero_object_swap \
    --all_tasks --episode 0 --sim_step 200 \
    --save_dir ./diagnostics/<run_name>
```

### 플래그 대응표

| 체크포인트 이름 키워드 | 추가 플래그 |
|---|---|
| `dinov2_bypass` | `--use_dinov2 --use_spatial_bypass` |
| `spatial_film` | `--use_spatial_film` |
| `lang_attn_pool` | `--use_lang_attn_pool` |
| `spatial_direct_bypass` | `--use_spatial_direct_bypass` |
| `direct_regr` | `--use_direct_regression` |

### 주요 옵션

| 옵션 | 설명 |
|---|---|
| `--sim_mode` | hdf5 없이 시뮬레이터 직접 구동 (swap 비교 시 필수) |
| `--base_benchmark` | 원본 환경 benchmark 이름 (e.g. `libero_object`) |
| `--swap_benchmark` | 섭동 환경 benchmark 이름 (e.g. `libero_object_swap`) |
| `--all_tasks` | 전체 task에 대해 진단 실행 |
| `--sim_step` | 초기 관찰 이후 추가 step 수 (0=초기 상태) |
| `--save_dir` | 결과 PNG 저장 경로 |

## Current Status & Next Steps

- [x] SpatialBypass + SpatialFiLM implemented and debugged
- [x] LIBERO base success rate restored to 1.0
- [ ] Validate LIBERO-PRO `_object` perturbation with fixed architecture
- [ ] Evaluate DINOv2 patch token approach with patch-level language-guided attention
- [ ] Address sequence length explosion mitigation for DINOv2
- [ ] Investigate `_task` perturbation failures (hierarchical planning / stronger LM)

## Related Work

Key papers informing architectural decisions: SpatialVLA, DP3, Mamba Policy, Decision Diffuser, EquiBot, π₀, Transporter Networks.

Core lesson from Transporter Networks: **spatial visual representation quality drives robustness** — aligns with the DINOv2 direction.
