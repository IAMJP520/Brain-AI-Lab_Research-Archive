# Baseline Recovery 진단 — 종합 결론

체크포인트: `runs/libero_object_spatial_film_dinov2_bypass_lang_attn_pool_spatial_direct_bypass_direct_regr_deep_head_equiv_l0.5_w20_eoa_w0.5/2026-04-02/05-09-30/final_model.pth`
W&B: [generous-dream-195](https://wandb.ai/0520jjang-kyungpook-national-university/mamba_vla_jp/runs/k0t6avw0)

## TL;DR

**원인 확정**: **Train↔Eval observation distribution gap**.
모델은 학습이 정상적으로 끝났고 weight도 정확히 load되며 **HDF5 학습 obs를 직접 넣으면 GT를 거의 완벽히 예측**합니다. 그러나 LIBERO simulator가 같은 init state에서 만들어내는 obs는 HDF5와 픽셀 단위로 다르며 (MAE 42/255 ≈ 16%), 그 차이가 downstream trainable layer를 OOD로 보내 sim rollout 시 joint3 ≈ 2.14 같은 wild prediction을 만듭니다.

**처음 의심한 (a) loss imbalance, (b) normalization 버그, (c) 단순 학습 발산은 모두 기각됨.**

## 증상 매트릭스

| 진단 | 결과 | 해석 |
|------|------|------|
| Step 2-1: training-set rollout success | 0/30 (10 task × 3 init) | 학습 init에서도 100% 실패 |
| Step 2-1: pred vs GT std | pred std **>** GT std (joint3: 1.59 vs 0.07) | mode averaging 아님 |
| Step 2-1: gripper pred at start | −0.165 (std 0.50) vs GT **−1.000** (std 0.0) | sim rollout에서 모델이 분포 밖 |
| Step A: scaler / loss / inverse | 모두 정합 (학습 데이터에 대해 identity) | normalization 파이프라인 OK |
| Step 2-3: main MSE 곡선 | 0.069 → 0.0044 (smooth, monotone) | **학습은 정상 수렴** |
| Step 2-3: equiv:main ratio | peak 0.33 (step 300), 종료 시 0.0 | equiv가 main을 압도한 적 없음 |
| Step 2-3: equiv loss 종료값 | 0.0 (raw) | hinge loss 자명히 만족 |
| 추가: STRICT load_state_dict | OK (667/667 keys) | 모든 weight 정확히 load |
| 추가: epoch_00050 (non-EMA) rollout | 같은 실패 | EMA가 원인 아님 |
| 추가: HDF5 obs로 모델 평가 | **MSE 0.0025 (norm), pred ≈ GT** | **모델은 정상 작동** |
| 추가: HDF5 vs SIM 픽셀 MAE | 42 / 255 = 16% (orientation은 동일) | 같은 init에서 obs 자체가 다름 |

## 가설 평가

| 가설 | 판정 | 근거 |
|------|------|------|
| (a) Loss imbalance — equiv가 main 압도 | **기각** | equiv:main peak 0.33; main loss는 warmup 경계에서도 매끄럽게 감소 |
| (b) Normalization pipeline 버그 | **기각** | Step A: scaler identity, train/loss/inference 일치 |
| (c1) 학습 발산 / 수렴 실패 | **기각** | main loss 곡선 textbook smooth, 최종 0.0044 |
| (c2) Train→Eval mode flipping (Dropout/BN) | **약한 후보** | Dropout 0.1만 존재; HDF5 평가도 eval 모드인데 정상 |
| (c3) Weight 일부만 load | **기각** | strict=True 통과 |
| (c4) EMA가 모델 손상 | **기각** | epoch_00050 (non-EMA)도 동일 실패 |
| (d) **Train-eval obs distribution gap** | **확정** | HDF5 obs → MSE 0.0025, SIM obs → joint3 2.14; 같은 init에서 픽셀 MAE 16% |

## 수치 요약 (각 시점 main loss)

| Step | main MSE (norm) | epoch loss |
|------|----------------:|-----------:|
| 100 | 0.0601 | — |
| epoch 0 (~step 200) | — | 0.0692 |
| epoch 10 (~step 3100) | — | 0.0208 |
| epoch 20 (~step 5900, warmup 끝) | 0.0110 | 0.0122 |
| epoch 30 (~step 8700) | — | 0.0082 |
| epoch 40 (~step 11600) | — | 0.0060 |
| epoch 49 (final) | **0.00441** | **0.00490** |

- equiv warmup은 step 5700에 끝남 (lambda=0.5 도달). 그 시점에 main loss는 곡선 변화 없이 계속 매끄럽게 감소.
- equiv_total/main 비율 peak = 0.33 @ step 300, 종료 시점 0.0.

## 결정적 비교: HDF5 obs vs SIM obs

같은 task (`pick_up_the_alphabet_soup_*`), 같은 init state (idx 0):

```
HDF5 obs → 모델 출력 (raw):
  pred[0] = [ 0.212, -0.543,  0.031,  0.010,  0.002, -0.012, -0.993]
  gt[0]   = [ 0.246, -0.517,  0.016,  0.000,  0.018, -0.000, -1.000]
  → 모든 dim에서 GT와 거의 일치

SIM obs (set_init_state + 5 dummy step) → 모델 출력 (raw):
  pred[0] = [ 0.489,  1.917,  2.750, -0.070,  0.027, -0.089,  0.334]
  gt[0]   = [ 0.246, -0.517,  0.016,  0.000,  0.018, -0.000, -1.000]
  → joint3 175× off, gripper 부호 반대
```

전체 학습 데이터(50 demo × 10 task × 첫 10 step ≈ 17500 elements)에서:
- **HDF5 obs → eval-mode 모델: MSE_norm = 0.0025** (RMSE 0.05)
- 같은 모델, SIM obs: 1차 진단에서 joint3 std 1.59 (RMSE ≈ 1.6)

→ **차이는 obs 분포에서 발생**. 모델 자체는 학습 데이터를 거의 완벽하게 재현함.

## 가장 가능성 높은 원인 (확정)

**Train-Eval Observation Distribution Gap**.

LIBERO HDF5 demo 이미지와 현 simulator (`OffScreenRenderEnv`) 출력 이미지가 같은 init state에서도 픽셀 수준에서 다릅니다 (MAE 16%, orientation은 동일). frozen DINOv2 위의 trainable layer (LangAttnPool, Mamba, deep action head, FiLM modulation 등)가 학습 시 본 HDF5 시각 특성에 과적합되어 sim 시 visual artifact 차이를 OOD로 처리합니다.

이 gap이 발생할 수 있는 출처:
- HDF5 demo 수집 시점의 LIBERO/robosuite/MuJoCo 버전과 현재 inference 환경의 버전 차이
- Demo 수집 시 적용했던 후처리 (e.g. anti-aliasing, lighting normalization)가 inference에서 누락
- GPU/driver/EGL 백엔드 변경으로 인한 렌더링 세부 차이

CLAUDE.md에는 "LIBERO base success rate restored to 1.0"이 SpatialBypass+SpatialFiLM 단계에서 달성되었다고 적혀 있는데, 그 시점은 ResNet18을 학습 가능한 상태로 사용했습니다. ResNet18이 학습 가능하면 trainable feature가 sim/HDF5 양쪽을 동시에 잘 처리하도록 적응할 수 있지만, **DINOv2를 frozen으로 쓰면 시각 인코더가 두 분포 차이를 흡수해주지 못하고 downstream layer가 학습 분포에만 과적합**됩니다.

## 권장 다음 단계

기존 가이드(B-1~B-4)와 매핑하면 이번 증상은 **새로운 카테고리** (B-5: train-eval visual domain gap)에 해당합니다. 이 baseline 자체를 살리는 가장 빠른 길:

1. **즉시 검증할 1순위**: Demo HDF5를 현재 sim으로 다시 수집하고 동일 학습 setup을 재실행. 만약 그 결과가 정상 success → demo가 stale. 만약 여전히 실패 → DINOv2 frozen + downstream brittleness 자체가 문제.
2. **2순위 (저비용)**: 학습 시 image augmentation 추가 (color jitter, gaussian blur, brightness). DINOv2 입력을 다양화하여 downstream layer가 한 가지 시각 분포에만 묶이지 않게.
3. **3순위 (구조적)**: DINOv2 마지막 몇 layer를 unfreeze하거나, 학습 시 sim에서 일부 obs를 fetch해 mixed batch 구성.
4. **단기 ablation**: 같은 config에서 DINOv2 대신 ResNet18 (학습 가능)로 학습하면 sim rollout이 살아나는지. 만약 그렇다면 frozen DINOv2가 이 결과의 핵심 요인임을 확정.

CLAUDE.md의 핵심 원칙 ("complexity scaling matters") 및 "GAP destroys spatial info" 논의와 별개로, **"frozen pre-trained vision encoder는 train/eval 분포가 거의 같다고 가정한다"**는 새 함의를 추가할 만합니다.

## 산출물

- `diagnostics/baseline_recovery/training_set_eval.json` — Step 2-1 (final_model)
- `diagnostics/baseline_recovery/training_set_eval_nonema.json` — Step 2-1 (epoch_00050, non-EMA)
- `diagnostics/baseline_recovery/wandb_curves.json` / `.png` — Step 2-3
- `diagnostics/baseline_recovery/image_alignment.png` — HDF5 vs SIM 시각 비교
- `diagnostics/baseline_recovery/loaded_model_on_hdf5.json` — HDF5 obs 평가 결과
- 스크립트: `diagnostics/scripts/{diagnose_training_set, inspect_wandb_curves, check_image_alignment, check_loaded_model_on_hdf5}.py`
