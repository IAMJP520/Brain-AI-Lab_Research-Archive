# Init Pool & Demo-init Rollout 진단

## TL;DR

**Init mismatch는 주범이 아닙니다.** Demo의 *자체* init state로 rollout해도 **0/30 success** (10 task × 3 demo, max_steps 200, n_warm 0). 사용자가 정한 분기 기준에 따라 → **pixel-level rendering gap이 진짜 주범**, augmentation 또는 frozen DINOv2 unfreeze 방향이 옳음.

부수 finding: bm pool과 demo pool은 disjoint하며 demo pool이 더 풍부 (varying dim 26-44 vs 11-15). 그러나 이 차이는 *지금* 모델 실패의 주된 원인이 아님.

## 진단 1: Init pool 비교 (init_pool_compare.py)

### Pool 통계 (10 task 평균)

| Pool | within-pool L1 mean | varying dims (out of 110) |
|---|---:|---:|
| bm.get_task_init_states | 0.18 ~ 0.21 | 11 ~ 15 |
| demo.attrs['init_state'] | 0.57 ~ 0.74 | 26 ~ 44 |

- bm pool은 좁고 sparse — 110-dim 중 11-15개 dim만 변화, 나머지는 0
- demo pool은 풍부 — 26-44 dim 변화 (qvel 등 추가 정보 포함)

### Pool 일치 여부

모든 task에서 **disjoint** (L1 < 1e-3 임계로 정의):
- demo→bm 최근접 L1 평균: 1.7 ~ 3.5 (task별)
- bm pool과 demo pool은 **다른 set**임 — demo는 평가 풀에 들어있지 않음

### Mean shift가 큰 dimension (top 5, task 0 예)

| dim | bm μ ± σ | demo μ ± σ | shift |
|---|---|---|---:|
| 70  | 0.000 ± 0.000 | −0.991 ± 0.000 | 0.991 |
| 82  | 0.000 ± 0.000 | −0.980 ± 0.000 | 0.980 |
| 100 | 0.000 ± 0.000 | −0.344 ± 0.001 | 0.344 |
| 0   | 0.000 ± 0.000 | +0.250 ± 0.000 | 0.250 |

→ 특정 dimension (gripper finger pos, 일부 object orient 추정)이 demo에서는 비제로 상수, bm에서는 항상 0. **bm.get_task_init_states가 truncated/template state를 반환**하는 것으로 보이며 시뮬레이터가 reset 후 그 부족분을 채우면서 demo 수집 시점의 정확한 상태와 미세하게 달라짐.

## 진단 2: Demo init으로 rollout (rollout_from_demo_init.py)

설정: `set_init_state(demo.attrs['init_state'])`, n_warm=0 (dummy step 없음), max_steps=200, 10 task × 3 demo.

| 결과 | 값 |
|---|---:|
| Success | **0/30** |
| Avg episode length | 200.0 (전부 max_steps까지) |

샘플 prediction (task 0, demo 0):
```
pred[0]=[1.053, 1.372, 2.226, -0.077, -0.037, -0.055, -0.113]
gt[0]  =[0.246, -0.517, 0.016, 0.0, 0.018, -0.0, -1.0]
```
joint3 pred 2.23 vs GT 0.016, gripper pred −0.11 vs GT −1.0. 이전 bm-init rollout과 비교해도 quality는 비슷하게 나쁨.

→ **Init state를 demo의 정확한 값으로 바꿔도 문제는 그대로**. 따라서 rollout 실패의 원인은 init이 아니라 **sim에서 렌더된 이미지가 HDF5 저장 이미지와 충분히 다르기 때문** 임이 확정.

이는 이전 obs_gap 진단의 edge_corr 값과 일관됨:
- demo init으로 sim 세팅 시 agentview edge_corr 0.82 (geometry는 잘 맞음)
- 그래도 픽셀 MAE 39.5 (uint8) 잔존 → 그 정도 차이만으로도 frozen DINOv2 + downstream을 OOD로 보냄

## 분기 결정 (사용자 기준 적용)

| 결과 | 분기 |
|---|---|
| success > 50% | init mismatch가 주범. 평가 protocol 검토 |
| **success ~ 0%** | **init은 보조. 픽셀 차이가 진짜 주범 → augmentation / unfreeze** |

**0/30 (0%) → 후자 확정.**

## MAE 단위 표

`pixel_diff_analysis.json`의 모든 MAE 값은 **uint8 [0, 255] per-channel space**입니다. 모델 입력까지의 변환:

| 단계 | 변환 | MAE 39.5 (demo_init) | MAE 42.4 (bm_init+5dummy) | MAE 55.0 (eye_in_hand bm_init) |
|---|---|---:|---:|---:|
| (1) raw uint8 | identity | 39.5 | 42.4 | 55.0 |
| (2) /255 → [0, 1] | × 1/255 | 0.155 | 0.166 | 0.216 |
| (3) ImageNet norm (std≈0.224) | × 1/(255·0.224) | **0.692** | **0.742** | **0.963** |

DINOv2가 ImageNet pretrain된 분포 안에서 채널당 dynamic range가 약 [−2.1, +2.6]임을 고려하면, **input space의 per-pixel MAE 0.69는 1σ 정규화 단위의 약 30% 수준** — 작아 보이지만 frozen encoder + trainable downstream에서는 누적되면서 충분히 큰 영향.

## 산출물

| 파일 | 내용 |
|---|---|
| `init_pool_compare.json` | bm vs demo pool 통계, pairwise distance, dim breakdown |
| `rollout_from_demo_init.json` | 30개 episode rollout 결과 |
| `../obs_gap/pixel_diff_analysis.json` | (업데이트) `__units_legend__` 추가 |
| `REPORT.md` | 본 문서 |

## 권장 다음 단계

이전 obs_gap REPORT의 우선순위가 **그대로 유지**됩니다 (Init 가설이 기각됐을 뿐, 결론은 동일):

1. **(최우선) ResNet18 trainable ablation** — 같은 config 다른 vision encoder로 baseline success 회복 여부 확인. CLAUDE.md "1.0 restored" 시점이 trainable ResNet18임과 부합.
2. **(병행) image augmentation** — color jitter, blur. DINOv2 input space의 픽셀 0.69σ 변동은 augmentation으로 흡수 가능한 범위.
3. **(3순위) DINOv2 unfreeze** — 마지막 1-2 layer만. 학습이 더 무거워지지만 가장 직접적인 fix.

새로운 정보 없으니 ablation 시작해도 됩니다.
