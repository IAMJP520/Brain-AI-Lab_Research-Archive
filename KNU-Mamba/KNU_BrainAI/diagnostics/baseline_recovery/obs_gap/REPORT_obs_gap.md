# Obs Gap 진단 — HDF5 vs SIM 픽셀 차이의 정체

이전 진단(`../REPORT.md`)에서 모델은 정상적으로 학습됐고 HDF5 obs로는 GT를 거의 완벽히 예측하지만 SIM obs로는 발산함을 확정. 이번 진단은 그 SIM↔HDF5 픽셀 차이가 **무엇 때문인지** 정량 분류한다.

## 핵심 발견 (요약)

차이는 **단일 원인이 아니라 두 개가 합쳐진 것**으로 분리됨:

1. **고정 렌더링 차이 (env-level)** — init state와 무관하게 항상 존재.
   - agentview 4×4 MAE grid의 상단 row가 demo_init / bm_init 두 케이스에서 **완전히 동일**한 값 (54.0, 57.5, 58.3, 57.7).
   - 즉 이 차이는 init state가 아니라 **렌더링 파이프라인 자체 (조명/배경/material)**에서 발생.
2. **Init state mismatch (eval-level)** — `bm.get_task_init_states()`로 얻는 평가 init과 demo 수집 시 사용한 init이 다름.
   - demo_0의 init과 bm.init_states[0] L1 차이 = 2.86. demo_0와 가장 가까운 bm init은 idx 36 (L1=2.83), 즉 **demo 수집 시 init이 평가 풀에 들어있지 않음**.
   - eye_in_hand edge_corr이 demo_init=0.522 → bm_init=0.140으로 급락 — 평가 init에서는 robot pose가 달라 gripper-mount 카메라가 완전히 다른 장면을 본다.

## 산출물

| 파일 | 내용 |
|---|---|
| `hdf5_vs_sim_agentview.png` | agentview: HDF5 / sim@demo_init / sim@bm_init / sim@bm_init+5dummy 4가지 + 각 diff |
| `hdf5_vs_sim_eye_in_hand.png` | eye_in_hand 동일 비교 |
| `pixel_diff_analysis.json` | per-channel MAE, 4×4 regional MAE, edge_corr, hist overlap 모두 |

## 정량 결과

### Agentview (전면 카메라, 고정 위치)

| 시나리오 | MAE | edge_corr | hist_overlap (R/G/B) |
|---|---:|---:|---|
| HDF5 vs SIM @ **demo_0의 자체 init** | **39.5** | **0.824** | 0.55 / 0.51 / 0.47 |
| HDF5 vs SIM @ bm.init_states[0] | 42.8 | 0.574 | 0.55 / 0.51 / 0.47 |
| HDF5 vs SIM @ bm.init_states[0] +5 dummy | 42.4 | 0.615 | 0.55 / 0.51 / 0.48 |

- **edge_corr 0.82**: demo의 자체 init으로 sim을 세팅하면 geometry는 거의 일치 (객체 위치, 카메라 각도 동일)
- **MAE 39.5는 그래도 남음**: 색/조명 수준에서 픽셀별 ~15% 차이가 항상 존재
- bm init으로 가면 edge_corr 0.82 → 0.57로 떨어짐 → 객체 위치/robot pose가 달라서 geometry가 변함
- histogram overlap이 세 케이스 모두 ~0.5로 동일 → init state가 아니라 **렌더링 계열에 색 분포 차이**가 있음

### Agentview 4×4 regional MAE (init 무관 고정 부분 검출)

```
demo_init                  bm_init
54.0  57.5  58.3  57.7  ←  54.0  57.5  58.3  57.7   ← 완전히 동일 (상단 1열)
44.9  45.5  40.2  45.1     46.7  48.1  44.0  49.2
37.9  37.3  34.9  37.2     38.5  38.7  43.0  43.1
23.2  16.4  19.2  23.3     23.2  29.0  31.2  23.3   ← 양 corner 동일
```

- 상단 1열 (배경/벽) MAE 54-58: 두 시나리오에서 **완전히 같은 값**
- 하단 (테이블 가장자리) MAE 16-29: 객체가 다르면 변동 (0.336 std/mean), 같으면 일치
- 위→아래 systematic gradient (54 → 23): **상단에 있는 무언가가 항상 다르게 렌더링됨** (천장/조명/배경 텍스처 의심)

### Eye_in_hand (gripper mount 카메라)

| 시나리오 | MAE | edge_corr | hist (R/G/B) |
|---|---:|---:|---|
| HDF5 vs SIM @ **demo_0의 자체 init** | 44.9 | **0.522** | 0.37 / 0.37 / 0.36 |
| HDF5 vs SIM @ bm.init_states[0] | 55.0 | **0.140** | 0.29 / 0.29 / 0.28 |
| HDF5 vs SIM @ bm.init_states[0] +5 dummy | 52.2 | 0.216 | 0.31 / 0.31 / 0.31 |

- edge_corr 0.522 → 0.140으로 **급락** — eye_in_hand는 gripper에 붙은 카메라이므로 robot pose가 다르면 보는 장면 자체가 달라짐
- demo_init에서도 edge_corr 0.522밖에 안 됨 → demo 수집 당시 robot pose와 sim에서 set_init_state로 복원한 pose 사이에 미세한 차이가 있어 gripper 위치/각도가 달라짐 (eye_in_hand는 이런 차이에 매우 민감)
- histogram overlap 0.37 (agentview의 0.55보다 더 낮음) — eye_in_hand 색 분포 차이가 더 큼

## 차이의 종류 분류

| 종류 | 증거 | 판정 |
|---|---|---|
| **전역 밝기/색조** (조명·텍스처) | hist overlap 0.5 (init과 무관히 동일), 4×4 grid 상단 row가 두 init에서 완전 동일, MAE 39.5 (demo의 자체 init이어도 잔존) | **확정 — augmentation으로 완화 가능** |
| **객체 위치 차이** | edge_corr 0.82 (demo init) → 0.57 (bm init) | **확정 — bm.init_states ≠ demo init** |
| **객체 모양/형태** | edge_corr 0.82가 그대로 — geometry는 잘 맞음 | **거의 없음 (asset 일치)** |
| **카메라 각도 차이** | agentview 상단 row의 systematic 차이 (54-58 vs 어떤 것?) | 가능성 낮음 — geometry corr은 높음. 다만 천장/배경 영역 lighting 차이는 카메라 위 위치의 sky/material 차이로도 설명됨 |
| **HDF5 image convention 불일치** | `macros_image_convention='opengl'` (HDF5 metadata) == 현재 robosuite default 'opengl' | **불일치 없음** |
| **MuJoCo/asset 버전 mismatch** | edge_corr 0.82 → 객체 형상은 일치. 다만 lighting/material은 버전에 따라 변할 수 있음 | 단정 어려움 |

## HDF5 demo 수집 출처

`f['data'].attrs`에서:
- `'tag': 'libero-v1'` — LIBERO v1 demos
- `'macros_image_convention': 'opengl'` — 현재 robosuite default와 동일 (opengl)
- `'env_name': 'Libero_Floor_Manipulation'`
- `'bddl_file'`: `chiliocosm/bddl_files/libero_object/...` — chiliocosm은 LIBERO 초기 코드 이름
- `'num_demos': 50, 'total': 7808 (총 timesteps)`

→ **공식 LIBERO v1 release demos** (사용자가 직접 재수집한 것 아님). 따라서 코드 버그가 아니라 **LIBERO 공식 demo 수집 환경 ↔ 현재 inference 환경의 미세한 렌더링 차이**가 원인일 가능성이 높음.

이전 ResNet18 (trainable) 모델은 이 차이를 학습 중에 흡수해서 성공했지만, frozen DINOv2는 그 차이를 그대로 downstream에 흘려보내 brittle해진 것.

## 다음 단계 분기 결정

| 가설 | 가능성 | 다음 액션 |
|---|---|---|
| **환경 설정 mismatch** (asset/Mujoco 버전) | 낮음 | LIBERO 공식 환경에서 데모 수집 시 사용한 robosuite/mujoco 버전 확인. 다만 edge_corr 0.82이므로 큰 차이는 아님 |
| **Init state 적용 코드 버그** | 낮음 | demo의 자체 init으로 set_init_state 했을 때도 edge_corr 0.82이라 일치는 거의 잘 됨. 코드 버그라기보다 demo 수집 시 사용한 정확한 init 흐름과 미세 차이 |
| **단순 렌더링 차이** (조명·텍스처) — augmentation으로 해결 | **높음** | 학습 시 image color jitter / brightness / blur augmentation 추가 |
| **Frozen DINOv2 + downstream brittleness** (구조적) | **높음** | DINOv2 마지막 1-2 layer unfreeze, 또는 ResNet18 (trainable)로 회귀해서 baseline 1.0 회복 후 다시 DINOv2 도입 |

## 권장 우선순위

1. **(최저비용·최고확신) ResNet18 (trainable) ablation 1회** — 같은 config (lang_attn_pool, direct_regr, deep_head, equiv 동일)로 ResNet18 학습. 만약 success가 회복되면 frozen DINOv2가 주범 확정. 실패하면 다른 config 변화 (deep_head, equiv 등)도 의심해야 함.
2. **(병행) 학습 시 image augmentation 추가** — color jitter (brightness/contrast/saturation 0.2), 가우시안 blur 약간. DINOv2 입력의 시각 분포를 인위적으로 넓혀 downstream의 over-fit을 완화.
3. (3순위) 만약 1·2 모두 실패하면 LIBERO 공식 demo 환경 재현 — 가장 비싸고 확신도 낮음.

이번 진단 결과가 1·2 시도의 근거가 됨: 차이는 픽셀 16% 수준 + init state 변경에 따른 geometry 차이로, augmentation 또는 trainable encoder가 흡수할 수 있는 종류임.
