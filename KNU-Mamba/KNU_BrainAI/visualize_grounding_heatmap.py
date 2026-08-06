"""
SpatialFiLM Grounding Heatmap 시각화
=====================================
모델의 SpatialBypass encoder와 SpatialFiLM 레이어에 hook을 걸어
ResNet-18의 layer3 feature map (GAP 적용 전) 을 추출하고,
language instruction에 따른 spatial activation 패턴을 히트맵으로 시각화합니다.

Architecture summary
--------------------
  MambaVLA
  └─ img_encoder  (SpatialBypassMultiImageObsEncoder | MultiImageObsEncoder)
     └─ [per camera] SpatialBypassResNetEncoder | ResNetEncoder
        ├─ layer3  → feat3 (B, 256, H/16, W/16)  ← hook target
        └─ spatial_proj  → spatial token (B, latent_dim)
  └─ model  (ActionFLowMatching)
     └─ model  (MambaVLAPolicy)
        ├─ spatial_state_film  (SpatialFiLMLayer)
        └─ _last_spatial_cond  (B, spatial_film_dim)  ← saved during forward

Usage examples
--------------
# SpatialBypass 모델:
  python visualize_grounding_heatmap.py \\
    --checkpoint runs/libero_object_spatial_bypass/2025-xx/xx/final_model.pth \\
    --task libero_object \\
    --use_spatial_bypass \\
    --episode 0 --step 10 \\
    --save_dir visualizations/

# Standard 모델 (SpatialFiLM only):
  python visualize_grounding_heatmap.py \\
    --checkpoint runs/libero_object_spatial_film/2025-xx/xx/final_model.pth \\
    --task libero_object \\
    --use_spatial_film \\
    --episode 0 --step 10

# GradCAM 포함:
  python visualize_grounding_heatmap.py \\
    --checkpoint <ckpt> \\
    --task libero_object \\
    --use_spatial_bypass \\
    --gradcam \\
    --episode 0 --step 10

# _swap perturbation과 비교:
  python visualize_grounding_heatmap.py \\
    --checkpoint <ckpt> \\
    --task libero_object \\
    --use_spatial_bypass \\
    --compare_swap \\
    --episode 0 --step 10
"""

import os
import sys
import copy
import argparse
import logging
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

# ── sys.path 설정 (run_pro.py와 동일) ────────────────────────────────────
_project_dir = os.path.dirname(os.path.abspath(__file__))

# wandb는 project dir 추가 전에 import (local ./wandb 폴더 shadowing 방지)
if _project_dir in sys.path:
    sys.path.remove(_project_dir)
try:
    import wandb
    os.environ.setdefault("WANDB_MODE", "disabled")
except ImportError:
    pass
if _project_dir not in sys.path:
    sys.path.insert(0, _project_dir)

from configs.config import (
    create_libero_object_config,
    create_libero_spatial_config,
    create_libero_goal_config,
    create_libero_10_config,
    create_libero_90_config,
    create_config,
    _enable_spatial_film,
)
from configs.factory import create_model
from MambaVLA.utils.sim_path import sim_framework_path

# SpatialBypass 클래스 및 헬퍼는 run_pro.py에서 import
from run_pro import (
    SpatialBypassResNetEncoder,           # noqa: F401
    SpatialBypassMultiImageObsEncoder,    # noqa: F401
    SpatialBypassMambaVLA,                # noqa: F401
    apply_spatial_bypass_config,
    create_spatial_bypass_model,
)

logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
log = logging.getLogger(__name__)

# ── 지원하는 task 목록 ───────────────────────────────────────────────────
_BASE_BENCHMARKS = {
    "libero_object":  create_libero_object_config,
    "libero_spatial": create_libero_spatial_config,
    "libero_goal":    create_libero_goal_config,
    "libero_10":      create_libero_10_config,
    "libero_90":      create_libero_90_config,
}
_PRO_SUFFIXES = ["_swap", "_task", "_lan", "_object", "_env", "_temp"]


# ═══════════════════════════════════════════════════════════════════════════
# 1. Config & Model 로딩  (run_pro.py 로직을 그대로 따름)
# ═══════════════════════════════════════════════════════════════════════════

def _resolve_base_task(task: str) -> str:
    """'libero_object_swap' → 'libero_object'"""
    for sfx in _PRO_SUFFIXES:
        if task.endswith(sfx):
            candidate = task[: -len(sfx)]
            if candidate in _BASE_BENCHMARKS:
                return candidate
    return task


def load_config_and_model(args):
    """run_pro.py의 main()과 동일한 순서로 config 및 model 생성 후 checkpoint 로딩."""
    base_task = _resolve_base_task(args.task)
    cfg_fn = _BASE_BENCHMARKS.get(base_task, create_config)
    cfg = cfg_fn()

    if args.use_spatial_film:
        _enable_spatial_film(cfg)

    # PRO 벤치마크인 경우 dataset benchmark_type만 override
    if args.task != base_task:
        cfg.dataset.benchmark_type = args.task
        # dataset_path는 base task 기준 유지

    if args.use_spatial_bypass:
        cfg = apply_spatial_bypass_config(cfg)

    # 모델 생성
    if args.use_spatial_bypass:
        model = create_spatial_bypass_model(cfg)
    else:
        model = create_model(cfg)

    # Checkpoint 로딩 (run_pro.py와 동일한 경로 우선순위)
    ckpt_path = args.checkpoint
    if os.path.isdir(ckpt_path):
        for cand in ["final_model.pth", "model_state_dict.pth"]:
            full = os.path.join(ckpt_path, cand)
            if os.path.isfile(full):
                ckpt_path = full
                break
        else:
            raise FileNotFoundError(f"No checkpoint found in {args.checkpoint}")

    state_dict = torch.load(ckpt_path, map_location=args.device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(args.device)
    model.eval()
    log.info(f"Loaded checkpoint: {ckpt_path}")

    return cfg, model


# ═══════════════════════════════════════════════════════════════════════════
# 2. 데이터 로딩  (LiberoDataset.__getitem__ 방식을 직접 사용)
# ═══════════════════════════════════════════════════════════════════════════

def _find_hdf5_episode(dataset_path: str, global_ep_idx: int):
    """
    dataset_path 안의 HDF5 파일들을 정렬해서 global_ep_idx번째 demo를 찾는다.
    Returns: (file_path, local_demo_index)
    """
    hdf5_files = sorted(f for f in os.listdir(dataset_path) if f.endswith(".hdf5"))
    if not hdf5_files:
        raise FileNotFoundError(f"No .hdf5 files in {dataset_path}")

    cum = 0
    for fname in hdf5_files:
        fpath = os.path.join(dataset_path, fname)
        with h5py.File(fpath, "r") as f:
            n = len(f["data"].keys())
        if global_ep_idx < cum + n:
            return fpath, global_ep_idx - cum
        cum += n

    raise ValueError(
        f"Episode {global_ep_idx} out of range "
        f"(total demos across all files: {cum})"
    )


def load_obs(args, cfg, swap_lang: bool = False):
    """
    HDF5에서 특정 episode / step의 관측값을 로드한다.

    Parameters
    ----------
    swap_lang : bool
        True이면 lang_emb를 순서상 다음 task의 embedding으로 교체
        (perturbation 비교용)

    Returns
    -------
    obs_dict    : dict — 모델 forward 입력 형식 (device 위)
    raw_images  : dict — 시각화용 uint8 HWC numpy arrays
    task_name   : str  — pkl 키 (task 이름)
    """
    dataset_path = cfg.dataset.dataset_path
    fpath, local_ep = _find_hdf5_episode(dataset_path, args.episode)

    # 기본 benchmark type으로 pkl 로드
    base_bm = os.path.basename(os.path.normpath(dataset_path))
    task_emb_dir = sim_framework_path("language_embeddings")
    pkl_path = os.path.join(task_emb_dir, f"{base_bm}.pkl")
    if not os.path.exists(pkl_path):
        # fallback: strip suffix
        for sfx in _PRO_SUFFIXES:
            if base_bm.endswith(sfx):
                base_bm = base_bm[: -len(sfx)]
                pkl_path = os.path.join(task_emb_dir, f"{base_bm}.pkl")
                break

    with open(pkl_path, "rb") as f:
        tasks = pickle.load(f)

    task_names_list = list(tasks.keys())  # 순서 있는 task 이름 목록

    with h5py.File(fpath, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=lambda k: int(k[5:]))
        demo = f["data"][demo_keys[local_ep]]
        total_steps = int(demo.attrs["num_samples"])
        step = min(args.step, total_steps - 1)
        if args.step >= total_steps:
            log.warning(
                f"Step {args.step} >= demo length {total_steps}, "
                f"using step {step}."
            )

        agentview_np   = demo["obs"]["agentview_rgb"][step]    # (H, W, 3) uint8
        eye_in_hand_np = demo["obs"]["eye_in_hand_rgb"][step]  # (H, W, 3) uint8
        joint_np       = demo["obs"]["joint_states"][step]     # (7,)
        gripper_np     = demo["obs"]["gripper_states"][step]   # (2,)

    # task name: filename stem에서 마지막 5자 ('_demo') 제거
    fname_stem = os.path.basename(fpath).rsplit(".", 1)[0]  # 확장자 제거
    task_name = fname_stem[:-5] if fname_stem.endswith("_demo") else fname_stem

    # task_emb 가져오기
    if task_name not in tasks:
        # fallback: stem 전체 사용
        available = list(tasks.keys())
        log.warning(
            f"Task '{task_name}' not in pkl. "
            f"Available (first 5): {available[:5]}. Using first task."
        )
        task_name = available[0]

    task_emb = tasks[task_name]
    if not isinstance(task_emb, torch.Tensor):
        task_emb = torch.tensor(task_emb, dtype=torch.float32)
    task_emb = task_emb.float()

    # swap_lang: 다음 task의 embedding으로 교체
    if swap_lang:
        idx = task_names_list.index(task_name) if task_name in task_names_list else 0
        swap_name = task_names_list[(idx + 1) % len(task_names_list)]
        swap_emb = tasks[swap_name]
        if not isinstance(swap_emb, torch.Tensor):
            swap_emb = torch.tensor(swap_emb, dtype=torch.float32)
        task_emb = swap_emb.float()
        log.info(f"[swap_lang] Using embedding of '{swap_name}' instead of '{task_name}'")

    # robot states
    robot_states = np.concatenate([joint_np, gripper_np], axis=0)  # (9,)

    # obs_dict 구성 — LiberoDataset.__getitem__과 동일한 형식
    def img_to_tensor(img_hw3: np.ndarray) -> torch.Tensor:
        """uint8 HWC → float (1, 1, C, H, W) [0,1]"""
        t = torch.from_numpy(img_hw3.copy()).float().permute(2, 0, 1) / 255.0
        return t.unsqueeze(0).unsqueeze(0).to(args.device)  # (B=1, T=1, C, H, W)

    obs_dict = {
        "agentview_image":   img_to_tensor(agentview_np),
        "eye_in_hand_image": img_to_tensor(eye_in_hand_np),
        "lang_emb":          task_emb.unsqueeze(0).to(args.device),   # (1, lang_dim)
        "robot_states":      torch.from_numpy(robot_states).float()
                             .unsqueeze(0).unsqueeze(0).to(args.device),  # (1,1,9)
    }

    raw_images = {
        "agentview":   agentview_np,
        "eye_in_hand": eye_in_hand_np,
    }

    return obs_dict, raw_images, task_name


# ═══════════════════════════════════════════════════════════════════════════
# 3. Hook 등록  (기존 모델 코드 수정 없음)
# ═══════════════════════════════════════════════════════════════════════════

def register_feature_hooks(model, use_spatial_bypass: bool):
    """
    각 카메라 encoder의 layer3와 (bypass인 경우) spatial_proj ReLU에 hook 등록.

    Hook 대상:
      bypass  : model.img_encoder.encoders['{cam}'].layer3
                model.img_encoder.encoders['{cam}'].spatial_proj[1]  (ReLU)
      standard: model.img_encoder.key_model_map['{cam}'].backbone[6]  (layer3)

    Returns
    -------
    store   : dict — forward pass 시 자동으로 feature가 채워짐
    handles : list — hook 해제용 handle 목록
    """
    store = {}
    handles = []
    cam_keys = ["agentview_image", "eye_in_hand_image"]

    for cam in cam_keys:
        if use_spatial_bypass:
            enc = model.img_encoder.encoders[cam]
            layer3_mod = enc.layer3
            # spatial_proj = Sequential(Conv2d, ReLU, AdaptiveAvgPool2d, Flatten, Linear)
            sp_relu_mod = enc.spatial_proj[1]   # ReLU after 1×1 conv
        else:
            # ResNetEncoder: self.backbone = Sequential(stem×4, layer1, layer2, layer3, layer4, avgpool)
            # indices:                                   0   1   2    3     4      5      6      7      8
            enc = model.img_encoder.key_model_map[cam]
            layer3_mod = enc.backbone[6]
            sp_relu_mod = None

        # layer3 hook
        def _make_l3_hook(key):
            def _hook(module, inp, out):
                store[f"feat3_{key}"] = out.detach().cpu()
            return _hook

        h = layer3_mod.register_forward_hook(_make_l3_hook(cam))
        handles.append(h)

        # spatial_proj ReLU hook (bypass only)
        if sp_relu_mod is not None:
            def _make_sp_hook(key):
                def _hook(module, inp, out):
                    store[f"sproj_{key}"] = out.detach().cpu()
                return _hook

            h2 = sp_relu_mod.register_forward_hook(_make_sp_hook(cam))
            handles.append(h2)

    return store, handles


# ═══════════════════════════════════════════════════════════════════════════
# 4. GradCAM — obs_embed에 대한 layer3 gradient로 language grounding 추정
# ═══════════════════════════════════════════════════════════════════════════

def compute_gradcam(model, obs_dict: dict, use_spatial_bypass: bool, device: str) -> dict:
    """
    GradCAM: obs_embed (spatial conditioning 포함) 의 L2 norm을 스칼라 목표로
    layer3 feature에 대한 gradient를 구해 GradCAM 맵을 계산한다.

    언어 instruction이 달라지면 obs_embed가 달라지므로 → GradCAM도 달라짐
    → 이를 통해 language grounding 간접 검증 가능

    Returns
    -------
    gcam_maps : dict[cam_key → (H', W') Tensor]
    """
    cam_keys = ["agentview_image", "eye_in_hand_image"]
    gcam_maps = {}

    # obs_dict는 _input_embeddings에서 in-place 수정되므로 deep copy 사용
    obs_copy = {
        k: v.clone().detach().requires_grad_(False)
        for k, v in obs_dict.items()
    }

    # layer3 feature와 gradient를 저장하기 위한 hooks
    feat3_store = {}
    grad_store = {}
    handles = []

    for cam in cam_keys:
        if use_spatial_bypass:
            layer3_mod = model.img_encoder.encoders[cam].layer3
        else:
            layer3_mod = model.img_encoder.key_model_map[cam].backbone[6]

        def _make_fwd(key):
            def _fwd_hook(module, inp, out):
                feat3_store[key] = out
                out.retain_grad()
            return _fwd_hook

        def _make_bwd(key):
            def _bwd_hook(module, grad_in, grad_out):
                if grad_out[0] is not None:
                    grad_store[key] = grad_out[0].detach().cpu()
            return _bwd_hook

        h1 = layer3_mod.register_forward_hook(_make_fwd(cam))
        h2 = layer3_mod.register_full_backward_hook(_make_bwd(cam))
        handles.append(h1)
        handles.append(h2)

    model.zero_grad()
    obs_embed, _ = model._input_embeddings(obs_copy)

    # obs_embed norm을 objective로 사용
    # (language 가 바뀌면 obs_embed가 달라지고, 따라서 gradient도 달라짐)
    scalar = obs_embed.norm()
    scalar.backward()

    for h in handles:
        h.remove()

    for cam in cam_keys:
        feat = feat3_store.get(cam)
        grad = grad_store.get(cam)
        if feat is None or grad is None:
            log.warning(f"GradCAM: no gradient captured for {cam}")
            continue

        feat_cpu = feat.detach().cpu()   # (B, C, H', W')
        # channel-weighted activation (GradCAM formula)
        weights = grad.mean(dim=[2, 3], keepdim=True)   # (B, C, 1, 1)
        gcam = (weights * feat_cpu).sum(dim=1)           # (B, H', W')
        gcam = F.relu(gcam)[0]                           # (H', W')
        gcam_maps[cam] = gcam

    model.zero_grad()
    return gcam_maps


# ═══════════════════════════════════════════════════════════════════════════
# 5. Heatmap 유틸리티
# ═══════════════════════════════════════════════════════════════════════════

def feat_to_heatmap(feat: torch.Tensor, method: str = "mean") -> torch.Tensor:
    """
    feat: (C, H, W) 또는 (B, C, H, W)
    Returns: (H, W) float32 Tensor, 값 범위 [0, 1]
    """
    if feat.dim() == 4:
        feat = feat[0]   # 첫 번째 batch item

    if method == "mean":
        hm = feat.mean(dim=0)
    elif method == "l2norm":
        hm = feat.norm(dim=0)
    elif method == "max":
        hm = feat.max(dim=0).values
    else:
        raise ValueError(f"Unknown method: {method}")

    hm = hm - hm.min()
    d = hm.max()
    if d > 1e-8:
        hm = hm / d
    return hm


def resize_heatmap(hm: torch.Tensor, target_hw: tuple) -> np.ndarray:
    """(H', W') Tensor → bilinear upsample → numpy float [0, 1]"""
    h = hm.unsqueeze(0).unsqueeze(0).float()
    h = F.interpolate(h, size=target_hw, mode="bilinear", align_corners=False)
    return h.squeeze().numpy()


def overlay_heatmap(image_hw3: np.ndarray, heatmap_hw: np.ndarray,
                    alpha: float = 0.5) -> np.ndarray:
    """jet colormap heatmap을 RGB 이미지 위에 alpha blending."""
    cmap = cm.get_cmap("jet")
    coloured = (cmap(heatmap_hw)[:, :, :3] * 255).astype(np.uint8)
    blended = ((1 - alpha) * image_hw3.astype(float)
               + alpha * coloured.astype(float)).clip(0, 255).astype(np.uint8)
    return blended


def _normalize_np(arr: np.ndarray) -> np.ndarray:
    lo, hi = arr.min(), arr.max()
    if hi - lo > 1e-8:
        return (arr - lo) / (hi - lo)
    return arr - lo


# ═══════════════════════════════════════════════════════════════════════════
# 6. 메인 시각화 함수
# ═══════════════════════════════════════════════════════════════════════════

def _run_forward(model, obs_dict: dict, cfg, device: str):
    """
    hook이 등록된 상태에서 forward pass 실행.
    policy (MambaVLAPolicy)까지 통과시켜 _last_spatial_cond를 채운다.
    """
    with torch.no_grad():
        # (1) Image encoder → obs_embed  (이 과정에서 layer3 hook 발동)
        obs_embed, lang_embed = model._input_embeddings(obs_dict)

        # (2) Policy forward (dummy actions/sigma)
        # MambaVLA.model = ActionFLowMatching, ActionFLowMatching.model = MambaVLAPolicy
        policy = model.model.model   # MambaVLAPolicy
        dummy_actions = torch.zeros(
            1, cfg.action_seq_len, cfg.action_dim, device=device
        )
        dummy_sigma = torch.tensor([0.5], device=device)
        _ = policy(
            states=obs_embed,
            actions=dummy_actions,
            lang_cond=lang_embed,
            sigma=dummy_sigma,
        )

    return obs_embed, lang_embed


def visualize(args):
    os.makedirs(args.save_dir, exist_ok=True)

    # ── 모델 및 데이터 로드 ──────────────────────────────────────────────
    cfg, model = load_config_and_model(args)

    # 원본 instruction
    obs_dict_orig, raw_images, task_name = load_obs(args, cfg, swap_lang=False)
    log.info(f"Task: {task_name} | Episode {args.episode} | Step {args.step}")

    # swap 비교용 데이터 (--compare_swap 플래그)
    obs_dict_swap = None
    if args.compare_swap:
        # obs_dict를 deep copy해서 lang_emb만 swap
        obs_dict_swap_full, _, _ = load_obs(args, cfg, swap_lang=True)
        obs_dict_swap = obs_dict_swap_full

    # ── Hook 등록 및 forward pass (원본) ────────────────────────────────
    store_orig, handles_orig = register_feature_hooks(model, args.use_spatial_bypass)
    obs_embed_orig, lang_embed_orig = _run_forward(model, obs_dict_orig, cfg, args.device)
    for h in handles_orig:
        h.remove()

    # spatial_cond 저장값 읽기
    policy = model.model.model
    spatial_cond_orig = None
    if hasattr(policy, "_last_spatial_cond") and policy._last_spatial_cond is not None:
        spatial_cond_orig = policy._last_spatial_cond.cpu()  # (1, spatial_film_dim)

    # ── Hook 등록 및 forward pass (swap, optional) ───────────────────────
    store_swap = {}
    if obs_dict_swap is not None:
        store_swap_hooks, handles_swap = register_feature_hooks(model, args.use_spatial_bypass)
        _run_forward(model, obs_dict_swap, cfg, args.device)
        for h in handles_swap:
            h.remove()
        store_swap = store_swap_hooks

    # ── GradCAM (optional) ───────────────────────────────────────────────
    gradcam_maps = {}
    if args.gradcam:
        log.info("GradCAM 계산 중...")
        # obs_dict_orig는 _run_forward에서 이미 in-place 수정됨
        # → 새로 로드 (args는 그대로이므로 reload 가능)
        obs_dict_gc, _, _ = load_obs(args, cfg, swap_lang=False)
        gradcam_maps = compute_gradcam(
            model, obs_dict_gc, args.use_spatial_bypass, args.device
        )

    # ── 서브플롯 구성 ────────────────────────────────────────────────────
    cam_keys  = ["agentview_image", "eye_in_hand_image"]
    cam_names = ["agentview",       "eye_in_hand"]

    has_sproj = args.use_spatial_bypass
    has_gcam  = bool(gradcam_maps)
    has_swap  = bool(store_swap)

    # 컬럼: [원본] [Layer3 mean] [Sproj mean]? [Diff] [GradCAM]? [Swap diff]?
    col_labels = ["Original", "Layer3\n(Ch-Mean)\n[Before Proj]"]
    if has_sproj:
        col_labels.append("SpatialProj\n(After 1×1 Conv)")
    col_labels.append("Diff\n(Proj−Raw)" if has_sproj else "L2−Mean\nDiff")
    if has_gcam:
        col_labels.append("GradCAM\n[Language\nGrounding]")
    if has_swap:
        col_labels.append("Layer3 Diff\n(Orig−Swap)\n[Lang Effect]")

    n_cols = len(col_labels)
    n_rows = len(cam_keys)

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5 * n_cols, 5 * n_rows),
                              squeeze=False)

    mode_str = "SpatialBypass" if args.use_spatial_bypass else "Standard"
    film_str  = " | SpatialFiLM=ON" if args.use_spatial_film else ""
    fig.suptitle(
        f"SpatialFiLM Grounding Heatmap  [{mode_str}{film_str}]\n"
        f"Task: {task_name}\n"
        f"Episode {args.episode}  |  Step {args.step}",
        fontsize=11, fontweight="bold", y=1.01,
    )

    for row, (cam_key, cam_name) in enumerate(zip(cam_keys, cam_names)):
        raw = raw_images[cam_name]   # (H, W, 3) uint8
        H, W = raw.shape[:2]

        col = 0

        # ── Col 0: 원본 이미지 ────────────────────────────────────────────
        axes[row, col].imshow(raw)
        axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # ── Col 1: Layer3 channel mean ────────────────────────────────────
        feat3 = store_orig.get(f"feat3_{cam_key}")
        hm_mean_rs = None
        if feat3 is not None:
            hm_mean = feat_to_heatmap(feat3, method="mean")
            hm_mean_rs = resize_heatmap(hm_mean, (H, W))
            axes[row, col].imshow(overlay_heatmap(raw, hm_mean_rs))
        else:
            axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                transform=axes[row, col].transAxes)
        axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # ── Col 2: SpatialProj ReLU (bypass only) ────────────────────────
        hm_sp_rs = None
        if has_sproj:
            sproj = store_orig.get(f"sproj_{cam_key}")
            if sproj is not None:
                hm_sp = feat_to_heatmap(sproj, method="mean")
                hm_sp_rs = resize_heatmap(hm_sp, (H, W))
                axes[row, col].imshow(overlay_heatmap(raw, hm_sp_rs))
            else:
                axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                    transform=axes[row, col].transAxes)
            axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
            axes[row, col].axis("off")
            col += 1

        # ── Col 3: Diff heatmap ───────────────────────────────────────────
        if has_sproj and hm_mean_rs is not None and hm_sp_rs is not None:
            diff = _normalize_np(hm_sp_rs - hm_mean_rs)
            axes[row, col].imshow(overlay_heatmap(raw, diff))
        elif feat3 is not None and hm_mean_rs is not None:
            hm_l2 = feat_to_heatmap(feat3, method="l2norm")
            hm_l2_rs = resize_heatmap(hm_l2, (H, W))
            diff = _normalize_np(hm_l2_rs - hm_mean_rs)
            axes[row, col].imshow(overlay_heatmap(raw, diff))
        else:
            axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                transform=axes[row, col].transAxes)
        axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
        axes[row, col].axis("off")
        col += 1

        # ── Col 4: GradCAM (optional) ─────────────────────────────────────
        if has_gcam:
            gcam = gradcam_maps.get(cam_key)
            if gcam is not None:
                gcam_rs = _normalize_np(resize_heatmap(gcam, (H, W)))
                axes[row, col].imshow(overlay_heatmap(raw, gcam_rs))
            else:
                axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                    transform=axes[row, col].transAxes)
            axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
            axes[row, col].axis("off")
            col += 1

        # ── Col 5: Swap diff (orig - swap, language effect) ───────────────
        if has_swap:
            feat3_swap = store_swap.get(f"feat3_{cam_key}")
            if feat3 is not None and feat3_swap is not None:
                hm_orig = resize_heatmap(feat_to_heatmap(feat3,      method="mean"), (H, W))
                hm_swap = resize_heatmap(feat_to_heatmap(feat3_swap, method="mean"), (H, W))
                lang_diff = _normalize_np(hm_orig - hm_swap)
                axes[row, col].imshow(overlay_heatmap(raw, lang_diff))
            else:
                axes[row, col].text(0.5, 0.5, "N/A", ha="center", va="center",
                                    transform=axes[row, col].transAxes)
            axes[row, col].set_title(f"{cam_name}\n{col_labels[col]}", fontsize=9)
            axes[row, col].axis("off")
            col += 1

    plt.tight_layout()

    # ── 저장 ─────────────────────────────────────────────────────────────
    suffix = ""
    if args.gradcam:
        suffix += "_gradcam"
    if args.compare_swap:
        suffix += "_swap"
    save_name = (
        f"heatmap_{args.task}_ep{args.episode:03d}_step{args.step:04d}{suffix}.png"
    )
    save_path = os.path.join(args.save_dir, save_name)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()

    log.info(f"Saved: {save_path}")
    print(f"\n[Done] Saved heatmap to: {save_path}")

    # spatial_cond 통계 출력
    if spatial_cond_orig is not None:
        sc = spatial_cond_orig
        log.info(
            f"spatial_cond stats: mean={sc.mean():.4f}, "
            f"std={sc.std():.4f}, "
            f"min={sc.min():.4f}, max={sc.max():.4f}"
        )


# ═══════════════════════════════════════════════════════════════════════════
# 7. argparse
# ═══════════════════════════════════════════════════════════════════════════

def parse_args():
    parser = argparse.ArgumentParser(
        description="SpatialFiLM Grounding Heatmap 시각화",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # 필수 인자
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Checkpoint 파일(.pth) 또는 디렉토리 경로 "
             "(디렉토리인 경우 final_model.pth 또는 model_state_dict.pth 탐색)",
    )
    parser.add_argument(
        "--task", type=str, required=True,
        choices=list(_BASE_BENCHMARKS.keys()),
        help="LIBERO task suite 이름 (libero_object, libero_spatial, …)",
    )

    # 인덱스
    parser.add_argument("--episode", type=int, default=0,
                        help="전체 에피소드 인덱스 (0-based, 파일 전체 기준)")
    parser.add_argument("--step",    type=int, default=0,
                        help="에피소드 내 timestep 인덱스")

    # 저장/장치
    parser.add_argument("--save_dir", type=str, default="visualizations",
                        help="히트맵 저장 폴더")
    parser.add_argument("--device",   type=str, default="cuda",
                        choices=["cuda", "cpu"],
                        help="실행 장치")

    # 모델 플래그 (학습 시 사용한 플래그와 일치해야 함)
    parser.add_argument(
        "--use_spatial_film", action="store_true",
        help="SpatialFiLM conditioning 활성화 (학습 시 --use_spatial_film 사용한 경우)",
    )
    parser.add_argument(
        "--use_spatial_bypass", action="store_true",
        help="SpatialBypassResNetEncoder 사용 (학습 시 --use_spatial_bypass 사용한 경우)",
    )

    # 추가 시각화 옵션
    parser.add_argument(
        "--gradcam", action="store_true",
        help="GradCAM 계산 추가 (obs_embed gradient → layer3, language grounding 간접 검증)",
    )
    parser.add_argument(
        "--compare_swap", action="store_true",
        help="같은 이미지에 swapped language instruction을 주고 "
             "layer3 activation 차이를 비교 (language grounding 직접 검증)",
    )

    return parser.parse_args()


# ═══════════════════════════════════════════════════════════════════════════
# 8. Entry point
# ═══════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    args = parse_args()

    if args.device == "cuda" and not torch.cuda.is_available():
        log.warning("CUDA not available, falling back to cpu")
        args.device = "cpu"

    visualize(args)
