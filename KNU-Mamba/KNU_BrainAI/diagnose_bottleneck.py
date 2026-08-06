"""
diagnose_bottleneck.py — Perception vs. Action Bottleneck Diagnostic for MambaVLA (DINOv2)

사용법:
    conda activate mambavla
    cd /home/HDD/jpjang_HDD/KNU-Mamba/KNU_BrainAI

    # ── DINOv2 + SpatialBypass + LangAttnPool + DirectBypass + PerstepCond (+ Equiv 학습) ──
    # 학습 명령: run_pro.py --use_dinov2 --use_spatial_bypass --use_spatial_film
    #             --use_lang_attn_pool --use_spatial_direct_bypass --use_spatial_perstep_cond
    #             --use_spatial_equiv ...
    # libero_object 0.7 / libero_object_swap 0.0 → swap 인식이 어디서 끊기는지 진단.
    #
    # libero_object vs libero_object_swap 전체 task 비교 (시뮬레이터):
    python diagnose_bottleneck.py \
        --checkpoint "runs/libero_object_spatial_film_dinov2_bypass_lang_attn_pool_spatial_direct_bypass_perstep_cond_equiv_l0.5_w20/2026-05-14/07-27-51/final_model.pth" \
        --use_dinov2 --use_spatial_bypass --use_spatial_film \
        --use_lang_attn_pool --use_spatial_direct_bypass --use_spatial_perstep_cond \
        --benchmark libero_object \
        --sim_mode \
        --base_benchmark libero_object \
        --swap_benchmark libero_object_swap \
        --all_tasks --episode 0 --sim_step 0 \
        --save_dir ./diagnostics/dinov2_bypass_lap_db_perstep_equiv

    # 궤적 중간 시점 비교 (예: 40 step 진행 후):
    python diagnose_bottleneck.py \
        --checkpoint <path> \
        --use_dinov2 --use_spatial_bypass --use_spatial_film \
        --use_lang_attn_pool --use_spatial_direct_bypass --use_spatial_perstep_cond \
        --sim_mode --base_benchmark libero_object --swap_benchmark libero_object_swap \
        --task_idx 0 --episode 0 --sim_step 40

핵심: base 조건과 swap 조건에서 각 단계의 representation을 cosine similarity로 비교.
      어느 단계에서 similarity가 유지되는지로 bottleneck 위치를 판별한다.

본 모델은 spatial 정보를 Mamba 외에 두 개의 shortcut 경로로 action head에 주입한다:
  - spatial_direct_proj   : LangAttnPool → concat → action_pred_direct
  - spatial_perstep_proj  : LangAttnPool → 매 denoising step decoded_actions에 가산
두 경로의 base/swap 차이 보존 여부가 swap 성능의 핵심 분기점이다.
"""

import argparse
import os
import sys
import pickle
import random
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ── Project path ──────────────────────────────────────────────────────────────
_PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
if _PROJECT_DIR not in sys.path:
    sys.path.insert(0, _PROJECT_DIR)

# ── Import only what's needed (avoid heavyweight W&B init) ───────────────────
from configs.config import (
    create_libero_object_config,
    create_libero_spatial_config,
    create_libero_goal_config,
    _enable_spatial_film,
    _disable_spatial_film,
    # [LANG_ATTN_POOL / SPATIAL_SKIP / SPATIAL_SCALE]
    _enable_lang_attn_pool,
    _enable_spatial_skip,
    _enable_spatial_scale,
    # [ENHANCED_SPATIAL_PROJ]
    _enable_enhanced_spatial_proj,
    # [SPATIAL_DIRECT_BYPASS]
    _enable_spatial_direct_bypass,
    # [SPATIAL_PERSTEP_COND]
    _enable_spatial_perstep_cond,
    # [DIRECT_REGRESSION]
    _enable_direct_regression,
    # [DEEP_ACTION_HEAD]
    _enable_deep_action_head,
)
from run_pro import (
    create_spatial_bypass_dinov2_model,
    create_spatial_bypass_model,
    apply_spatial_bypass_config,
)
from configs.factory import create_model
from MambaVLA.utils.sim_path import sim_framework_path


# ═══════════════════════════════════════════════════════════════════════════════
# Sim-based observation loading
# ═══════════════════════════════════════════════════════════════════════════════

def load_obs_from_sim(benchmark_name: str, task_idx: int, episode_idx: int,
                      device: str, sim_step: int = 0, seed: int = 0):
    """
    실제 LIBERO 시뮬레이터를 구동해서 관찰을 렌더링한다.

    benchmark_name : "libero_object" 또는 "libero_object_swap" 등
    task_idx       : 태스크 인덱스 (0~9 for libero_object)
    episode_idx    : 에피소드 인덱스
    sim_step       : warmup 후 추가로 실행할 step 수 (0=초기 관찰)
    seed           : 환경 seed

    Returns:
        obs_dict  : {"agentview_image": (1,1,C,H,W), "eye_in_hand_image": (1,1,C,H,W)}
        task_name : str  (HDF5 task name, e.g. "pick_up_the_bbq_sauce_...")
    """
    from libero.libero import benchmark as libero_benchmark
    from libero.libero.envs import OffScreenRenderEnv

    bm_cls = libero_benchmark.get_benchmark_dict().get(benchmark_name)
    if bm_cls is None:
        raise ValueError(
            f"Unknown benchmark: '{benchmark_name}'. "
            f"Available: {list(libero_benchmark.get_benchmark_dict().keys())}"
        )
    bm = bm_cls()

    task_bddl = bm.get_task_bddl_file_path(task_idx)
    task_name = os.path.basename(task_bddl).split(".")[0]
    init_states = bm.get_task_init_states(task_idx)
    ep = min(episode_idx, len(init_states) - 1)

    env_args = {
        "bddl_file_name": task_bddl,
        "camera_heights": 128,
        "camera_widths":  128,
    }
    env = OffScreenRenderEnv(**env_args)
    env.seed(seed)
    env.reset()
    obs = env.set_init_state(init_state=init_states[ep])

    # Physics warmup (5 dummy steps — identical to eval_model in libero_sim.py)
    dummy = np.zeros(7)
    dummy[-1] = -1.0
    for _ in range(5):
        obs, _, _, _ = env.step(dummy)

    # Optional additional steps (to capture mid-trajectory observations)
    for _ in range(sim_step):
        obs, _, done, _ = env.step(np.zeros(7))
        if done:
            break

    env.close()

    def to_tensor(img_hwc):
        t = torch.from_numpy(img_hwc.copy()).float().permute(2, 0, 1)
        return t.unsqueeze(0).unsqueeze(0).to(device) / 255.0   # (1,1,C,H,W)

    obs_dict = {
        "agentview_image":   to_tensor(obs["agentview_image"]),
        "eye_in_hand_image": to_tensor(obs["robot0_eye_in_hand_image"]),
    }
    return obs_dict, task_name


def load_task_info_by_name(task_name: str, pkl_benchmark: str = "libero_object"):
    """
    task_name (BDDL 파일명 stem) 으로 CLIP embedding을 찾는다.
    예: "pick_up_the_bbq_sauce_and_place_it_in_the_basket"
    """
    task_emb_dir = sim_framework_path("language_embeddings")
    pkl_path = os.path.join(task_emb_dir, f"{pkl_benchmark}.pkl")
    with open(pkl_path, "rb") as f:
        tasks = pickle.load(f)

    task_emb = tasks.get(task_name)
    if task_emb is None:
        for k, v in tasks.items():
            if task_name in k or k in task_name:
                task_emb = v
                task_name = k
                break
    if task_emb is None:
        task_name = next(iter(tasks))
        task_emb  = tasks[task_name]
        print(f"  [warn] No embedding for task name, using first: '{task_name}'")

    if not isinstance(task_emb, torch.Tensor):
        task_emb = torch.tensor(task_emb, dtype=torch.float32)
    task_emb = task_emb.float()
    if task_emb.dim() == 1:
        task_emb = task_emb.unsqueeze(0).unsqueeze(0)   # (1,1,512)
    elif task_emb.dim() == 2:
        task_emb = task_emb.unsqueeze(0)                # (1,1,512)

    return task_name, task_emb


# ═══════════════════════════════════════════════════════════════════════════════
# Utilities
# ═══════════════════════════════════════════════════════════════════════════════

def set_seed(seed: int = 42):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)


def cosine_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """
    Mean cosine similarity between two tensors of the same shape.
    Flattens all dims except batch before computing.
    """
    a_f = a.reshape(a.shape[0], -1).float()
    b_f = b.reshape(b.shape[0], -1).float()
    return F.cosine_similarity(a_f, b_f, dim=-1).mean().item()


def find_hdf5_files(data_dir: str) -> list:
    return sorted(Path(data_dir).glob("*.hdf5"))


def load_obs_from_hdf5(hdf5_path: str, episode_idx: int, step_idx: int, device: str) -> dict:
    """
    Return obs_dict with images as (1, 1, C, H, W) float tensors in [0, 1].
    obs_dict keys: agentview_image, eye_in_hand_image
    """
    with h5py.File(hdf5_path, "r") as f:
        demo_keys = sorted(f["data"].keys(), key=lambda k: int(k[5:]))
        ep = min(episode_idx, len(demo_keys) - 1)
        demo = f["data"][demo_keys[ep]]
        T = int(demo.attrs["num_samples"])
        step = min(step_idx, T - 1)
        agentview  = demo["obs"]["agentview_rgb"][step]    # (H, W, C) uint8
        eye_in_hand = demo["obs"]["eye_in_hand_rgb"][step]  # (H, W, C) uint8

    def to_tensor(img_hwc):
        # → (1, 1, C, H, W) in [0, 1]
        t = torch.from_numpy(img_hwc.copy()).float()   # (H, W, C)
        t = t.permute(2, 0, 1)                        # (C, H, W)
        return t.unsqueeze(0).unsqueeze(0) / 255.0    # (1, 1, C, H, W)

    return {
        "agentview_image":   to_tensor(agentview).to(device),
        "eye_in_hand_image": to_tensor(eye_in_hand).to(device),
    }


def load_task_info(hdf5_path: str, pkl_benchmark: str = "libero_object"):
    """
    Returns (task_text, lang_emb_tensor shape (1, 1, 512)).
    Falls back gracefully if the key isn't found.
    """
    task_emb_dir = sim_framework_path("language_embeddings")
    pkl_path = os.path.join(task_emb_dir, f"{pkl_benchmark}.pkl")

    with open(pkl_path, "rb") as f:
        tasks = pickle.load(f)

    # LIBERO convention: filename without "_demo" suffix → task key
    stem = Path(hdf5_path).stem           # e.g. "SCENE10_pick_up_demo" or similar
    key  = stem[:-5] if stem.endswith("_demo") else stem

    task_emb = tasks.get(key)
    task_text = key

    if task_emb is None:
        # Try partial match
        for k, v in tasks.items():
            if key in k or k in key:
                task_emb = v
                task_text = k
                break

    if task_emb is None:
        task_text = next(iter(tasks))
        task_emb  = tasks[task_text]
        print(f"  [warn] No embedding for '{key}', using first task: '{task_text}'")

    if not isinstance(task_emb, torch.Tensor):
        task_emb = torch.tensor(task_emb, dtype=torch.float32)
    task_emb = task_emb.float()

    # Ensure shape (1, 1, 512) for MambaVLAPolicy's lang_emb Linear
    if task_emb.dim() == 1:                    # (512,)
        task_emb = task_emb.unsqueeze(0).unsqueeze(0)
    elif task_emb.dim() == 2:                  # (1, 512)
        task_emb = task_emb.unsqueeze(0)
    # already (1, 1, 512)

    return task_text, task_emb


# ═══════════════════════════════════════════════════════════════════════════════
# Diagnostic class
# ═══════════════════════════════════════════════════════════════════════════════

THRESHOLD = 0.95  # cosine sim above this → "nearly identical"


class BottleneckDiagnostic:
    """
    Register forward hooks at key points in the DINOv2 + Mamba pipeline,
    run base and swap conditions, and compare intermediate representations.
    """

    def __init__(self, model, device, action_seq_len=5, action_dim=7, sampling_steps=10):
        self.model          = model
        self.device         = device
        self.action_seq_len = action_seq_len
        self.action_dim     = action_dim
        self.sampling_steps = sampling_steps

        self._hooks = []
        self._caps  = {}   # hooks always write here; reset between conditions

        # Pre-discover architecture flags from the model itself
        img_enc  = self.model.img_encoder
        dino_enc = getattr(img_enc, 'encoder', None)   # DINOv2SpatialBypassEncoder or None
        policy   = self.model.model.model
        # Encoder type: 'dinov2' (shared .encoder with a DINOv2 .backbone),
        # 'resnet_bypass' (per-camera .encoders dict), or 'baseline' (plain
        # MultiImageObsEncoder, no spatial path). DINOv2-specific hooks are only
        # registered for 'dinov2'; the shared stages still work for the others.
        if dino_enc is not None and hasattr(dino_enc, 'backbone'):
            self._enc_type = 'dinov2'
        elif hasattr(img_enc, 'encoders'):
            self._enc_type = 'resnet_bypass'
        else:
            self._enc_type = 'baseline'
        self._has_lang_attn_pool = (dino_enc is not None) and hasattr(dino_enc, 'lang_attn_pool')
        self._has_spatial_skip   = (
            hasattr(policy, 'action_pred_skip')
            and getattr(policy, 'use_spatial_skip', False)
            and getattr(policy, 'use_spatial_film', False)
        )
        self._has_spatial_film  = getattr(policy, 'use_spatial_film', False)
        self._has_spatial_scale = getattr(policy, 'use_spatial_scale', False)
        self._has_spatial_direct_bypass = (
            hasattr(policy, 'action_pred_direct')
            and getattr(policy, 'use_spatial_direct_bypass', False)
            and getattr(policy, 'use_spatial_film', False)
        )
        self._has_direct_regression = (
            hasattr(policy, 'direct_regression_head')
            and getattr(policy, 'use_direct_regression', False)
        )
        # [SPATIAL_PERSTEP_COND] additive spatial injection into decoded_actions
        self._has_spatial_perstep_cond = (
            hasattr(policy, 'spatial_perstep_proj')
            and getattr(policy, 'use_spatial_perstep_cond', False)
            and getattr(policy, 'use_spatial_film', False)
        )

        # Pre-discover Mamba layer indices so we can register hooks later
        self._mamba_layer_indices = []
        if hasattr(policy.encoder, "layers"):
            n = len(policy.encoder.layers)
            for li in [1, 3]:
                if li < n:
                    self._mamba_layer_indices.append(li)

    # ── Hook registration ─────────────────────────────────────────────────────

    def _register_hooks(self):
        """
        Register all forward hooks. Hooks write into self._caps which is
        reset before each condition run.
        """
        img_enc  = self.model.img_encoder            # Multi-image encoder (any type)
        dino_enc = getattr(img_enc, 'encoder', None)  # DINOv2SpatialBypassEncoder or None
        policy   = self.model.model.model            # MambaVLAPolicy

        # ------------------------------------------------------------------
        # 1. DINOv2 backbone raw output  (B, 257, 384)
        #    Fires once per camera → accumulate in list
        # ------------------------------------------------------------------
        def _hook_dino_raw(module, inp, out):
            # HuggingFace Dinov2Model returns a dataclass with last_hidden_state
            hs = out.last_hidden_state if hasattr(out, "last_hidden_state") else out
            self._caps["dino_raw"].append(hs.detach().cpu())

        if self._enc_type == 'dinov2':
            self._hooks.append(
                dino_enc.backbone.register_forward_hook(_hook_dino_raw)
            )

        # ------------------------------------------------------------------
        # 2. Global projection: CLS → Linear(384, 256)
        #    Fires once per camera → accumulate
        # ------------------------------------------------------------------
        def _hook_global_proj(module, inp, out):
            self._caps["global_proj"].append(out.detach().cpu())

        if self._enc_type == 'dinov2':
            self._hooks.append(
                dino_enc.global_proj.register_forward_hook(_hook_global_proj)
            )

        # ------------------------------------------------------------------
        # 3. Spatial path — AdaptiveAvgPool2d(4×4) OR LanguageGuidedAttentionPool
        # ------------------------------------------------------------------
        if self._enc_type == 'dinov2' and self._has_lang_attn_pool:
            # [LANG_ATTN_POOL] hook on cross_attn output (before out_proj+norm)
            def _hook_lang_attn_raw(module, inp, out):
                # MultiheadAttention returns (attn_output, attn_weights)
                attn_out = out[0] if isinstance(out, tuple) else out
                self._caps["spatial_pool"].append(attn_out.detach().cpu())
            self._hooks.append(
                dino_enc.lang_attn_pool.cross_attn.register_forward_hook(_hook_lang_attn_raw)
            )

            # Hook on out_proj (final output of attention pool) = spatial_vec
            def _hook_lang_attn_proj(module, inp, out):
                self._caps["spatial_proj"].append(out.detach().cpu())
            self._hooks.append(
                dino_enc.lang_attn_pool.out_proj.register_forward_hook(_hook_lang_attn_proj)
            )
        elif self._enc_type == 'dinov2':
            # Baseline: AdaptiveAvgPool2d(4×4)
            def _hook_spatial_pool(module, inp, out):
                self._caps["spatial_pool"].append(out.detach().cpu())
            self._hooks.append(
                dino_enc.spatial_proj[0].register_forward_hook(_hook_spatial_pool)
            )

            # Spatial projection final output (B, 256)
            def _hook_spatial_proj(module, inp, out):
                self._caps["spatial_proj"].append(out.detach().cpu())
            self._hooks.append(
                dino_enc.spatial_proj.register_forward_hook(_hook_spatial_proj)
            )

        # ------------------------------------------------------------------
        # 5. Multi-camera assembled output
        #    output = (obs_embed (B,N_cam,256), spatial_embed (B,N_cam,256))
        # ------------------------------------------------------------------
        def _hook_multi_cam(module, inp, out):
            if isinstance(out, tuple) and len(out) == 2:
                obs_emb, sp_emb = out
                self._caps["multi_cam_global"]  = obs_emb.detach().cpu()
                self._caps["multi_cam_spatial"] = sp_emb.detach().cpu()
            else:
                # Baseline MultiImageObsEncoder returns a single (B, N_cam, D) tensor
                self._caps["multi_cam_global"] = out.detach().cpu()

        self._hooks.append(
            img_enc.register_forward_hook(_hook_multi_cam)
        )

        # ------------------------------------------------------------------
        # 6. State (vision) token embedding  → tok_emb output
        #    Linear(latent_dim, embed_dim) applied to global_states
        #    Fires each denoising step; state is fixed → overwrite is fine
        # ------------------------------------------------------------------
        def _hook_tok_emb(module, inp, out):
            self._caps["tok_emb"] = out.detach().cpu()

        self._hooks.append(
            policy.tok_emb.register_forward_hook(_hook_tok_emb)
        )

        # ------------------------------------------------------------------
        # 7. Mamba encoder — pre-hook for input, regular hook for output
        # ------------------------------------------------------------------
        def _hook_mamba_pre(module, inp):
            if isinstance(inp, tuple) and len(inp) > 0:
                self._caps["mamba_input"] = inp[0].detach().cpu()

        def _hook_mamba_out(module, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            self._caps["mamba_output"] = t.detach().cpu()

        self._hooks.append(policy.encoder.register_forward_pre_hook(_hook_mamba_pre))
        self._hooks.append(policy.encoder.register_forward_hook(_hook_mamba_out))

        # ------------------------------------------------------------------
        # 8. Mamba intermediate layers
        # ------------------------------------------------------------------
        def _make_layer_hook(li):
            def _h(module, inp, out):
                t = out[0] if isinstance(out, tuple) else out
                self._caps[f"mamba_layer{li + 1}"] = t.detach().cpu()
            return _h

        for li in self._mamba_layer_indices:
            self._hooks.append(
                policy.encoder.layers[li].register_forward_hook(_make_layer_hook(li))
            )

        # ------------------------------------------------------------------
        # 9. Action head — pre-hook for input (pre-action feature) + output
        #    Priority: [SPATIAL_DIRECT_BYPASS] > [SPATIAL_SKIP] > action_pred
        # ------------------------------------------------------------------
        def _hook_action_pre(module, inp):
            if isinstance(inp, tuple) and len(inp) > 0:
                self._caps["pre_action"] = inp[0].detach().cpu()

        def _hook_action_out(module, inp, out):
            self._caps["action_out"] = out.detach().cpu()

        if self._has_spatial_direct_bypass:
            self._hooks.append(policy.action_pred_direct.register_forward_pre_hook(_hook_action_pre))
            self._hooks.append(policy.action_pred_direct.register_forward_hook(_hook_action_out))
        elif self._has_spatial_skip:
            self._hooks.append(policy.action_pred_skip.register_forward_pre_hook(_hook_action_pre))
            self._hooks.append(policy.action_pred_skip.register_forward_hook(_hook_action_out))
        else:
            self._hooks.append(policy.action_pred.register_forward_pre_hook(_hook_action_pre))
            self._hooks.append(policy.action_pred.register_forward_hook(_hook_action_out))

        # ------------------------------------------------------------------
        # 9b. [SPATIAL_DIRECT_BYPASS] spatial_direct_proj — captures raw
        #     LangAttnPool output (input) and projected spatial feature (output)
        # ------------------------------------------------------------------
        if self._has_spatial_direct_bypass:
            def _hook_spatial_direct_proj_pre(module, inp):
                if isinstance(inp, tuple) and len(inp) > 0:
                    self._caps["spatial_direct_feat"] = inp[0].detach().cpu()

            def _hook_spatial_direct_proj_out(module, inp, out):
                self._caps["spatial_direct_proj_out"] = out.detach().cpu()

            self._hooks.append(
                policy.spatial_direct_proj.register_forward_pre_hook(_hook_spatial_direct_proj_pre)
            )
            self._hooks.append(
                policy.spatial_direct_proj.register_forward_hook(_hook_spatial_direct_proj_out)
            )

        # ------------------------------------------------------------------
        # 9d. [SPATIAL_PERSTEP_COND] spatial_perstep_proj — captures projected
        #     spatial feature that is *additively* injected into decoded_actions
        #     at every denoising step. Input is the same _spatial_direct_feat
        #     already captured above; only its projected output is recorded here.
        # ------------------------------------------------------------------
        if self._has_spatial_perstep_cond:
            def _hook_spatial_perstep_out(module, inp, out):
                self._caps["spatial_perstep_out"] = out.detach().cpu()

            self._hooks.append(
                policy.spatial_perstep_proj.register_forward_hook(_hook_spatial_perstep_out)
            )

        # ------------------------------------------------------------------
        # 9c. [DIRECT_REGRESSION] direct_regression_head — captures pre_action_feat (input)
        #     and direct action prediction (output).  Replaces action head hooks when active.
        # ------------------------------------------------------------------
        if self._has_direct_regression:
            def _hook_direct_regr_pre(module, inp):
                if isinstance(inp, tuple) and len(inp) > 0:
                    self._caps["direct_regr_pre"] = inp[0].detach().cpu()

            def _hook_direct_regr_out(module, inp, out):
                self._caps["direct_regr_out"] = out.detach().cpu()

            self._hooks.append(
                policy.direct_regression_head.register_forward_pre_hook(_hook_direct_regr_pre)
            )
            self._hooks.append(
                policy.direct_regression_head.register_forward_hook(_hook_direct_regr_out)
            )

        # ------------------------------------------------------------------
        # 10. spatial_output_film: before/after FiLM + spatial_cond + gamma/beta
        #     Only registered when use_spatial_film=True and the module exists.
        # ------------------------------------------------------------------
        if self._has_spatial_film and hasattr(policy, 'spatial_output_film'):
            # Pre-hook: inp[0] = decoded_actions (before FiLM), inp[1] = spatial_cond_emb
            def _hook_spatial_output_film_pre(module, inp):
                if not isinstance(inp, tuple):
                    return
                if len(inp) > 0:
                    self._caps["before_spatial_output_film"] = inp[0].detach().cpu()
                if len(inp) > 1:
                    # spatial_cond_emb is (B, 1, spatial_film_dim); squeeze to (B, dim)
                    self._caps["spatial_cond"] = inp[1].squeeze(1).detach().cpu()

            def _hook_spatial_output_film_post(module, inp, out):
                self._caps["after_spatial_output_film"] = out.detach().cpu()

            self._hooks.append(
                policy.spatial_output_film.register_forward_pre_hook(_hook_spatial_output_film_pre)
            )
            self._hooks.append(
                policy.spatial_output_film.register_forward_hook(_hook_spatial_output_film_post)
            )

            # FiLM gamma (scale linear) and beta (shift linear) outputs
            def _hook_film_gamma(module, inp, out):
                self._caps["film_gamma"] = out.detach().cpu()   # (B, embed_dim)

            def _hook_film_beta(module, inp, out):
                self._caps["film_beta"] = out.detach().cpu()    # (B, embed_dim)

            self._hooks.append(
                policy.spatial_output_film.scale.register_forward_hook(_hook_film_gamma)
            )
            self._hooks.append(
                policy.spatial_output_film.shift.register_forward_hook(_hook_film_beta)
            )

    def _remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _reset_caps(self):
        """Initialize captures dict. Per-camera hooks use lists; others use None."""
        self._caps = {
            "dino_raw":                    [],
            "global_proj":                 [],
            "spatial_pool":                [],
            "spatial_proj":                [],
            "multi_cam_global":            None,
            "multi_cam_spatial":           None,
            "tok_emb":                     None,
            "mamba_input":                 None,
            "mamba_output":                None,
            # ── Post-Mamba detail ──────────────────────────────────────────
            "spatial_cond":                None,   # (B, spatial_film_dim) FiLM conditioning
            "before_spatial_output_film":  None,   # (B, action_seq_len, embed_dim) pre-FiLM
            "after_spatial_output_film":   None,   # (B, action_seq_len, embed_dim) post-FiLM
            "film_gamma":                  None,   # (B, embed_dim) FiLM scale output
            "film_beta":                   None,   # (B, embed_dim) FiLM shift output
            # ──────────────────────────────────────────────────────────────
            "pre_action":                  None,
            "action_out":                  None,
            # ── [SPATIAL_DIRECT_BYPASS] ────────────────────────────────────
            "spatial_direct_feat":         None,   # (B, latent_dim) raw LangAttnPool mean
            "spatial_direct_proj_out":     None,   # (B, embed_dim) after projection
            # ── [SPATIAL_PERSTEP_COND] ─────────────────────────────────────
            "spatial_perstep_out":         None,   # (B, embed_dim) additive injection into decoded_actions
            # ── [DIRECT_REGRESSION] ───────────────────────────────────────
            "direct_regr_pre":             None,   # (B, action_seq_len, pre_action_dim) input to regression head
            "direct_regr_out":             None,   # (B, action_seq_len, action_dim) direct action prediction
        }
        for li in self._mamba_layer_indices:
            self._caps[f"mamba_layer{li + 1}"] = None

    # ── Aggregation helpers ───────────────────────────────────────────────────

    @staticmethod
    def _avg_cam_list(lst):
        """Stack per-camera tensors and average across cameras → single tensor."""
        if not lst:
            return None
        return torch.stack(lst, dim=0).mean(dim=0)   # (n_cam, B, ...) → (B, ...)

    # ── Forward pass ──────────────────────────────────────────────────────────

    @torch.no_grad()
    def _run_one_condition(self, obs_dict, lang_emb):
        """
        Single forward pass under torch.no_grad().
        Returns (final_actions, caps_snapshot).
        """
        self._reset_caps()

        obs_copy = {k: v.clone() for k, v in obs_dict.items()}
        obs_copy["lang_emb"] = lang_emb.clone()

        # Vision encoder pass — triggers hooks 1–5
        full_obs_embed, lang_embed = self.model._input_embeddings(obs_copy)

        # Flow-matching denoising — triggers hooks 6–9 each step
        set_seed(42)
        noise = torch.randn(1, self.action_seq_len, self.action_dim, device=self.device)
        final_actions = self.model.model.generate_actions(
            noise, full_obs_embed, lang_embed,
            sample_steps=self.sampling_steps,
        )

        # Snapshot: copy mutable lists so they're not cleared on next reset
        snap = {}
        for k, v in self._caps.items():
            snap[k] = list(v) if isinstance(v, list) else v
        return final_actions.detach().cpu(), snap

    # ── Main diagnostic ───────────────────────────────────────────────────────

    def diagnose(
        self,
        base_obs_dict,
        swap_obs_dict,
        lang_emb,
        task_text="",
        episode_idx=0,
        step_idx=0,
        save_dir="./diagnostics",
    ):
        os.makedirs(save_dir, exist_ok=True)

        self._register_hooks()
        try:
            print("  Running base condition...")
            actions_base, caps_base = self._run_one_condition(base_obs_dict, lang_emb)
            print("  Running swap condition...")
            actions_swap, caps_swap = self._run_one_condition(swap_obs_dict, lang_emb)
        finally:
            self._remove_hooks()

        # ── Compute cosine similarities ────────────────────────────────────

        results = []   # list of (label, cosine_sim)

        def add(label, base_t, swap_t):
            if base_t is not None and swap_t is not None:
                results.append((label, cosine_sim(base_t, swap_t)))

        # DINOv2 raw
        raw_base = self._avg_cam_list(caps_base["dino_raw"])
        raw_swap = self._avg_cam_list(caps_swap["dino_raw"])
        if raw_base is not None:
            add("DINOv2 CLS token (avg cam)",
                raw_base[:, 0:1, :], raw_swap[:, 0:1, :])
            add("DINOv2 patch tokens (avg cam)",
                raw_base[:, 1:, :],  raw_swap[:, 1:, :])

        # Global path
        gp_base = self._avg_cam_list(caps_base["global_proj"])
        gp_swap = self._avg_cam_list(caps_swap["global_proj"])
        add("Global proj  CLS→256 (avg cam)", gp_base, gp_swap)

        # Spatial path — label differs depending on architecture
        sp_pool_base = self._avg_cam_list(caps_base["spatial_pool"])
        sp_pool_swap = self._avg_cam_list(caps_swap["spatial_pool"])
        if self._has_lang_attn_pool:
            add("LangAttnPool cross-attn raw (avg cam)", sp_pool_base, sp_pool_swap)
        else:
            add("Spatial pool patches→4×4 (avg cam)", sp_pool_base, sp_pool_swap)

        sp_proj_base = self._avg_cam_list(caps_base["spatial_proj"])
        sp_proj_swap = self._avg_cam_list(caps_swap["spatial_proj"])
        if self._has_lang_attn_pool:
            add("LangAttnPool out_proj patches→256 (avg cam)", sp_proj_base, sp_proj_swap)
        else:
            add("Spatial proj patches→256 (avg cam)", sp_proj_base, sp_proj_swap)

        # Multi-camera assembled
        add("Multi-cam global tokens  (B,2,256)",
            caps_base["multi_cam_global"],  caps_swap["multi_cam_global"])
        add("Multi-cam spatial tokens (B,2,256)",
            caps_base["multi_cam_spatial"], caps_swap["multi_cam_spatial"])

        # Vision token embedding (input to Mamba)
        add("Vision tok_emb (state→Mamba input)",
            caps_base["tok_emb"], caps_swap["tok_emb"])

        # Mamba intermediate layers
        for li in self._mamba_layer_indices:
            key = f"mamba_layer{li + 1}"
            add(f"Mamba layer {li + 1} output (full seq)",
                caps_base.get(key), caps_swap.get(key))

        # Mamba full output
        mo_base = caps_base["mamba_output"]
        mo_swap = caps_swap["mamba_output"]
        if mo_base is not None:
            add("Mamba output (full sequence)", mo_base, mo_swap)
            # Action token slice from Mamba output
            add("Mamba output (action slice)",
                mo_base[:, -self.action_seq_len:, :],
                mo_swap[:, -self.action_seq_len:, :])

        # ── Post-Mamba detail (spatial_output_film breakdown) ─────────────
        if caps_base.get("spatial_cond") is not None:
            add("  spatial_cond (FiLM cond signal, B×dim)",
                caps_base["spatial_cond"], caps_swap["spatial_cond"])
        if caps_base.get("before_spatial_output_film") is not None:
            add("  Before spatial_output_film (Mamba→FiLM in)",
                caps_base["before_spatial_output_film"],
                caps_swap["before_spatial_output_film"])
        if caps_base.get("after_spatial_output_film") is not None:
            add("  After  spatial_output_film (decoded acts)",
                caps_base["after_spatial_output_film"],
                caps_swap["after_spatial_output_film"])
        if caps_base.get("film_gamma") is not None:
            add("  FiLM gamma (spatial_output_film.scale)",
                caps_base["film_gamma"], caps_swap["film_gamma"])
        if caps_base.get("film_beta") is not None:
            add("  FiLM beta  (spatial_output_film.shift)",
                caps_base["film_beta"], caps_swap["film_beta"])

        # Pre-action feature (input to action_pred / action_pred_skip / action_pred_direct)
        add("Pre-action feature (→action_pred)",
            caps_base["pre_action"], caps_swap["pre_action"])

        # [SPATIAL_DIRECT_BYPASS] spatial_direct_feat and projected output
        if caps_base.get("spatial_direct_feat") is not None:
            add("  [DirectBypass] spatial_direct_feat (raw LangAttnPool mean, B×dim)",
                caps_base["spatial_direct_feat"], caps_swap["spatial_direct_feat"])
        if caps_base.get("spatial_direct_proj_out") is not None:
            add("  [DirectBypass] spatial_direct_proj_out (after LayerNorm→Linear→GELU)",
                caps_base["spatial_direct_proj_out"], caps_swap["spatial_direct_proj_out"])

        # [SPATIAL_PERSTEP_COND] additive injection that bypasses Mamba dilution
        if caps_base.get("spatial_perstep_out") is not None:
            add("  [PerstepCond] spatial_perstep_out (additive into decoded_actions)",
                caps_base["spatial_perstep_out"], caps_swap["spatial_perstep_out"])

        # [DIRECT_REGRESSION] regression head input and output
        if caps_base.get("direct_regr_pre") is not None:
            add("  [DirectRegr] pre_action_feat (input to regression head)",
                caps_base["direct_regr_pre"], caps_swap["direct_regr_pre"])
        if caps_base.get("direct_regr_out") is not None:
            add("Direct regression output (→action, no denoising)",
                caps_base["direct_regr_out"], caps_swap["direct_regr_out"])

        # Final velocity prediction (last denoising step)
        add("Velocity pred (last denoise step)",
            caps_base["action_out"], caps_swap["action_out"])

        # Final denoised action
        sim_final = cosine_sim(actions_base, actions_swap)

        # ── Print table ───────────────────────────────────────────────────

        self._print_table(
            results, sim_final, task_text, episode_idx, step_idx,
            actions_base, actions_swap,
            caps_base=caps_base, caps_swap=caps_swap,
        )

        # ── Save figure ───────────────────────────────────────────────────
        fig_path = self._save_bar_chart(
            results, sim_final, task_text, episode_idx, step_idx, save_dir
        )
        print(f"\n  Figure → {fig_path}")

        # Save JSON
        result_dict = {r[0]: r[1] for r in results}
        result_dict["Final denoised action"] = sim_final
        safe = task_text[:30].replace(" ", "_").replace("/", "_")
        json_path = os.path.join(
            save_dir, f"bottleneck_{safe}_{episode_idx}_{step_idx}.json"
        )
        with open(json_path, "w") as jf:
            json.dump(result_dict, jf, indent=2)
        print(f"  JSON  → {json_path}")

        return results, sim_final, actions_base, actions_swap

    # ── Pretty printing ───────────────────────────────────────────────────────

    @staticmethod
    def _interp(sim):
        if sim > 0.999:
            return "⚠ IDENTICAL"
        elif sim > THRESHOLD:
            return "⚠ Nearly identical"
        elif sim > 0.80:
            return "✓ Some difference"
        else:
            return "✓✓ Clear difference"

    def _print_table(self, results, sim_final, task_text, episode_idx, step_idx,
                     actions_base, actions_swap, caps_base=None, caps_swap=None):
        W = 80
        print("\n" + "=" * W)
        print("  Bottleneck Diagnosis")
        print(f"  Task:    {task_text}")
        print(f"  Episode: {episode_idx}   Step: {step_idx}")
        print("=" * W)
        print(f"  {'Stage':<50} {'CosSim':>8}  Interpretation")
        print("  " + "-" * (W - 2))
        for label, sim in results:
            # Section headers (indented labels that start with spaces)
            if label.startswith("  "):
                print(f"  {label:<50} {sim:>8.4f}  {self._interp(sim)}")
            else:
                print(f"  {label:<50} {sim:>8.4f}  {self._interp(sim)}")
        print("  " + "-" * (W - 2))
        print(f"  {'Denoised action (final)':<50} {sim_final:>8.4f}  "
              f"{'⚠ ACTION SAME' if sim_final > THRESHOLD else '✓ ACTION DIFFERS'}")

        # spatial_scale current value
        policy = self.model.model.model
        if self._has_spatial_scale and hasattr(policy, 'spatial_scale'):
            scale_val = policy.spatial_scale.item()
            print(f"\n  spatial_scale value: {scale_val:.4f}  (init: 2.0, "
                  f"clamp: [0.5, 5.0], {'↑上昇' if scale_val > 2.0 else '↓하강' if scale_val < 2.0 else '=유지'})")

        # Diagnosis summary
        results_dict = {r[0]: r[1] for r in results}
        print("\n  ── Diagnosis ──")
        patch_sim      = results_dict.get("DINOv2 patch tokens (avg cam)", 0.0)
        gp_sim         = results_dict.get("Global proj  CLS→256 (avg cam)", 0.0)
        # Spatial proj key differs by architecture
        sp_sim         = results_dict.get(
            "LangAttnPool out_proj patches→256 (avg cam)",
            results_dict.get("Spatial proj patches→256 (avg cam)", 0.0)
        )
        mamba_sim      = results_dict.get("Mamba output (full sequence)", 0.0)
        mamba_act_sim  = results_dict.get("Mamba output (action slice)", mamba_sim)
        spatial_cond_sim = results_dict.get("  spatial_cond (FiLM cond signal, B×dim)", None)
        after_film_sim = results_dict.get("  After  spatial_output_film (decoded acts)", None)
        film_gamma_sim = results_dict.get("  FiLM gamma (spatial_output_film.scale)", None)
        preact_sim     = results_dict.get("Pre-action feature (→action_pred)", 0.0)
        # [SPATIAL_DIRECT_BYPASS / PERSTEP_COND] shortcut signal sims
        direct_feat_sim    = results_dict.get(
            "  [DirectBypass] spatial_direct_feat (raw LangAttnPool mean, B×dim)", None
        )
        direct_proj_sim    = results_dict.get(
            "  [DirectBypass] spatial_direct_proj_out (after LayerNorm→Linear→GELU)", None
        )
        perstep_sim        = results_dict.get(
            "  [PerstepCond] spatial_perstep_out (additive into decoded_actions)", None
        )

        if patch_sim > THRESHOLD:
            print("  [인지 실패] DINOv2 patch tokens already similar at raw level")
            print("             → DINOv2가 위치 변화를 감지하지 못함 (이상함, 가능성 낮음)")
        elif gp_sim > THRESHOLD or sp_sim > THRESHOLD:
            print("  [인지 문제] DINOv2 raw는 다르지만 projection 후 수렴")
            print("             → Pooling/projection에서 spatial 정보 소실")
            if gp_sim > THRESHOLD:
                print("             → Global (CLS) path에서 소실")
            if sp_sim > THRESHOLD:
                print("             → Spatial (patch) path에서 소실 — AdaptivePool 문제 가능")
        elif mamba_sim > THRESHOLD:
            print("  [처리 문제] Vision token은 다른데 Mamba output에서 수렴")
            print("             → Mamba SSM이 vision 차이를 무시함")
        elif after_film_sim is not None and after_film_sim > THRESHOLD and mamba_act_sim <= THRESHOLD:
            print("  [FiLM 병목] Mamba action slice는 다른데 spatial_output_film 후 수렴")
            if spatial_cond_sim is not None and spatial_cond_sim > THRESHOLD:
                print("             → spatial_cond 자체가 두 조건에서 거의 동일")
                print("               (FiLM conditioning signal이 차이를 못 담음)")
            elif film_gamma_sim is not None and film_gamma_sim > THRESHOLD:
                print("             → spatial_cond는 다르지만 FiLM gamma가 거의 동일")
                print("               (spatial_proj or scale Linear이 차이를 뭉갬)")
            else:
                print("             → FiLM 자체가 output에 미치는 영향이 너무 작음")
                print("               (spatial_scale 값 확인; init=2.0에서 감소했을 수 있음)")
        elif preact_sim > THRESHOLD:
            print("  [행동생성 문제] Mamba output 다른데 pre-action feature가 수렴")
            print("                 → SpatialFiLM conditioning 또는 skip concat 문제")
            if spatial_cond_sim is not None:
                print(f"                   spatial_cond sim={spatial_cond_sim:.4f}", end="")
                if spatial_cond_sim > THRESHOLD:
                    print("  ← spatial_cond 자체가 이미 수렴 (skip이 도움 안 됨)")
                else:
                    print("  ← spatial_cond는 다름 → skip concat 단계에서 희석")
        elif sim_final > THRESHOLD:
            print("  [행동생성 문제] Pre-action feature도 다른데 최종 action이 동일")
            print("                 → action_pred head가 차이를 반영 못함")
        else:
            print("  [정상 전파] 차이가 전 구간을 통해 전파됨.")
            print("             다른 원인(training data, reward) 가능성 확인 필요")

        # ── Shortcut(DirectBypass / PerstepCond) 단계 별도 진단 ─────────────
        # 이 모델은 LangAttnPool → spatial_direct_proj / spatial_perstep_proj 두
        # shortcut 경로로 spatial 신호를 action head에 직접 주입한다. 두 경로의
        # 신호가 base/swap에서 비슷하다면 swap 인식이 action에 도달하지 못한다.
        if direct_feat_sim is not None or perstep_sim is not None:
            print("\n  ── Shortcut path diagnosis ──")
            if direct_feat_sim is not None:
                tag = "✓✓ 차이" if direct_feat_sim <= 0.80 else (
                      "✓ 약한 차이" if direct_feat_sim <= THRESHOLD else "⚠ 거의 동일")
                print(f"  spatial_direct_feat (LangAttnPool raw)   sim={direct_feat_sim:.4f}  {tag}")
            if direct_proj_sim is not None:
                tag = "✓✓ 차이" if direct_proj_sim <= 0.80 else (
                      "✓ 약한 차이" if direct_proj_sim <= THRESHOLD else "⚠ 거의 동일 — proj가 차이를 뭉갬")
                print(f"  spatial_direct_proj_out (→action_pred)   sim={direct_proj_sim:.4f}  {tag}")
            if perstep_sim is not None:
                tag = "✓✓ 차이" if perstep_sim <= 0.80 else (
                      "✓ 약한 차이" if perstep_sim <= THRESHOLD else "⚠ 거의 동일 — perstep이 차이를 뭉갬")
                print(f"  spatial_perstep_out (→decoded_actions)   sim={perstep_sim:.4f}  {tag}")

            # 최종 단계 판정: shortcut 신호는 다른데 final action이 같으면
            # action head 가중치 자체가 shortcut을 무시한다는 뜻.
            if (
                sim_final > THRESHOLD
                and ((direct_proj_sim is not None and direct_proj_sim <= THRESHOLD)
                     or (perstep_sim is not None and perstep_sim <= THRESHOLD))
            ):
                print("  ⚠ Shortcut 경로는 차이를 보존하지만 final action이 거의 동일")
                print("    → action_pred_direct 가중치가 shortcut 차원을 거의 사용하지 않음")
                print("    → equiv loss/perstep init 검토 또는 head re-init 필요 가능성")

        # FiLM gamma / beta statistics (base vs swap)
        if caps_base is not None and caps_base.get("film_gamma") is not None:
            print("\n  ── FiLM gamma/beta analysis (spatial_output_film) ──")
            for tag, key_b, key_s in [
                ("gamma (scale)", "film_gamma", "film_gamma"),
                ("beta  (shift)", "film_beta",  "film_beta"),
            ]:
                gb = caps_base.get(key_b)
                gs = caps_swap.get(key_s)
                if gb is None or gs is None:
                    continue
                sim_val = cosine_sim(gb, gs)
                # Per-element mean of the gamma/beta for base and swap
                mean_b = gb.float().mean().item()
                mean_s = gs.float().mean().item()
                std_b  = gb.float().std().item()
                std_s  = gs.float().std().item()
                print(f"  {tag}  sim={sim_val:.4f}  "
                      f"base μ={mean_b:+.4f} σ={std_b:.4f}  "
                      f"swap μ={mean_s:+.4f} σ={std_s:.4f}")
                if sim_val > THRESHOLD:
                    print(f"         ⚠ FiLM {tag} is nearly identical → "
                          f"spatial_cond차이가 {tag}에 반영 안됨")

        # Per-joint action comparison
        print("\n  ── Action values (denoised, step 0) ──")
        a_b = actions_base[0, 0].numpy()
        a_s = actions_swap[0, 0].numpy()
        diff = np.abs(a_b - a_s)
        jnames = [f"joint{i+1}" for i in range(self.action_dim - 1)] + ["gripper"]
        print(f"  {'Joint':<10} {'Base':>9} {'Swap':>9} {'|Diff|':>9}")
        print("  " + "-" * 42)
        for jn, b, s, d in zip(jnames, a_b, a_s, diff):
            flag = " ←SAME" if d < 0.005 else ""
            print(f"  {jn:<10} {b:>9.4f} {s:>9.4f} {d:>9.4f}{flag}")
        print()

    # ── Figures ───────────────────────────────────────────────────────────────

    def _save_bar_chart(self, results, sim_final, task_text, episode_idx, step_idx, save_dir):
        all_results = results + [("Final denoised action", sim_final)]
        names = [r[0] for r in all_results]
        sims  = [r[1] for r in all_results]

        short_names = [n[:55] + "…" if len(n) > 56 else n for n in names]

        fig, ax = plt.subplots(figsize=(16, max(5, len(sims) * 0.5 + 1)))
        colors = ["tomato" if s > THRESHOLD else "steelblue" for s in sims]
        ax.barh(range(len(sims)), sims, color=colors, alpha=0.75, edgecolor="black", height=0.6)
        ax.axvline(x=THRESHOLD, color="red", linestyle="--", linewidth=1.5,
                   label=f"Threshold {THRESHOLD}")
        ax.set_xlim(0, 1.08)
        ax.set_yticks(range(len(short_names)))
        ax.set_yticklabels(short_names, fontsize=8)
        ax.set_xlabel("Cosine Similarity  (base vs. swap condition)", fontsize=10)
        ax.set_title(
            f"Bottleneck Diagnosis — Episode {episode_idx}  Step {step_idx}\n"
            f"Task: {task_text[:70]}",
            fontsize=9,
        )
        ax.legend(loc="lower right", fontsize=9)
        ax.invert_yaxis()
        for i, sim in enumerate(sims):
            ax.text(sim + 0.005, i, f"{sim:.4f}", va="center", fontsize=7)

        plt.tight_layout()
        safe = task_text[:30].replace(" ", "_").replace("/", "_")
        path = os.path.join(save_dir, f"bottleneck_{safe}_{episode_idx}_{step_idx}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        return path

    # ── Multi-step analysis ───────────────────────────────────────────────────

    def diagnose_multi_step(
        self,
        base_hdf5_path,
        swap_hdf5_path,
        lang_emb,
        task_text,
        episode_idx,
        steps,
        save_dir,
        swap_episode=None,
    ):
        swap_ep = swap_episode if swap_episode is not None else episode_idx
        all_step_results = {}

        for step_idx in steps:
            print(f"\n{'─' * 60}")
            print(f"  Step {step_idx}")
            base_obs = load_obs_from_hdf5(base_hdf5_path, episode_idx, step_idx, self.device)
            swap_obs = load_obs_from_hdf5(swap_hdf5_path, swap_ep,     step_idx, self.device)

            results, sim_final, _, _ = self.diagnose(
                base_obs, swap_obs, lang_emb, task_text, episode_idx, step_idx, save_dir
            )
            d = {r[0]: r[1] for r in results}
            d["Final denoised action"] = sim_final
            all_step_results[step_idx] = d

        if len(steps) > 1:
            self._save_line_chart(all_step_results, steps, task_text, episode_idx, save_dir)

    def _save_line_chart(self, step_results, steps, task_text, episode_idx, save_dir):
        KEY_METRICS = [
            "DINOv2 patch tokens (avg cam)",
            "Global proj  CLS→256 (avg cam)",
            "LangAttnPool out_proj patches→256 (avg cam)",
            "Spatial proj patches→256 (avg cam)",
            "Multi-cam global tokens  (B,2,256)",
            "Mamba output (full sequence)",
            "Mamba output (action slice)",
            "  [DirectBypass] spatial_direct_proj_out (after LayerNorm→Linear→GELU)",
            "  [PerstepCond] spatial_perstep_out (additive into decoded_actions)",
            "Pre-action feature (→action_pred)",
            "Final denoised action",
        ]
        first = step_results[steps[0]]
        key_metrics = [m for m in KEY_METRICS if m in first]

        fig, ax = plt.subplots(figsize=(12, 5))
        for metric in key_metrics:
            sims = [step_results[s].get(metric, float("nan")) for s in steps]
            ax.plot(steps, sims, marker="o", linewidth=1.8, label=metric[:42])

        ax.axhline(y=THRESHOLD, color="red", linestyle="--", linewidth=1.2,
                   label=f"Threshold {THRESHOLD}")
        ax.set_xlabel("Timestep", fontsize=10)
        ax.set_ylabel("Cosine Similarity (base vs. swap)", fontsize=10)
        ax.set_title(
            f"Multi-step Bottleneck Diagnosis — Episode {episode_idx}\n"
            f"Task: {task_text[:70]}",
            fontsize=9,
        )
        ax.legend(fontsize=7, loc="lower right")
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        safe = task_text[:30].replace(" ", "_").replace("/", "_")
        path = os.path.join(save_dir, f"multistep_{safe}_{episode_idx}.png")
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        print(f"  Multi-step figure → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
# Model factory
# ═══════════════════════════════════════════════════════════════════════════════

def build_model(args, cfg, device):
    """Build and load model from checkpoint.

    [LANG_ATTN_POOL / SPATIAL_SKIP / SPATIAL_SCALE] flags must be applied to cfg
    *before* calling the model factory so the architecture matches the checkpoint.
    """
    # Apply new improvement flags to config so the model arch matches the checkpoint
    if getattr(args, 'use_lang_attn_pool', False):
        _enable_lang_attn_pool(cfg)
    if getattr(args, 'use_spatial_skip', False):
        _enable_spatial_skip(cfg)
    if getattr(args, 'use_spatial_scale', False):
        _enable_spatial_scale(cfg)
    if getattr(args, 'use_enhanced_spatial_proj', False):
        _enable_enhanced_spatial_proj(cfg)
    if getattr(args, 'use_spatial_direct_bypass', False):
        _enable_spatial_direct_bypass(cfg)
    if getattr(args, 'use_spatial_perstep_cond', False):
        _enable_spatial_perstep_cond(cfg)
    if getattr(args, 'use_direct_regression', False):
        _enable_direct_regression(cfg)
    if getattr(args, 'use_deep_action_head', False):
        _enable_deep_action_head(cfg)

    if args.use_spatial_bypass and args.use_dinov2:
        model = create_spatial_bypass_dinov2_model(cfg)
    elif args.use_spatial_bypass:
        model = create_spatial_bypass_model(cfg)
    else:
        model = create_model(cfg)

    if args.checkpoint:
        print(f"Loading checkpoint: {args.checkpoint}")
        ckpt_path = args.checkpoint
        if os.path.isdir(ckpt_path):
            for cand in ["final_model.pth", "model_state_dict.pth"]:
                cand_path = os.path.join(ckpt_path, cand)
                if os.path.isfile(cand_path):
                    ckpt_path = cand_path
                    break
        sd = torch.load(ckpt_path, map_location=device, weights_only=True)
        # strict=False: 새 파라미터가 있는 checkpoint / 구형 checkpoint 모두 안전하게 로드
        missing, unexpected = model.load_state_dict(sd, strict=False)
        if missing:
            print(f"  [ckpt] missing keys  ({len(missing)}): {missing[:5]}{'…' if len(missing)>5 else ''}")
        if unexpected:
            print(f"  [ckpt] unexpected keys ({len(unexpected)}): {unexpected[:5]}{'…' if len(unexpected)>5 else ''}")
        print("  Checkpoint loaded (strict=False).")
    else:
        print("  [warn] No checkpoint provided — using random weights.")

    model.eval()
    model.to(device)
    return model


# ═══════════════════════════════════════════════════════════════════════════════
# Main
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Diagnose perception vs. action bottleneck in MambaVLA (DINOv2 variant)"
    )

    # ── Data / task ─────────────────────────────────────────────────────────
    parser.add_argument(
        "--data_dir",
        default="/home/HDD/LIBERO/libero/datasets/libero_object",
        help="Directory containing LIBERO HDF5 files (base and swap tasks both from here)",
    )
    # Legacy / advanced: separate swap dir (only needed if swap HDF5 files exist on disk)
    parser.add_argument(
        "--swap_data_dir",
        default=None,
        help="(Optional) Separate directory for swap HDF5 files. "
             "If omitted, uses --data_dir with --swap_task_idx.",
    )
    # base_data_dir alias for backward compat
    parser.add_argument("--base_data_dir", default=None,
                        help="Alias for --data_dir")

    parser.add_argument("--task_idx",      type=int, default=0,
                        help="Base task HDF5 index (sorted alphabetically in data_dir)")
    parser.add_argument("--swap_task_idx", type=int, default=None,
                        help="Swap task HDF5 index. If omitted, uses task_idx+1 "
                             "(= different object/scene from same libero_object dir). "
                             "This is the main comparison mode when swap HDF5s don't exist.")
    parser.add_argument("--episode",       type=int, default=0,
                        help="Episode index within the HDF5 file")
    parser.add_argument("--swap_episode",  type=int, default=None,
                        help="Episode index for swap condition (default: same as --episode)")
    parser.add_argument("--step",          type=str, default="0",
                        help="Timestep(s) to analyse, comma-separated: '0,10,20'")
    parser.add_argument("--benchmark",     default="libero_object",
                        choices=["libero_object", "libero_spatial", "libero_goal",
                                 "libero_10", "libero_90"],
                        help="Base benchmark type (used for task-embedding pkl lookup)")

    # ── Model ────────────────────────────────────────────────────────────────
    parser.add_argument("--checkpoint",     default=None,
                        help="Path to .pth checkpoint file or directory")
    parser.add_argument("--use_dinov2",     action="store_true", default=True,
                        help="Use DINOv2SpatialBypassEncoder (default True)")
    parser.add_argument("--use_spatial_bypass", action="store_true", default=True,
                        help="Use SpatialBypass architecture (default True)")
    parser.add_argument("--use_spatial_film",   action="store_true",
                        help="Enable SpatialFiLM conditioning in the policy")
    parser.add_argument("--no_dinov2",      dest="use_dinov2",    action="store_false")
    parser.add_argument("--no_bypass",      dest="use_spatial_bypass", action="store_false")
    parser.add_argument("--no_spatial_film", action="store_true",
                        help="[BASELINE] Force a clean ResNet18+GAP baseline (C0): "
                             "disable SpatialFiLM. Use with --no_dinov2 --no_bypass.")
    # [LANG_ATTN_POOL / SPATIAL_SKIP / SPATIAL_SCALE] — must match how the checkpoint was trained
    parser.add_argument("--use_lang_attn_pool", action="store_true", default=False,
                        help="[LANG_ATTN_POOL] Enable Language-Guided Attention Pooling "
                             "(must match checkpoint architecture)")
    parser.add_argument("--use_spatial_skip",   action="store_true", default=False,
                        help="[SPATIAL_SKIP] Enable Spatial→Action Skip Connection "
                             "(must match checkpoint architecture)")
    parser.add_argument("--use_spatial_scale",  action="store_true", default=False,
                        help="[SPATIAL_SCALE] Enable learnable spatial scale factor "
                             "(must match checkpoint architecture)")
    parser.add_argument("--use_enhanced_spatial_proj", action="store_true", default=False,
                        help="[ENHANCED_SPATIAL_PROJ] Enable LanguageGuidedSpatialProj "
                             "(must match checkpoint architecture)")
    parser.add_argument("--use_spatial_direct_bypass", action="store_true", default=False,
                        help="[SPATIAL_DIRECT_BYPASS] Enable direct LangAttnPool→action bypass "
                             "(must match checkpoint architecture). "
                             "Adds probes: spatial_direct_feat and spatial_direct_proj_out.")
    parser.add_argument("--use_spatial_perstep_cond", action="store_true", default=False,
                        help="[SPATIAL_PERSTEP_COND] Enable per-step spatial re-injection into decoded_actions "
                             "(must match checkpoint architecture).")
    parser.add_argument("--use_direct_regression", action="store_true", default=False,
                        help="[DIRECT_REGRESSION] Enable direct regression head (bypasses flow matching denoising). "
                             "Must match checkpoint architecture. "
                             "Adds probes: direct_regr_pre and direct_regr_out.")
    parser.add_argument("--use_deep_action_head", action="store_true", default=False,
                        help="[DEEP_ACTION_HEAD] Replace action_pred_direct Linear(512,7) → MLP(512,256,7). "
                             "Must match checkpoint architecture.")

    # ── Simulator mode (권장: libero_object vs libero_object_swap 직접 비교) ──
    parser.add_argument("--sim_mode",  action="store_true",
                        help="시뮬레이터에서 직접 관찰을 렌더링 (HDF5 파일 불필요). "
                             "libero_object vs libero_object_swap 비교에 사용.")
    parser.add_argument("--base_benchmark", default="libero_object",
                        help="[sim_mode] 베이스 benchmark 이름 (e.g. libero_object)")
    parser.add_argument("--swap_benchmark", default="libero_object_swap",
                        help="[sim_mode] Swap benchmark 이름 (e.g. libero_object_swap)")
    parser.add_argument("--sim_step",  type=int, default=0,
                        help="[sim_mode] warmup 후 몇 step 더 실행한 뒤 관찰 캡처 (0=초기)")
    parser.add_argument("--all_tasks", action="store_true", default=False,
                        help="[sim_mode] task_idx 0~9 전체를 순서대로 진단 (모델 1회 로드)")

    # ── Runtime ──────────────────────────────────────────────────────────────
    parser.add_argument("--device",         default="cuda")
    parser.add_argument("--sampling_steps", type=int, default=10,
                        help="Flow Matching denoising steps (fewer = faster diagnostics)")
    parser.add_argument("--save_dir",       default="./diagnostics")
    parser.add_argument("--seed",           type=int, default=42)

    args = parser.parse_args()

    device = args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu"
    set_seed(args.seed)

    steps = [int(s.strip()) for s in args.step.split(",")]

    # ── Config ───────────────────────────────────────────────────────────────
    cfg_factory = {
        "libero_object":  create_libero_object_config,
        "libero_spatial": create_libero_spatial_config,
        "libero_goal":    create_libero_goal_config,
    }
    cfg = cfg_factory.get(args.benchmark, create_libero_object_config)()

    if args.no_spatial_film:
        _disable_spatial_film(cfg)
    elif args.use_spatial_film:
        _enable_spatial_film(cfg)

    cfg.device = device
    cfg.model_cfg.model.device = device
    cfg.model_cfg.model.backbones.device = device

    if args.use_spatial_bypass:
        cfg = apply_spatial_bypass_config(cfg)

    # ── Model ────────────────────────────────────────────────────────────────
    print("Building model...")
    model = build_model(args, cfg, device)

    # ── Sim mode: 시뮬레이터에서 직접 렌더링 ────────────────────────────────────
    if args.sim_mode:
        print(f"\nSim mode: {args.base_benchmark} (base) vs {args.swap_benchmark} (swap)")
        episode  = args.episode
        sim_step = args.sim_step

        diag = BottleneckDiagnostic(
            model=model,
            device=device,
            action_seq_len=cfg.action_seq_len,
            action_dim=cfg.action_dim,
            sampling_steps=args.sampling_steps,
        )
        os.makedirs(args.save_dir, exist_ok=True)

        task_indices = list(range(10)) if args.all_tasks else [args.task_idx]

        for task_idx in task_indices:
            print(f"\n{'='*60}")
            print(f"  task_idx={task_idx}  episode={episode}  sim_step={sim_step}  seed={args.seed}")

            print(f"  Rendering base ({args.base_benchmark})...")
            base_obs, base_task_name = load_obs_from_sim(
                args.base_benchmark, task_idx, episode, device, sim_step, args.seed
            )
            print(f"  Rendering swap ({args.swap_benchmark})...")
            swap_obs, swap_task_name = load_obs_from_sim(
                args.swap_benchmark, task_idx, episode, device, sim_step, args.seed
            )

            print(f"  Base task : {base_task_name}")
            print(f"  Swap task : {swap_task_name}")

            task_text, lang_emb = load_task_info_by_name(
                base_task_name, pkl_benchmark=args.benchmark
            )
            lang_emb = lang_emb.to(device)
            print(f"  Lang emb  : {task_text}")

            task_save_dir = os.path.join(args.save_dir, f"task_{task_idx:02d}") if args.all_tasks else args.save_dir
            diag.diagnose(
                base_obs, swap_obs, lang_emb, task_text,
                episode, sim_step, task_save_dir,
            )

        return

    # ── Resolve data directories ──────────────────────────────────────────────
    # Support both old --base_data_dir/--swap_data_dir and new --data_dir style
    base_data_dir = args.base_data_dir or args.data_dir
    swap_data_dir = args.swap_data_dir or base_data_dir  # default: same dir, diff task

    base_files = find_hdf5_files(base_data_dir)
    if not base_files:
        raise FileNotFoundError(f"No .hdf5 files found in: {base_data_dir}")

    # Choose base task file
    task_idx  = min(args.task_idx, len(base_files) - 1)
    base_hdf5 = str(base_files[task_idx])

    # Choose swap task file
    swap_files = find_hdf5_files(swap_data_dir)
    if not swap_files:
        raise FileNotFoundError(f"No .hdf5 files found in: {swap_data_dir}")

    if swap_data_dir != base_data_dir:
        # Separate swap directory: match by filename stem
        base_stem = base_files[task_idx].stem
        swap_hdf5 = None
        for sf in swap_files:
            if sf.stem == base_stem:
                swap_hdf5 = str(sf)
                break
        if swap_hdf5 is None:
            swap_idx  = min(task_idx, len(swap_files) - 1)
            swap_hdf5 = str(swap_files[swap_idx])
            print(f"  [warn] Exact name match not found, using {swap_files[swap_idx].name}")
    else:
        # Same directory: use swap_task_idx (default: task_idx + 1)
        if args.swap_task_idx is not None:
            swap_task_idx = min(args.swap_task_idx, len(swap_files) - 1)
        else:
            # default: next task in alphabetical order (wraps around)
            swap_task_idx = (task_idx + 1) % len(swap_files)
        swap_hdf5 = str(swap_files[swap_task_idx])

    swap_episode = args.swap_episode if args.swap_episode is not None else args.episode

    print(f"Base HDF5 : {Path(base_hdf5).name}  (episode {args.episode})")
    print(f"Swap HDF5 : {Path(swap_hdf5).name}  (episode {swap_episode})")

    # ── Task embedding ────────────────────────────────────────────────────────
    task_text, lang_emb = load_task_info(base_hdf5, pkl_benchmark=args.benchmark)
    lang_emb = lang_emb.to(device)
    print(f"Task (lang): {task_text}")

    # ── Diagnostic ───────────────────────────────────────────────────────────
    diag = BottleneckDiagnostic(
        model=model,
        device=device,
        action_seq_len=cfg.action_seq_len,
        action_dim=cfg.action_dim,
        sampling_steps=args.sampling_steps,
    )

    os.makedirs(args.save_dir, exist_ok=True)

    if len(steps) == 1:
        step_idx = steps[0]
        base_obs = load_obs_from_hdf5(base_hdf5, args.episode,  step_idx, device)
        swap_obs = load_obs_from_hdf5(swap_hdf5, swap_episode,  step_idx, device)
        diag.diagnose(
            base_obs, swap_obs, lang_emb, task_text,
            args.episode, step_idx, args.save_dir,
        )
    else:
        # For multi-step, use helper that loads per-step from both HDF5 paths
        diag.diagnose_multi_step(
            base_hdf5, swap_hdf5, lang_emb, task_text,
            args.episode, steps, args.save_dir,
            swap_episode=swap_episode,
        )


if __name__ == "__main__":
    main()
