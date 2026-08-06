"""
generate_equiv_pairs.py — Pre-generate Spatial Equivariance Observation Pairs

각 libero_object 태스크의 에피소드별로, 섭동 환경(x0.1~x0.5, y0.1~y0.5)의
init_states를 적용해 초기 관찰(이미지)과 delta_object(물체 이동 벡터)를 렌더링/추출하여 HDF5로 저장.

출력 구조:
    {save_dir}/{task_name}.h5
      /{pert_name}/              # e.g. "x0.1"
        agentview_rgb:   (N, 128, 128, 3)  uint8
        eye_in_hand_rgb: (N, 128, 128, 3)  uint8
        delta_object:    (N, 3)            float32  # world coord delta
        robot_states:    (N, 9)            float32  # joint+gripper states

N = demos_per_task (기본 50)
태스크 10개 × 섭동 10개 × 50 에피소드 = 5000 pair

Usage:
    python generate_equiv_pairs.py \
        --benchmark libero_object \
        --perturbations x0.1 x0.2 x0.3 x0.4 x0.5 y0.1 y0.2 y0.3 y0.4 y0.5 \
        --save_dir /home/HDD/LIBERO-PRO/equiv_pairs/ \
        --demos_per_task 50
"""

import os
import sys
import argparse
import logging
import numpy as np
import torch
import h5py
from tqdm import tqdm

# LIBERO imports (mambavla conda env에 설치되어 있음)
from libero.libero import benchmark as libero_benchmark
from libero.libero.envs import OffScreenRenderEnv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

# Perturbed init_states 기본 경로
PERT_INIT_BASE = "/home/HDD/LIBERO-PRO/libero/libero/init_files"

# Perturbation name → directory name 매핑
PERT_DIR_MAP = {
    "x0.1": "libero_object_temp_x0.1",
    "x0.2": "libero_object_temp_x0.2",
    "x0.3": "libero_object_temp_x0.3",
    "x0.4": "libero_object_temp_x0.4",
    "x0.5": "libero_object_temp_x0.5",
    "y0.1": "libero_object_temp_y0.1",
    "y0.2": "libero_object_temp_y0.2",
    "y0.3": "libero_object_temp_y0.3",
    "y0.4": "libero_object_temp_y0.4",
    "y0.5": "libero_object_temp_y0.5",
}


def load_perturbed_init_states(pert_name: str, task_name: str):
    """perturbed init_states 로드 (torch.load)."""
    pert_dir = PERT_DIR_MAP[pert_name]
    init_path = os.path.join(PERT_INIT_BASE, pert_dir, f"{task_name}.pruned_init")
    if not os.path.exists(init_path):
        raise FileNotFoundError(f"Perturbed init file not found: {init_path}")
    states = torch.load(init_path, weights_only=False)
    return states  # list of N np.ndarray (110,)


def make_dummy_action():
    """초기 물리 시뮬레이션용 더미 액션 (gripper open)."""
    dummy = np.zeros(7)
    dummy[-1] = -1.0
    return dummy


def render_initial_obs(env, init_state, n_dummy_steps=5):
    """
    init_state 적용 → dummy step × n → 최종 obs 반환.
    Returns: obs dict (agentview_image, robot0_eye_in_hand_image, ...)
    """
    env.reset()
    obs = env.set_init_state(init_state=init_state)
    dummy = make_dummy_action()
    for _ in range(n_dummy_steps):
        obs, _, _, _ = env.step(dummy)
    return obs


def get_all_body_xpos(env):
    """env.sim에서 모든 body의 world position을 반환. (n_bodies, 3)"""
    return env.sim.data.body_xpos.copy()  # (n_bodies, 3)


def compute_delta_object(env, orig_init_state, pert_init_state, n_dummy_steps=5):
    """
    원본 init → 렌더 → body_xpos 기록
    섭동 init → 렌더 → body_xpos 기록
    가장 많이 이동한 body (target object)의 위치 변화를 반환.

    Returns:
        delta: (3,) float32 — pert_pos - orig_pos (world coordinate)
        obs_orig: dict — 원본 초기 obs (이미지 포함)
        obs_pert: dict — 섭동 초기 obs (이미지 포함)
    """
    # 원본
    obs_orig = render_initial_obs(env, orig_init_state, n_dummy_steps)
    orig_xpos = get_all_body_xpos(env)  # (n_bodies, 3)

    # 섭동
    obs_pert = render_initial_obs(env, pert_init_state, n_dummy_steps)
    pert_xpos = get_all_body_xpos(env)  # (n_bodies, 3)

    # 가장 많이 이동한 body = target object
    diff_norms = np.linalg.norm(pert_xpos - orig_xpos, axis=-1)  # (n_bodies,)
    target_idx = int(diff_norms.argmax())

    # 이동량이 너무 작으면 경고 (섭동이 제대로 적용 안 됐을 가능성)
    max_diff = diff_norms[target_idx]
    if max_diff < 1e-4:
        log.warning("  max body delta very small (%.4f) — perturbation may not be applied", max_diff)

    delta = (pert_xpos[target_idx] - orig_xpos[target_idx]).astype(np.float32)
    return delta, obs_orig, obs_pert


def extract_robot_states(obs):
    """obs에서 robot_states (joint + gripper) 추출. shape: (9,)"""
    joint_states = obs.get("robot0_joint_pos", np.zeros(7))
    gripper_states = obs.get("robot0_gripper_qpos", np.zeros(2))
    return np.concatenate([joint_states, gripper_states], axis=-1).astype(np.float32)


def generate_for_task(
    bm,
    task_idx: int,
    perturbations: list,
    save_dir: str,
    demos_per_task: int,
    n_dummy_steps: int,
    overwrite: bool,
):
    """단일 태스크에 대해 모든 섭동 pair 생성."""
    task = bm.get_task(task_idx)
    task_name = task.name
    bddl_file = bm.get_task_bddl_file_path(task_idx)

    out_path = os.path.join(save_dir, f"{task_name}.h5")
    if os.path.exists(out_path) and not overwrite:
        log.info("  [SKIP] %s already exists. Use --overwrite to regenerate.", out_path)
        return

    log.info("Task %d: %s", task_idx, task_name)

    # 원본 init_states 로드 (libero benchmark API)
    orig_init_states = bm.get_task_init_states(task_idx)  # list[50] of ndarray(110,)
    actual_demos = min(demos_per_task, len(orig_init_states))
    log.info("  demos: %d (available %d)", actual_demos, len(orig_init_states))

    # 환경 생성 (태스크당 1개, 모든 섭동에서 재사용)
    env_args = {
        "bddl_file_name": bddl_file,
        "camera_heights": 128,
        "camera_widths": 128,
    }
    env = OffScreenRenderEnv(**env_args)

    os.makedirs(save_dir, exist_ok=True)
    with h5py.File(out_path, "w") as f:
        for pert_name in tqdm(perturbations, desc=f"  Perturbations [{task_name}]", leave=False):
            # 섭동 init_states 로드
            try:
                pert_init_states = load_perturbed_init_states(pert_name, task_name)
            except FileNotFoundError as e:
                log.warning("  Skipping %s: %s", pert_name, e)
                continue

            actual_pert_demos = min(actual_demos, len(pert_init_states))

            # HDF5 데이터셋 사전 생성 (N × H × W × C)
            grp = f.require_group(pert_name)
            ds_av  = grp.create_dataset("agentview_rgb",   shape=(actual_pert_demos, 128, 128, 3), dtype=np.uint8)
            ds_eih = grp.create_dataset("eye_in_hand_rgb", shape=(actual_pert_demos, 128, 128, 3), dtype=np.uint8)
            ds_d   = grp.create_dataset("delta_object",    shape=(actual_pert_demos, 3),           dtype=np.float32)
            ds_rs  = grp.create_dataset("robot_states",    shape=(actual_pert_demos, 9),            dtype=np.float32)

            for demo_idx in range(actual_pert_demos):
                orig_is = orig_init_states[demo_idx]
                pert_is = pert_init_states[demo_idx]

                delta, obs_orig, obs_pert = compute_delta_object(
                    env, orig_is, pert_is, n_dummy_steps
                )

                # 이미지: env obs는 (H, W, 3) uint8
                av_img  = obs_pert["agentview_image"].astype(np.uint8)         # (128, 128, 3)
                eih_img = obs_pert["robot0_eye_in_hand_image"].astype(np.uint8) # (128, 128, 3)
                rs      = extract_robot_states(obs_pert)                        # (9,)

                ds_av[demo_idx]  = av_img
                ds_eih[demo_idx] = eih_img
                ds_d[demo_idx]   = delta
                ds_rs[demo_idx]  = rs

    env.close()
    log.info("  Saved: %s", out_path)


def main():
    parser = argparse.ArgumentParser(description="Generate equivariance pairs for Spatial Equiv Loss")
    parser.add_argument("--benchmark", type=str, default="libero_object",
                        help="Base benchmark type (libero_object 권장)")
    parser.add_argument("--perturbations", nargs="+",
                        default=["x0.1", "x0.2", "x0.3", "x0.4", "x0.5",
                                 "y0.1", "y0.2", "y0.3", "y0.4", "y0.5"],
                        help="생성할 섭동 목록")
    parser.add_argument("--save_dir", type=str,
                        default="/home/HDD/LIBERO-PRO/equiv_pairs/",
                        help="저장 경로")
    parser.add_argument("--demos_per_task", type=int, default=50,
                        help="태스크당 데모 수 (기본 50)")
    parser.add_argument("--n_dummy_steps", type=int, default=5,
                        help="초기화 후 더미 스텝 수 (eval과 동일하게 5)")
    parser.add_argument("--task_indices", type=int, nargs="+", default=None,
                        help="처리할 태스크 인덱스 (기본: 전체 10개)")
    parser.add_argument("--overwrite", action="store_true",
                        help="기존 HDF5 파일 덮어쓰기")
    args = parser.parse_args()

    log.info("=== generate_equiv_pairs ===")
    log.info("benchmark:     %s", args.benchmark)
    log.info("perturbations: %s", args.perturbations)
    log.info("save_dir:      %s", args.save_dir)

    bm = libero_benchmark.get_benchmark_dict()[args.benchmark]()
    num_tasks = bm.get_num_tasks()
    task_indices = args.task_indices if args.task_indices is not None else list(range(num_tasks))

    log.info("Tasks to process: %s (total %d)", task_indices, num_tasks)

    for task_idx in tqdm(task_indices, desc="Tasks"):
        try:
            generate_for_task(
                bm=bm,
                task_idx=task_idx,
                perturbations=args.perturbations,
                save_dir=args.save_dir,
                demos_per_task=args.demos_per_task,
                n_dummy_steps=args.n_dummy_steps,
                overwrite=args.overwrite,
            )
        except Exception as e:
            log.error("Task %d failed: %s", task_idx, e, exc_info=True)

    log.info("Done. Output: %s", args.save_dir)


if __name__ == "__main__":
    main()
