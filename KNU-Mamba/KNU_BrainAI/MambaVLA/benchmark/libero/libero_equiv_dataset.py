"""
libero_equiv_dataset.py — LiberoDataset + Spatial Equivariance Pairs

LiberoDataset를 확장해 Spatial Equivariance Loss용 pair 데이터를 제공.

각 __getitem__은 기존 (obs_dict, action, mask)에 더해:
    obs_dict_pert : 섭동 환경 초기 관찰 (이미지만; lang_emb은 원본과 동일)
    delta_object  : world coordinate 물체 이동 벡터 (3D float32)
    has_equiv     : bool — pair가 유효한지 (False면 pert/delta 모두 zeros)

사용:
    dataset = LiberoEquivDataset(
        data_directory="libero_object",
        equiv_pairs_path="/home/HDD/LIBERO-PRO/equiv_pairs/",
        equiv_prob=0.5,        # batch의 50%에 equivariance pair 적용
        perturbations=["x0.1","x0.2",...],
    )
    obs, act, mask, obs_pert, delta, has_equiv = dataset[i]

has_equiv=False인 경우:
    obs_pert  값은 zeros (연산 skip 시 has_equiv 마스크 사용)
    delta     값은 zeros
"""

import logging
import os
import random
from typing import Optional, List

import h5py
import numpy as np
import torch

from MambaVLA.benchmark.libero.libero_dataset import LiberoDataset

log = logging.getLogger(__name__)


class LiberoEquivDataset(LiberoDataset):
    """LiberoDataset + equivariance pair 지원."""

    def __init__(
        self,
        *args,
        equiv_pairs_path: Optional[str] = None,
        equiv_prob: float = 0.5,
        perturbations: Optional[List[str]] = None,
        **kwargs,
    ):
        """
        Args:
            equiv_pairs_path: generate_equiv_pairs.py로 생성한 HDF5 디렉토리 경로.
                              None이면 equivariance pair 없이 기존 LiberoDataset처럼 동작.
            equiv_prob: 각 샘플에 equivariance pair를 붙일 확률 (0~1).
            perturbations: 사용할 섭동 이름 목록 (예: ["x0.1", "x0.2"]).
                          None이면 HDF5에 있는 모든 섭동 사용.
        """
        # 부모 __init__ 호출 (파일 로딩, slices 생성 등)
        super().__init__(*args, **kwargs)

        self.equiv_pairs_path = equiv_pairs_path
        self.equiv_prob = equiv_prob

        # 에피소드별 (task_name, demo_idx_in_file) 정보는 부모에서 로딩 중 기록해야 함.
        # LiberoDataset은 이 정보를 저장하지 않으므로 여기서 재구성.
        self._episode_info = self._build_episode_info(*args, **kwargs)

        # Equiv pair 데이터 로드
        self._equiv_data = None
        if equiv_pairs_path is not None:
            self._equiv_data = self._load_equiv_data(equiv_pairs_path, perturbations)
            if self._equiv_data is not None:
                log.info(
                    "[LiberoEquivDataset] Loaded equiv pairs from %s "
                    "(prob=%.2f, perturbations=%s)",
                    equiv_pairs_path,
                    equiv_prob,
                    list(self._equiv_data.get("_perturbation_names", [])),
                )
        else:
            log.info("[LiberoEquivDataset] equiv_pairs_path=None — no equivariance pairs.")

    # ------------------------------------------------------------------
    # Episode info reconstruction
    # ------------------------------------------------------------------

    def _build_episode_info(self, data_directory, *args, **kwargs):
        """
        부모 __init__과 동일한 순서로 파일·데모를 순회해
        (task_name, demo_idx_in_file) 리스트를 재구성.

        LiberoDataset의 내부 로딩 순서를 미러링하므로
        부모가 바뀌면 이 함수도 업데이트해야 함.
        """
        from MambaVLA.utils.sim_path import sim_framework_path

        start_idx = kwargs.get("start_idx", 0)
        demos_per_task = kwargs.get("demos_per_task", 1)
        data_dir = sim_framework_path(data_directory)

        episode_info = []  # [(task_name, demo_idx_in_file), ...]

        file_list = os.listdir(data_dir)
        for file in file_list:
            if not file.endswith(".hdf5"):
                continue

            import h5py as _h5
            fpath = os.path.join(data_dir, file)
            with _h5.File(fpath, "r") as f:
                demo_keys_list = list(f["data"].keys())

            indices = np.argsort([int(elem[5:]) for elem in demo_keys_list])
            task_name = os.path.basename(file).split(".")[0][:-5]

            for i in indices[start_idx: start_idx + demos_per_task]:
                episode_info.append((task_name, int(i)))

        return episode_info

    # ------------------------------------------------------------------
    # Equiv pair loading
    # ------------------------------------------------------------------

    def _load_equiv_data(self, equiv_pairs_path: str, perturbations: Optional[List[str]]):
        """
        HDF5에서 equiv pair 데이터를 메모리에 로드.

        Returns:
            dict mapping episode_idx → {pert_name → {agentview_rgb, eye_in_hand_rgb,
                                                      delta_object, robot_states}}
            또는 None (로딩 실패 시)
        """
        if not os.path.isdir(equiv_pairs_path):
            log.warning("[LiberoEquivDataset] equiv_pairs_path not found: %s", equiv_pairs_path)
            return None

        # task_name → HDF5 파일 매핑
        h5_files = {
            os.path.splitext(f)[0]: os.path.join(equiv_pairs_path, f)
            for f in os.listdir(equiv_pairs_path)
            if f.endswith(".h5")
        }

        if not h5_files:
            log.warning("[LiberoEquivDataset] No .h5 files found in %s", equiv_pairs_path)
            return None

        # episode_idx → equiv pair 데이터
        equiv_data = {}
        all_pert_names = set()

        for ep_idx, (task_name, demo_idx) in enumerate(self._episode_info):
            if task_name not in h5_files:
                equiv_data[ep_idx] = None
                continue

            ep_pairs = {}
            with h5py.File(h5_files[task_name], "r") as f:
                available_perts = list(f.keys())
                use_perts = perturbations if perturbations else available_perts

                for pert_name in use_perts:
                    if pert_name not in f:
                        continue
                    grp = f[pert_name]
                    n_demos = grp["agentview_rgb"].shape[0]
                    if demo_idx >= n_demos:
                        continue

                    ep_pairs[pert_name] = {
                        "agentview_rgb":   grp["agentview_rgb"][demo_idx].copy(),   # (128,128,3) uint8
                        "eye_in_hand_rgb": grp["eye_in_hand_rgb"][demo_idx].copy(), # (128,128,3) uint8
                        "delta_object":    grp["delta_object"][demo_idx].copy(),    # (3,) float32
                        "robot_states":    grp["robot_states"][demo_idx].copy(),    # (9,) float32
                    }
                    all_pert_names.add(pert_name)

            equiv_data[ep_idx] = ep_pairs if ep_pairs else None

        loaded_count = sum(1 for v in equiv_data.values() if v is not None)
        log.info(
            "[LiberoEquivDataset] Loaded equiv pairs for %d/%d episodes, "
            "perturbations: %s",
            loaded_count, len(self._episode_info), sorted(all_pert_names),
        )

        equiv_data["_perturbation_names"] = sorted(all_pert_names)
        return equiv_data

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __getitem__(self, idx):
        # 부모에서 기본 (obs, act, mask) 획득
        obs, act, mask = super().__getitem__(idx)

        # Equiv pair 없는 경우 → zeros + has_equiv=False 반환
        if self._equiv_data is None or random.random() > self.equiv_prob:
            obs_pert = self._make_zero_obs(obs)
            delta_obj = torch.zeros(3, dtype=torch.float32)
            has_equiv = torch.tensor(False)
            return obs, act, mask, obs_pert, delta_obj, has_equiv

        # episode index 추출 (슬라이스의 첫 번째 원소)
        ep_idx, start, end = self.slices[idx]

        ep_pairs = self._equiv_data.get(ep_idx)
        if ep_pairs is None:
            obs_pert = self._make_zero_obs(obs)
            delta_obj = torch.zeros(3, dtype=torch.float32)
            has_equiv = torch.tensor(False)
            return obs, act, mask, obs_pert, delta_obj, has_equiv

        # 랜덤 섭동 선택
        pert_name = random.choice(list(ep_pairs.keys()))
        pair = ep_pairs[pert_name]

        # obs_pert 구성 (이미지는 섭동 관찰, lang_emb은 원본과 동일)
        av_img  = torch.from_numpy(pair["agentview_rgb"]).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        eih_img = torch.from_numpy(pair["eye_in_hand_rgb"]).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        rs      = torch.from_numpy(pair["robot_states"]).float().unsqueeze(0)  # (1, 9)

        obs_pert = {
            "agentview_image":   av_img,           # (1, 3, 128, 128)
            "eye_in_hand_image": eih_img,           # (1, 3, 128, 128)
            "lang_emb":          obs["lang_emb"],   # same as original
            "robot_states":      rs,                # (1, 9)
        }

        delta_obj = torch.from_numpy(pair["delta_object"])  # (3,) float32
        has_equiv = torch.tensor(True)

        return obs, act, mask, obs_pert, delta_obj, has_equiv

    def _make_zero_obs(self, ref_obs: dict) -> dict:
        """has_equiv=False일 때 반환할 zeros obs_dict (ref_obs와 동일 shape)."""
        return {k: torch.zeros_like(v) for k, v in ref_obs.items()}
