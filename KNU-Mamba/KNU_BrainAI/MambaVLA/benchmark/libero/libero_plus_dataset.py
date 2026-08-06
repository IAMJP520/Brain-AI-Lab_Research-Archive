"""
RLDS (tfrecord) dataset reader for LIBERO-plus.

Reads tfrecord files produced by tensorflow_datasets WITHOUT requiring tensorflow.
Uses pure Python struct + protobuf wire format parsing.

RLDS feature layout (all per-episode, flattened):
  steps/action                  : FloatList  T*7
  steps/observation/image        : BytesList  T × JPEG(256×256×3)  agentview
  steps/observation/wrist_image  : BytesList  T × JPEG(256×256×3)  eye_in_hand
  steps/observation/state        : FloatList  T*8  (6D pose + 2D gripper)
  steps/observation/joint_state  : FloatList  T*7
  steps/language_instruction     : BytesList  (same instruction repeated T times)
  episode_metadata/file_path     : BytesList  original HDF5 path
"""

import os
import re
import struct
import pickle
import logging
from io import BytesIO
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from PIL import Image as PILImage
from torch.utils.data import Dataset

log = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Minimal tfrecord / protobuf wire-format parser (no tensorflow required)
# ---------------------------------------------------------------------------

def _read_tfrecord_records(path: str):
    """Yield raw bytes for each record in a tfrecord file."""
    with open(path, "rb") as f:
        while True:
            header = f.read(8)
            if not header or len(header) < 8:
                break
            length = struct.unpack("<Q", header)[0]
            f.read(4)           # masked CRC of length (skip)
            data = f.read(length)
            f.read(4)           # masked CRC of data (skip)
            yield data


def _decode_varint(data: bytes, pos: int):
    result, shift = 0, 0
    while True:
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            break
        shift += 7
    return result, pos


def _decode_field(data: bytes, pos: int):
    """Decode one protobuf field. Returns (field_number, wire_type, value, new_pos)."""
    tag, pos = _decode_varint(data, pos)
    wire_type = tag & 0x7
    field_number = tag >> 3
    if wire_type == 0:          # varint
        val, pos = _decode_varint(data, pos)
    elif wire_type == 2:        # length-delimited
        length, pos = _decode_varint(data, pos)
        val = data[pos: pos + length]
        pos += length
    else:
        raise ValueError(f"Unsupported wire_type={wire_type}")
    return field_number, wire_type, val, pos


def _parse_feature(feat_bytes: bytes) -> dict:
    """
    Parse a tf.train.Feature proto.
    Returns dict with keys 'bytes', 'floats', 'ints' as lists.
    """
    result = {"bytes": [], "floats": [], "ints": []}
    pos = 0
    while pos < len(feat_bytes):
        fn, wt, val, pos = _decode_field(feat_bytes, pos)
        if fn == 1 and wt == 2:     # BytesList: field1 = repeated bytes
            p2 = 0
            while p2 < len(val):
                fn2, wt2, v2, p2 = _decode_field(val, p2)
                if fn2 == 1 and wt2 == 2:
                    result["bytes"].append(v2)
        elif fn == 2 and wt == 2:   # FloatList: field1 = packed floats
            p2 = 0
            while p2 < len(val):
                fn2, wt2, v2, p2 = _decode_field(val, p2)
                if fn2 == 1 and wt2 == 2:
                    n = len(v2) // 4
                    result["floats"].extend(struct.unpack(f"<{n}f", v2))
        elif fn == 3 and wt == 2:   # Int64List: field1 = packed int64
            p2 = 0
            while p2 < len(val):
                fn2, wt2, v2, p2 = _decode_field(val, p2)
                if fn2 == 1 and wt2 == 2:
                    n = len(v2) // 8
                    result["ints"].extend(struct.unpack(f"<{n}q", v2))
    return result


def _parse_tf_example(record: bytes) -> dict:
    """
    Parse a tf.train.Example protobuf → dict[key: str → Feature].
    tf.train.Example:  field1 = Features
    tf.train.Features: field1 = map<string, Feature>
    Map entry:         field1 = key (string), field2 = Feature bytes
    """
    features = {}
    # field 1 = Features
    _, _, features_bytes, _ = _decode_field(record, 0)
    pos = 0
    while pos < len(features_bytes):
        fn, wt, val, pos = _decode_field(features_bytes, pos)
        if fn == 1 and wt == 2:    # map entry
            p2, key, feat_data = 0, None, None
            while p2 < len(val):
                fn2, wt2, v2, p2 = _decode_field(val, p2)
                if fn2 == 1 and wt2 == 2:
                    key = v2.decode("utf-8")
                elif fn2 == 2 and wt2 == 2:
                    feat_data = v2
            if key is not None:
                features[key] = feat_data
    return features


# ---------------------------------------------------------------------------
# Helper: task name extraction & embedding lookup
# ---------------------------------------------------------------------------

def _task_name_from_file_path(file_path: str) -> str:
    """
    Extract base task name from episode_metadata/file_path.
    e.g. '.../pick_up_the_soup_demo.hdf5' → 'pick_up_the_soup'
    (removes _demo suffix, 5 chars, matching LiberoDataset convention)
    """
    base = os.path.basename(file_path).split(".")[0]
    if base.endswith("_demo"):
        base = base[:-5]
    return base


_LIBERO_PLUS_SUFFIXES = re.compile(
    r"(_table_\d+|_tb_\d+|_language_\d+|_add_\d+|_lan_\d+|_view_\d+)$"
)


def expand_tasks_for_bddl(base_tasks: dict, bddl_dir: str) -> dict:
    """
    Extend a base {task_name → embedding} dict so that all bddl file
    names in *bddl_dir* (without extension) are also valid keys.

    LIBERO-plus bddl files follow patterns:
      <base_task_name>_table_N.bddl
      <base_task_name>_tb_N.bddl
      <base_task_name>_language_N.bddl
      <base_task_name>_add_N.bddl
      <base_task_name>.bddl          (same as base)

    We strip the suffix and look up embedding in base_tasks.
    """
    expanded = dict(base_tasks)
    if not os.path.isdir(bddl_dir):
        log.warning("bddl_dir not found: %s", bddl_dir)
        return expanded

    for fname in os.listdir(bddl_dir):
        if not fname.endswith(".bddl"):
            continue
        bddl_key = fname[:-5]           # remove .bddl
        if bddl_key in expanded:
            continue
        # Try stripping LIBERO-plus suffix
        stripped = _LIBERO_PLUS_SUFFIXES.sub("", bddl_key)
        if stripped in base_tasks:
            expanded[bddl_key] = base_tasks[stripped]

    return expanded


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class LiberoRLDSDataset(Dataset):
    """
    PyTorch Dataset that reads LIBERO-plus RLDS (tfrecord) data
    without requiring tensorflow.

    Returns the same (obs_dict, action, mask) format as LiberoDataset
    so it is drop-in compatible with the existing Trainer.

    obs_dict keys:
      agentview_image   : Tensor [1, 3, H, W]  float32 in [0, 1]
      eye_in_hand_image : Tensor [1, 3, H, W]  float32 in [0, 1]
      lang_emb          : Tensor [1, 512]       float32
      robot_states      : Tensor [1, state_dim] float32

    action : Tensor [chunck_size, action_dim]
    mask   : Tensor [chunck_size]
    """

    def __init__(
        self,
        rlds_dir: str,
        language_embeddings_dir: str,
        benchmark_type: str = "libero_object",
        bddl_dir: Optional[str] = None,
        device: str = "cpu",
        action_dim: int = 7,
        state_dim: int = 9,
        max_len_data: int = 250,
        chunck_size: int = 1,
        demos_per_task: int = 50,
        image_size: int = 128,
        cache_dir: Optional[str] = None,
    ):
        self.rlds_dir = rlds_dir
        self.benchmark_type = benchmark_type
        self.action_dim = action_dim
        self.state_dim = state_dim
        self.max_len_data = max_len_data
        self.chunck_size = chunck_size
        self.demos_per_task = demos_per_task
        self.image_size = image_size
        # Default cache dir: same level as rlds_dir, named .cache_<benchmark>
        self.cache_dir = cache_dir or os.path.join(
            os.path.dirname(rlds_dir), f".cache_{benchmark_type}"
        )

        log.info("Loading RLDS dataset from: %s", rlds_dir)

        # --- Load task embeddings from pkl ---
        pkl_path = os.path.join(language_embeddings_dir, f"{benchmark_type}.pkl")
        if not os.path.exists(pkl_path):
            base_bench = benchmark_type.replace("_plus", "")
            pkl_path = os.path.join(language_embeddings_dir, f"{base_bench}.pkl")
        with open(pkl_path, "rb") as f:
            self.tasks: dict = pickle.load(f)
        log.info("Loaded %d task embeddings from %s", len(self.tasks), pkl_path)

        # Expand tasks dict with bddl file name variants (for evaluation)
        if bddl_dir and os.path.isdir(bddl_dir):
            self.tasks = expand_tasks_for_bddl(self.tasks, bddl_dir)
            log.info("Expanded task dict to %d entries", len(self.tasks))

        # --- Load all episodes (with disk cache) ---
        self._load_episodes_cached()

        # --- Build slice index for __getitem__ ---
        self.slices = self._build_slices()

        log.info(
            "Dataset ready: %d episodes, %d slices",
            len(self.agentview_jpeg),
            len(self.slices),
        )

    # ------------------------------------------------------------------
    # Internal: data loading with disk cache
    # ------------------------------------------------------------------

    def _cache_key(self) -> str:
        """Unique filename for the current (benchmark, demos_per_task, max_len_data) combo."""
        return f"{self.benchmark_type}_d{self.demos_per_task}_t{self.max_len_data}.pkl"

    def _load_episodes_cached(self):
        """Load episodes from disk cache if available, else scan tfrecords and save cache."""
        os.makedirs(self.cache_dir, exist_ok=True)
        cache_file = os.path.join(self.cache_dir, self._cache_key())

        if os.path.exists(cache_file):
            log.info("Loading from cache: %s", cache_file)
            with open(cache_file, "rb") as f:
                data = pickle.load(f)
            self.agentview_jpeg = data["agentview_jpeg"]
            self.wrist_jpeg = data["wrist_jpeg"]
            self.joint_states_list = data["joint_states_list"]
            self.gripper_states_list = data["gripper_states_list"]
            self.actions_list = data["actions_list"]
            self.data_embs = data["data_embs"]
            self.lengths = data["lengths"]
            log.info("Loaded %d episodes from cache", len(self.lengths))
        else:
            log.info("No cache found. Scanning tfrecords (first run is slow)...")
            self._load_episodes()
            # Save cache
            data = {
                "agentview_jpeg": self.agentview_jpeg,
                "wrist_jpeg": self.wrist_jpeg,
                "joint_states_list": self.joint_states_list,
                "gripper_states_list": self.gripper_states_list,
                "actions_list": self.actions_list,
                "data_embs": self.data_embs,
                "lengths": self.lengths,
            }
            with open(cache_file, "wb") as f:
                pickle.dump(data, f, protocol=4)
            log.info("Saved cache: %s", cache_file)

    def _load_episodes(self):
        """Read all tfrecord shards and populate episode buffers."""
        # Per-task episode counter for demos_per_task limit
        task_counts: dict = {}

        # Buffers (one entry per kept episode)
        self.agentview_jpeg: List[List[bytes]] = []
        self.wrist_jpeg: List[List[bytes]] = []
        self.joint_states_list: List[np.ndarray] = []
        self.gripper_states_list: List[np.ndarray] = []
        self.data_embs: List[torch.Tensor] = []
        self.actions_list: List[np.ndarray] = []     # [T, 7]
        self.lengths: List[int] = []

        shard_files = sorted(
            f for f in os.listdir(self.rlds_dir) if f.endswith(".tfrecord" + self._shard_suffix(self.rlds_dir))
            or "tfrecord" in f
        )
        # Fallback: list all files, filter to tfrecord
        if not shard_files:
            shard_files = sorted(
                f for f in os.listdir(self.rlds_dir)
                if "tfrecord" in f and not f.endswith(".json")
            )

        log.info("Found %d tfrecord shards", len(shard_files))

        n_pkl_tasks = len(self.tasks)   # maximum distinct tasks we can embed
        max_total = n_pkl_tasks * self.demos_per_task

        done = False
        for shard_fname in shard_files:
            if done:
                break
            shard_path = os.path.join(self.rlds_dir, shard_fname)
            for record in _read_tfrecord_records(shard_path):
                feats = _parse_tf_example(record)
                self._process_episode(feats, task_counts)
                # Early-exit once every known task has reached its quota
                if sum(task_counts.values()) >= max_total:
                    log.info("All task quotas filled (%d episodes). Stopping early.", sum(task_counts.values()))
                    done = True
                    break

    @staticmethod
    def _shard_suffix(rlds_dir: str) -> str:
        """Detect shard suffix like '-00000-of-00256'."""
        return ""  # handled by the contains-check

    def _process_episode(self, feats: dict, task_counts: dict):
        """Parse one episode's features and append to buffers if within quota."""
        # --- Extract task name and embedding ---
        file_path_bytes = _parse_feature(feats.get("episode_metadata/file_path", b""))["bytes"]
        if file_path_bytes:
            task_name = _task_name_from_file_path(file_path_bytes[0].decode("utf-8"))
        else:
            lang_feat = _parse_feature(feats.get("steps/language_instruction", b""))
            if lang_feat["bytes"]:
                raw_lang = lang_feat["bytes"][0].decode("utf-8")
                task_name = raw_lang.replace(" ", "_")
            else:
                return  # cannot determine task name

        # Check demos_per_task quota
        count = task_counts.get(task_name, 0)
        if count >= self.demos_per_task:
            return
        task_counts[task_name] = count + 1

        # Get task embedding
        if task_name not in self.tasks:
            log.debug("Task '%s' not in embeddings pkl, skipping", task_name)
            return
        task_emb = self.tasks[task_name]
        if not isinstance(task_emb, torch.Tensor):
            task_emb = torch.tensor(task_emb, dtype=torch.float32)
        else:
            task_emb = task_emb.float()

        # --- Parse actions [T, 7] ---
        action_floats = _parse_feature(feats["steps/action"])["floats"]
        T = len(action_floats) // self.action_dim
        if T == 0:
            return
        actions = np.array(action_floats, dtype=np.float32).reshape(T, self.action_dim)

        # --- Parse robot states ---
        joint_floats = _parse_feature(feats["steps/observation/joint_state"])["floats"]
        state_floats = _parse_feature(feats["steps/observation/state"])["floats"]

        joint_states = np.array(joint_floats, dtype=np.float32).reshape(T, 7)
        full_state = np.array(state_floats, dtype=np.float32).reshape(T, 8)
        gripper_states = full_state[:, 6:]          # last 2 dims = gripper

        # --- Parse images (JPEG bytes) ---
        agentview_bytes = _parse_feature(feats["steps/observation/image"])["bytes"]
        wrist_bytes = _parse_feature(feats["steps/observation/wrist_image"])["bytes"]

        if len(agentview_bytes) != T or len(wrist_bytes) != T:
            log.warning("Image count mismatch (T=%d, agent=%d, wrist=%d), skipping",
                        T, len(agentview_bytes), len(wrist_bytes))
            return

        # Truncate to max_len_data
        eff_T = min(T, self.max_len_data)
        actions = actions[:eff_T]
        joint_states = joint_states[:eff_T]
        gripper_states = gripper_states[:eff_T]
        agentview_bytes = agentview_bytes[:eff_T]
        wrist_bytes = wrist_bytes[:eff_T]

        # Append to buffers
        self.agentview_jpeg.append(agentview_bytes)
        self.wrist_jpeg.append(wrist_bytes)
        self.joint_states_list.append(joint_states)
        self.gripper_states_list.append(gripper_states)
        self.actions_list.append(actions)
        self.data_embs.append(task_emb)
        self.lengths.append(eff_T)

    # ------------------------------------------------------------------
    # Build padded tensors after loading
    # ------------------------------------------------------------------

    def _build_slices(self):
        """
        Build (episode_idx, start, end) slice tuples.
        Also converts actions to a padded tensor for get_all_actions().
        """
        n_episodes = len(self.agentview_jpeg)
        max_T = self.max_len_data

        # Padded action tensor: [N, max_T, action_dim]
        self.actions = torch.zeros(n_episodes, max_T, self.action_dim, dtype=torch.float32)
        self.masks = torch.zeros(n_episodes, max_T, dtype=torch.float32)

        for i, (act, eff_T) in enumerate(zip(self.actions_list, self.lengths)):
            self.actions[i, :eff_T, :] = torch.from_numpy(act)
            self.masks[i, :eff_T] = 1.0

        # Free raw lists
        del self.actions_list

        # Build slices
        slices = []
        for i, eff_T in enumerate(self.lengths):
            if eff_T - self.chunck_size < 0:
                log.debug("Skipped short episode %d (len=%d, chunk=%d)", i, eff_T, self.chunck_size)
                continue
            slices += [
                (i, s, s + self.chunck_size)
                for s in range(eff_T - self.chunck_size + 1)
            ]
        return slices

    # ------------------------------------------------------------------
    # Scaler helper (matches LiberoDataset interface)
    # ------------------------------------------------------------------

    def get_all_actions(self) -> torch.Tensor:
        """Return all valid actions concatenated on dim 0 for scaler fitting."""
        parts = []
        for i, eff_T in enumerate(self.lengths):
            parts.append(self.actions[i, :eff_T, :])
        return torch.cat(parts, dim=0)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def get_seq_length(self, idx: int) -> int:
        return self.lengths[idx]

    def __len__(self) -> int:
        return len(self.slices)

    def __getitem__(self, idx: int):
        i, start, end = self.slices[idx]

        # Decode JPEG images (single frame at 'start')
        agentview_rgb = self._decode_jpeg(self.agentview_jpeg[i][start])   # [H, W, 3]
        wrist_rgb = self._decode_jpeg(self.wrist_jpeg[i][start])            # [H, W, 3]

        # Robot state
        joint = self.joint_states_list[i][start]        # [7]
        gripper = self.gripper_states_list[i][start]    # [2]
        robot_state = np.concatenate([joint, gripper])  # [9]

        task_emb = self.data_embs[i]

        # Convert to tensors: add time dimension [1, ...]
        agentview_t = torch.from_numpy(agentview_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        wrist_t = torch.from_numpy(wrist_rgb).float().permute(2, 0, 1).unsqueeze(0) / 255.0
        robot_t = torch.from_numpy(robot_state).float().unsqueeze(0)

        obs = {
            "agentview_image": agentview_t,         # [1, 3, H, W]
            "eye_in_hand_image": wrist_t,           # [1, 3, H, W]
            "lang_emb": task_emb.float(),           # [1, 512]
            "robot_states": robot_t,                # [1, 9]
        }

        act = self.actions[i, start:end]            # [chunck_size, 7]
        mask = self.masks[i, start:end]             # [chunck_size]

        return obs, act, mask

    # ------------------------------------------------------------------
    # Image helpers
    # ------------------------------------------------------------------

    def _decode_jpeg(self, jpeg_bytes: bytes) -> np.ndarray:
        """Decode JPEG bytes → uint8 [H, W, 3] numpy array (resized to image_size)."""
        img = PILImage.open(BytesIO(jpeg_bytes)).convert("RGB")
        if img.width != self.image_size or img.height != self.image_size:
            img = img.resize((self.image_size, self.image_size), PILImage.BILINEAR)
        return np.array(img, dtype=np.uint8)
