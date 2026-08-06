"""
Configuration for LIBERO-plus RLDS dataset training.
Based on config.py but adapted for:
  - RLDS (tfrecord) data format
  - STATE_DIM = 9  (joint_state[7] + gripper[2] from RLDS observation)
  - Image 256×256 in raw data, resized to 128×128 before model
  - Paths pointing to /home/HDD/LIBERO-plus
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Tuple
import torch

# -------------------------------------------------------------------------
# Shared constants (identical to config.py)
# -------------------------------------------------------------------------
DEVICE = "cuda"
ACTION_DIM = 7
STATE_DIM = 9          # joint_state[7] + gripper[2]
LATENT_DIM = 256
LANG_EMB_DIM = 512
len_embd = 256
perception_seq_len = 1
action_seq_len = 10
consider_robot_states = False
CAMERA_NAMES = ["agentview", "eye_in_hand"]

# LIBERO-plus paths
LIBERO_PLUS_ROOT = "/home/HDD/LIBERO-plus"
RLDS_DATA_ROOT = f"{LIBERO_PLUS_ROOT}/datasets/rlds_data"
BDDL_ROOT = f"{LIBERO_PLUS_ROOT}/libero/libero/bddl_files"


# -------------------------------------------------------------------------
# Sub-configs (reuse identical structure to config.py)
# -------------------------------------------------------------------------

@dataclass
class WandbConfig:
    enabled: bool = True
    entity: Optional[str] = ""
    project: Optional[str] = "mamba_vla_plus"
    mode: Optional[str] = None
    tags: List[str] = field(default_factory=list)


@dataclass
class OptimizerConfig:
    _target_: str = "torch.optim.AdamW"
    transformer_weight_decay: float = 0.05
    obs_encoder_weight_decay: float = 0.05
    learning_rate: float = 1e-4
    betas: List[float] = field(default_factory=lambda: [0.9, 0.9])


@dataclass
class LRSchedulerConfig:
    init_lr: float = 1e-4
    init_lr_scale: float = 0.1
    final_lr_scale: float = 1e-6
    total_steps: int = 50000
    phase_ratio: str = "(0.02, 0.08, 0.9)"
    lr: float = 1e-4


@dataclass
class ShapeMetaConfig:
    obs: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "agentview_image": {"shape": [3, 128, 128], "type": "rgb"},
        "eye_in_hand_image": {"shape": [3, 128, 128], "type": "rgb"},
    })


@dataclass
class MambaEncoderConfig:
    _target_: str = "MambaVLA.MambaModel"
    d_model: int = 256
    n_layer: int = 5
    d_intermediate: int = 256
    ssm_cfg: Dict[str, Any] = field(default_factory=lambda: {
        "layer": "Mamba1",
        "d_state": 64,
        "d_conv": 4,
        "expand": 2,
    })


@dataclass
class BackboneConfig:
    _target_: str = "MambaVLA.MambaVLAPolicy"
    latent_dim: int = LATENT_DIM
    action_dim: int = ACTION_DIM
    lang_emb_dim: int = LANG_EMB_DIM
    goal_conditioned: bool = True
    lang_tok_len: int = 1
    obs_tok_len: int = 2
    action_seq_len: int = action_seq_len
    embed_pdrob: float = 0.1
    embed_dim: int = LATENT_DIM
    device: str = DEVICE
    linear_output: bool = True
    use_ada_conditioning: bool = True
    use_sigma_film: bool = False
    use_action_decoder: bool = False
    action_decoder_heads: int = 4
    action_decoder_mlp_ratio: float = 2.0
    action_decoder_dropout: float = 0.1
    decoder_use_action_tokens_as_queries: bool = True
    encoder: MambaEncoderConfig = field(default_factory=MambaEncoderConfig)


@dataclass
class ActionFlowMatchingConfig:
    _target_: str = "MambaVLA.ActionFLowMatching"
    ln: bool = False
    device: str = DEVICE
    backbones: BackboneConfig = field(default_factory=BackboneConfig)


@dataclass
class ObsEncoderConfig:
    _target_: str = "MambaVLA.MultiImageObsEncoder"
    shape_meta: Dict = field(default_factory=lambda: {
        "obs": {
            "agentview_image": {"shape": [3, 128, 128], "type": "rgb"},
            "eye_in_hand_image": {"shape": [3, 128, 128], "type": "rgb"},
        }
    })
    rgb_model: Dict = field(default_factory=lambda: {
        "_target_": "MambaVLA.ResNetEncoder",
        "latent_dim": 256,
        "pretrained": True,
        "freeze_backbone": False,
        "use_mlp": True,
    })
    resize_shape: Optional[Tuple[int, int]] = None
    random_crop: bool = False
    use_group_norm: bool = True
    share_rgb_model: bool = False
    imagenet_norm: bool = True


@dataclass
class LanguageEncoderConfig:
    _target_: str = "MambaVLA.LangClip"


@dataclass
class ModelConfig:
    _target_: str = "MambaVLA.MambaVLA"
    if_film_condition: bool = False
    consider_robot_states: bool = consider_robot_states
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    use_lr_scheduler: bool = False
    perception_seq_len: int = perception_seq_len
    action_seq_len: int = action_seq_len
    cam_names: List[str] = field(default_factory=lambda: CAMERA_NAMES)
    device: str = DEVICE
    state_dim: int = STATE_DIM
    latent_dim: int = LATENT_DIM
    action_dim: int = ACTION_DIM
    sampling_steps: int = 4
    model: ActionFlowMatchingConfig = field(default_factory=ActionFlowMatchingConfig)
    obs_encoders: ObsEncoderConfig = field(default_factory=ObsEncoderConfig)
    language_encoders: LanguageEncoderConfig = field(default_factory=LanguageEncoderConfig)


@dataclass
class DataLoadingConfig:
    train_batch_size: int = 256
    val_batch_size: int = 256
    num_workers: int = 0


@dataclass
class TrainingConfig:
    epoch: int = 50
    perception_seq_len: int = perception_seq_len
    eval_every_n_epochs: int = 5
    save_every_n_epochs: int = 10


@dataclass
class DataScalingConfig:
    scale_data: bool = True
    scaling_type: str = "minmax"


@dataclass
class EMAConfig:
    decay_ema: float = 0.995
    if_use_ema: bool = True


@dataclass
class TrainerConfig:
    _target_: str = "MambaVLA.Trainer"
    device: str = DEVICE
    data_loading: DataLoadingConfig = field(default_factory=DataLoadingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data_scaling: DataScalingConfig = field(default_factory=DataScalingConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)

    @property
    def train_batch_size(self) -> int: return self.data_loading.train_batch_size
    @property
    def val_batch_size(self) -> int: return self.data_loading.val_batch_size
    @property
    def num_workers(self) -> int: return self.data_loading.num_workers
    @property
    def epoch(self) -> int: return self.training.epoch
    @property
    def perception_seq_len(self) -> int: return self.training.perception_seq_len
    @property
    def eval_every_n_epochs(self) -> int: return self.training.eval_every_n_epochs
    @property
    def save_every_n_epochs(self) -> int: return self.training.save_every_n_epochs
    @property
    def scale_data(self) -> bool: return self.data_scaling.scale_data
    @property
    def scaling_type(self) -> str: return self.data_scaling.scaling_type
    @property
    def decay_ema(self) -> float: return self.ema.decay_ema
    @property
    def if_use_ema(self) -> bool: return self.ema.if_use_ema


# -------------------------------------------------------------------------
# RLDS-specific dataset config
# -------------------------------------------------------------------------

@dataclass
class RLDSDatasetConfig:
    """Configuration for LiberoRLDSDataset (LIBERO-plus tfrecord reader)."""
    _target_: str = "MambaVLA.benchmark.libero.libero_plus_dataset.LiberoRLDSDataset"
    benchmark_type: str = "libero_object"

    # Path to the versioned tfrecord directory, e.g.:
    #   /home/HDD/LIBERO-plus/datasets/rlds_data/libero_object/1.0.0
    rlds_dir: str = f"{RLDS_DATA_ROOT}/libero_object/1.0.0"

    # Path to bddl files for the suite (used to expand task embedding dict)
    bddl_dir: str = f"{BDDL_ROOT}/libero_object"

    demos_per_task: int = 10000  # 전체 로드 (태스크당 최대 500개)
    max_len_data: int = 250
    image_size: int = 128       # resize 256→128 before feeding model
    perception_seq_len: int = perception_seq_len
    action_seq_len: int = action_seq_len

    # Model-compatible dims
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    obs_dim: int = STATE_DIM

    # Config extras (not passed to dataset constructor, used in MainConfig)
    multistep: int = 10
    goal_conditioned: bool = True
    use_pos_emb: bool = True
    num_sampling_steps: int = 4
    if_use_ema: bool = True
    obs_tokens: int = 2
    consider_robot_states: bool = consider_robot_states
    camera_names: List[str] = field(default_factory=lambda: CAMERA_NAMES)
    shape_meta: ShapeMetaConfig = field(default_factory=ShapeMetaConfig)
    len_embd: int = len_embd
    lang_emb_dim: int = LANG_EMB_DIM
    latent_dim: int = LATENT_DIM
    n_heads: int = 4
    mamba_encoder_cfg: Dict[str, Any] = field(default_factory=dict)
    mamba_n_layer_encoder: int = 4


@dataclass
class SimulationConfig:
    _target_: str = "MambaVLA.benchmark.libero.libero_sim.LiberoSim"
    rollouts: int = 1
    max_step_per_episode: int = 600
    benchmark_type: str = "libero_object"
    use_eye_in_hand: bool = False
    seed: int = 0
    device: str = DEVICE
    render_image: bool = False
    n_cores: int = 2
    use_multiprocessing: bool = False
    save_video: bool = True
    save_video_dir: str = "/home/HDD/jpjang_HDD/eval_videos/"


# -------------------------------------------------------------------------
# Main config
# -------------------------------------------------------------------------

@dataclass
class MainPlusConfig:
    """Main config for LIBERO-plus RLDS training."""
    model_name: str = "mamba_plus"
    group: str = "MambaVLA-Plus"
    seed: int = 0

    wandb: WandbConfig = field(default_factory=WandbConfig)
    dataset: RLDSDatasetConfig = field(default_factory=RLDSDatasetConfig)
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)

    # Training params
    train_batch_size: int = 256
    val_batch_size: int = 256
    num_workers: int = 0
    device: str = DEVICE
    epoch: int = 50
    eval_every_n_epochs: int = 10
    scale_data: bool = True
    scaling_type: str = "minmax"

    obs_dim: int = STATE_DIM
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    max_len_data: int = 250

    consider_robot_states: bool = consider_robot_states
    camera_names: List[str] = field(default_factory=lambda: CAMERA_NAMES)
    shape_meta: ShapeMetaConfig = field(default_factory=ShapeMetaConfig)

    chunck_size: int = 10
    perception_seq_len: int = perception_seq_len
    action_seq_len: int = action_seq_len
    multistep: int = 10

    goal_conditioned: bool = True
    use_pos_emb: bool = True
    num_sampling_steps: int = 4
    if_use_ema: bool = True
    obs_tokens: int = 2

    len_embd: int = len_embd
    lang_emb_dim: int = LANG_EMB_DIM
    latent_dim: int = LATENT_DIM
    n_heads: int = 4
    mamba_encoder_cfg: Dict[str, Any] = field(default_factory=lambda: {
        "layer": "Mamba1",
        "d_state": 64,
        "d_conv": 5,
        "expand": 2,
    })
    mamba_n_layer_encoder: int = 5


# -------------------------------------------------------------------------
# Factory helpers (one per benchmark_type)
# -------------------------------------------------------------------------

def _make_config(benchmark_type: str) -> MainPlusConfig:
    cfg = MainPlusConfig()
    cfg.dataset.benchmark_type = benchmark_type
    cfg.dataset.rlds_dir = f"{RLDS_DATA_ROOT}/{benchmark_type}/1.0.0"
    cfg.dataset.bddl_dir = f"{BDDL_ROOT}/{benchmark_type}"
    cfg.simulation.benchmark_type = benchmark_type
    return cfg


def create_libero_object_plus_config() -> MainPlusConfig:
    return _make_config("libero_object")


def create_libero_spatial_plus_config() -> MainPlusConfig:
    return _make_config("libero_spatial")


def create_libero_goal_plus_config() -> MainPlusConfig:
    return _make_config("libero_goal")


def create_libero_10_plus_config() -> MainPlusConfig:
    return _make_config("libero_10")
