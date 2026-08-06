"""
Dataclass-based configuration system to replace Hydra configuration.
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Any, Union, Tuple
import torch


# Common configuration values to avoid duplication 
# done
DEVICE = "cuda"
ACTION_DIM = 7
STATE_DIM = 9
LATENT_DIM = 256
LANG_EMB_DIM = 512
len_embd = 256
perception_seq_len = 1
action_seq_len = 5
consider_robot_states = False
CAMERA_NAMES = ["agentview", "eye_in_hand"]


@dataclass
class WandbConfig: #done
    """Wandb configuration."""
    enabled: bool = True #변수명
    entity: Optional[str] = "" #str이 들어오거나 None이 들어올 수 있음
    project: Optional[str] = "mamba_vla_jp"
    mode: Optional[str] = None
    tags: List[str] = field(default_factory=list) # 자료형: 리스트다.내용물: 문자열들이다.생성 방식: 객체를 만들 때마다 기존 것과 상관없는 깨끗한 새 리스트를 할당하라!


@dataclass #done
class OptimizerConfig:
    """Optimizer configuration."""
    _target_: str = "torch.optim.AdamW"
    transformer_weight_decay: float = 0.05
    obs_encoder_weight_decay: float = 0.05
    learning_rate: float = 1e-4
    betas: List[float] = field(default_factory=lambda: [0.9, 0.9]) # list를 쓰면: "아무것도 없는 빈 리스트를 새로 만들어라."
                                                                   # lambda를 쓰면: "내가 정한 특정 값이 들어있는 리스트(또는 객체)를 새로 만들어라."
#1. 변수: List[자료형] (리스트 형태) 의미: "이 변수는 리스트야. 그리고 그 리스트 **안(내용물)**에는 특정 자료형들이 줄지어 들어있을 거야."
#2. 변수: Optional[자료형] (선택적 존재) 의미: "이 변수에는 원래 이 자료형이 들어와야 하는데, 상황에 따라 값이 없을 수도 있어(None)."
#3. 변수: 자료형 (확정적 존재) 의미: "이 변수에는 반드시 이 자료형의 값이 들어와야 해. None은 허용되지 않아."
@dataclass
class LRSchedulerConfig: #done
    """Learning rate scheduler configuration."""
    init_lr: float = 1e-4
    init_lr_scale: float = 0.1
    final_lr_scale: float = 1e-6
    total_steps: int = 50000
    phase_ratio: str = "(0.02, 0.08, 0.9)"
    lr: float = 1e-4


@dataclass
class ShapeMetaConfig: # done
    """Shape metadata configuration for observations."""
    obs: Dict[str, Dict[str, Any]] = field(default_factory=lambda: {
        "agentview_image": {
            "shape": [3, 128, 128],
            "type": "rgb"
        },
        "eye_in_hand_image": {
            "shape": [3, 128, 128],
            "type": "rgb"
        }
    })


@dataclass
class MambaEncoderConfig: #done
    """Mamba encoder configuration."""
    _target_: str = "MambaVLA.MambaModel"
    d_model: int = 256
    n_layer: int = 5
    d_intermediate: int = 256
    ssm_cfg: Dict[str, Any] = field(default_factory=lambda: {
        "layer": "Mamba1",
        "d_state": 64,
        "d_conv": 4,
        "expand": 2
    })


@dataclass
class BackboneConfig:
    """Backbone configuration."""
    _target_: str = "MambaVLA.MambaVLAPolicy"
    latent_dim: int = LATENT_DIM
    action_dim: int = ACTION_DIM
    lang_emb_dim: int = LANG_EMB_DIM
    goal_conditioned: bool = True
    lang_tok_len: int = 1
    obs_tok_len: int = 2  # [SPATIAL_FILM] global tokens only (was 3 before spatial_film)
    action_seq_len: int = action_seq_len
    embed_pdrob: float = 0.1
    embed_dim: int = LATENT_DIM
    device: str = DEVICE
    linear_output: bool = True
    use_ada_conditioning: bool = False #Flow Matching을 위한 ada 컨디셔닝 사용
    use_sigma_film: bool = False
    use_action_decoder: bool = False
    action_decoder_heads: int = 4
    action_decoder_mlp_ratio: float = 2.0
    action_decoder_dropout: float = 0.1
    decoder_use_action_tokens_as_queries: bool = True
    # [SPATIAL_FILM] Spatial Token Separation + FiLM
    use_spatial_film: bool = True
    spatial_film_dim: int = 256
    num_global_tokens: int = 2
    num_spatial_tokens: int = 2
    # [SPATIAL_FILM_2D] 2D FiLM before GAP in SpatialBypassResNetEncoder
    use_spatial_film_2d: bool = False
    # [LANG_ATTN_POOL] Language-Guided Attention Pooling (DINOv2 spatial path, replaces AdaptiveAvgPool)
    use_lang_attn_pool: bool = False
    # [SPATIAL_SKIP] Spatial→Action Skip Connection (direct spatial_cond → action head)
    use_spatial_skip: bool = False
    # [SPATIAL_SCALE] Learnable scale factor for spatial FiLM conditioning
    use_spatial_scale: bool = False
    # [ENHANCED_SPATIAL_PROJ] Language-guided concat projection (replaces mean+Linear)
    use_enhanced_spatial_proj: bool = False
    enhanced_spatial_proj_hidden_dim: int = 512
    # [SPATIAL_DIRECT_BYPASS] Direct LangAttnPool output → action head (bypasses Mamba dilution)
    use_spatial_direct_bypass: bool = False
    # [SPATIAL_PERSTEP_COND] Per-step spatial re-injection into decoded_actions (after Mamba, before action head)
    use_spatial_perstep_cond: bool = False
    # [DIRECT_REGRESSION] Bypass flow matching: direct action prediction from pre_action_feat (debugging/ablation)
    use_direct_regression: bool = False
    # [DEEP_ACTION_HEAD] Replace action_pred_direct Linear(512,7) → MLP(512,256,7)
    use_deep_action_head: bool = False
    encoder: MambaEncoderConfig = field(default_factory=MambaEncoderConfig)


@dataclass
class ActionFlowMatchingConfig:
    """Model configuration."""
    _target_: str = "MambaVLA.ActionFLowMatching"
    ln: bool = False
    device: str = DEVICE
    backbones: BackboneConfig = field(default_factory=BackboneConfig)


@dataclass
class DINOv2ObsEncoderConfig:
    """DINOv2 observation encoder configuration (DINOv2 + Language-guided Attention)."""
    _target_: str = "MambaVLA.DINOv2MultiImageEncoder"
    vision_dim: int = LATENT_DIM
    lang_dim: int = LANG_EMB_DIM
    freeze_backbone: bool = True
    camera_names: Optional[List[str]] = None  # None -> ["agentview", "eye_in_hand"]


@dataclass
class ObsEncoderConfig:
    """Observation encoder configuration."""
    _target_: str = "MambaVLA.MultiImageObsEncoder"
    shape_meta: Dict = field(default_factory=lambda: {
        'obs': {
            'agentview_image': {'shape': [3, 128, 128], 'type': 'rgb'},
            'eye_in_hand_image': {'shape': [3, 128, 128], 'type': 'rgb'}
        }
    })
    rgb_model: Dict = field(default_factory=lambda: {
        '_target_': 'MambaVLA.ResNetEncoder',
        'latent_dim': 256,
        'pretrained': True,
        'freeze_backbone': False,
        'use_mlp': True
    })
    resize_shape: Optional[Tuple[int, int]] = None
    random_crop: bool = False
    use_group_norm: bool = True
    share_rgb_model: bool = False
    imagenet_norm: bool = True


@dataclass
class LanguageEncoderConfig:
    """Language encoder configuration."""
    _target_: str = "MambaVLA.LangClip"
    # model_name: str = "ViT-B/32"


@dataclass
class ModelConfig:
    """Model configuration."""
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
    """Data loading configuration."""
    train_batch_size: int = 256
    val_batch_size: int = 256
    num_workers: int = 0


@dataclass
class TrainingConfig:
    """Training process configuration."""
    epoch: int = 50
    perception_seq_len: int = perception_seq_len
    eval_every_n_epochs: int = 5
    save_every_n_epochs: int = 10


@dataclass
class DataScalingConfig:
    """Data scaling configuration."""
    scale_data: bool = True
    scaling_type: str = "minmax"


@dataclass
class EMAConfig:
    """Exponential Moving Average configuration."""
    decay_ema: float = 0.995
    if_use_ema: bool = True


@dataclass
class TrainerConfig:
    """Trainer configuration."""
    _target_: str = "MambaVLA.Trainer"
    device: str = DEVICE
    
    # Sub-configurations
    data_loading: DataLoadingConfig = field(default_factory=DataLoadingConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    data_scaling: DataScalingConfig = field(default_factory=DataScalingConfig)
    ema: EMAConfig = field(default_factory=EMAConfig)
    
    @property
    def train_batch_size(self) -> int:
        return self.data_loading.train_batch_size
    
    @property
    def val_batch_size(self) -> int:
        return self.data_loading.val_batch_size
    
    @property
    def num_workers(self) -> int:
        return self.data_loading.num_workers
    
    @property
    def epoch(self) -> int:
        return self.training.epoch
    
    @property
    def perception_seq_len(self) -> int:
        return self.training.perception_seq_len
    
    @property
    def eval_every_n_epochs(self) -> int:
        return self.training.eval_every_n_epochs
    
    @property
    def save_every_n_epochs(self) -> int:
        return self.training.save_every_n_epochs
    
    @property
    def scale_data(self) -> bool:
        return self.data_scaling.scale_data
    
    @property
    def scaling_type(self) -> str:
        return self.data_scaling.scaling_type
    
    @property
    def decay_ema(self) -> float:
        return self.ema.decay_ema
    
    @property
    def if_use_ema(self) -> bool:
        return self.ema.if_use_ema




@dataclass
class DatasetConfig:
    """Dataset configuration."""
    _target_: str = "MambaVLA.benchmark.libero.libero_dataset.LiberoDataset"
    # Note: benchmark_type is not passed to LiberoDataset, it's extracted from data_directory
    benchmark_type: str = "libero_object"  # Used for path construction
    demos_per_task: int = 50
    dataset_path: str = "/home/HDD/LIBERO/libero/datasets/"
    perception_seq_len: int = perception_seq_len
    action_seq_len: int = action_seq_len
    multistep: int = 10

    goal_conditioned: bool = True
    use_pos_emb: bool = True
    num_sampling_steps: int = 4
    if_use_ema: bool = True
    obs_tokens: int = 2
    obs_dim: int = 9
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    max_len_data: int = 520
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
    """Simulation configuration."""
    _target_: str = "MambaVLA.benchmark.libero.libero_sim.LiberoSim"
    rollouts: int = 50
    max_step_per_episode: int = 600
    benchmark_type: str = DatasetConfig.benchmark_type
    use_eye_in_hand: bool = False
    seed: int = 0
    device: str = DEVICE
    render_image: bool = False
    n_cores: int = 2
    use_multiprocessing: bool = False
    save_video: bool = True
    save_video_dir: str = '/home/HDD/jpjang_HDD/eval_videos/'

@dataclass
class MainConfig:
    """Main configuration class that contains all other configurations."""
    # Basic settings
    model_name: str = "mamba"
    group: str = "MambaVLA"
    seed: int = 0
    
    # Wandb configuration
    wandb: WandbConfig = field(default_factory=WandbConfig)
    
    # Dataset configuration
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    
    # Model configuration
    model_cfg: ModelConfig = field(default_factory=ModelConfig)
    
    # Trainer configuration
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    
    # Simulation configuration
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    
    # Training parameters
    train_batch_size: int = 256
    val_batch_size: int = 256
    num_workers: int = 0
    device: str = DEVICE
    epoch: int = 50
    eval_every_n_epochs: int = 10
    scale_data: bool = True
    scaling_type: str = "minmax"
    
    # Environment parameters
    obs_dim: int = 9
    action_dim: int = ACTION_DIM
    state_dim: int = STATE_DIM
    max_len_data: int = 347
    
    # Observations
    consider_robot_states: bool = consider_robot_states
    camera_names: List[str] = field(default_factory=lambda: CAMERA_NAMES)
    shape_meta: ShapeMetaConfig = field(default_factory=ShapeMetaConfig)
    
    # Model parameters
    chunck_size: int = 5
    perception_seq_len: int = perception_seq_len
    action_seq_len: int = action_seq_len
    multistep: int = 10

    goal_conditioned: bool = True
    use_pos_emb: bool = True
    num_sampling_steps: int = 4
    if_use_ema: bool = True
    obs_tokens: int = 2
    
    # Architecture parameters
    len_embd: int = len_embd
    lang_emb_dim: int = LANG_EMB_DIM
    latent_dim: int = LATENT_DIM

    n_heads: int = 4
    mamba_encoder_cfg: Dict[str, Any] = field(default_factory=lambda: {
        "layer": "Mamba1",
        "d_state": 64,
        "d_conv": 5,
        "expand": 2
    })
    mamba_n_layer_encoder: int = 5


def create_config() -> MainConfig:
    """Create and return the main configuration."""
    return MainConfig()


def create_libero_object_config() -> MainConfig:
    """Create configuration for libero_object task suite."""
    config = MainConfig()
    config.dataset.benchmark_type = "libero_object"
    config.dataset.dataset_path = "/home/HDD/LIBERO/libero/datasets/libero_object"
    return config


def create_libero_spatial_config() -> MainConfig:
    """Create configuration for libero_spatial task suite."""
    config = MainConfig()
    config.dataset.benchmark_type = "libero_spatial"
    config.dataset.dataset_path = "/home/HDD/LIBERO/libero/datasets/libero_spatial"
    return config


def create_libero_goal_config() -> MainConfig:
    """Create configuration for libero_goal task suite."""
    config = MainConfig()
    config.dataset.benchmark_type = "libero_goal"
    config.dataset.dataset_path = "/home/HDD/LIBERO/libero/datasets/libero_goal"
    return config

def create_libero_90_config() -> MainConfig:
    """Create configuration for libero_90 task suite."""
    config = MainConfig()
    config.dataset.benchmark_type = "libero_90"
    config.dataset.dataset_path = "/home/HDD/LIBERO/libero/datasets/libero_90"
    return config

def create_libero_10_config() -> MainConfig:
    """Create configuration for libero_10 task suite."""
    config = MainConfig()
    config.dataset.benchmark_type = "libero_10"
    config.dataset.dataset_path = "/home/HDD/LIBERO/libero/datasets/libero_10"
    return config


# [SPATIAL_FILM] Helper functions for Spatial Token Separation + SpatialFiLM

def _enable_spatial_film(
    config: "MainConfig",
    spatial_film_dim: int = 256,
) -> None:
    """Enable SpatialBypass + SpatialFiLM. Modifies config in-place."""
    backbone_cfg = config.model_cfg.model.backbones
    backbone_cfg.use_spatial_film = True
    backbone_cfg.spatial_film_dim = spatial_film_dim
    backbone_cfg.obs_tok_len = 2   # only global tokens are in the sequence
    backbone_cfg.num_global_tokens = 2
    backbone_cfg.num_spatial_tokens = 2


def _disable_spatial_film(config: "MainConfig") -> None:
    """[BASELINE] Disable SpatialFiLM for a clean ResNet18+GAP baseline (C0).

    The dataclass default is use_spatial_film=True, which makes the policy
    split the token sequence into global/spatial parts. The plain encoder
    produces only camera global tokens, so the spatial split is empty and the
    FiLM conditioning degenerates (base success collapses to 0). This restores
    the original behaviour: no split, all obs tokens go to the Mamba sequence.
    """
    backbone_cfg = config.model_cfg.model.backbones
    n_cams = len(config.camera_names)
    n_tok = n_cams + (1 if config.consider_robot_states else 0)
    backbone_cfg.use_spatial_film = False
    backbone_cfg.obs_tok_len = n_tok
    backbone_cfg.num_global_tokens = n_tok
    backbone_cfg.num_spatial_tokens = 0


# [SPATIAL_FILM_2D] Helper function for 2D FiLM before GAP

def _enable_spatial_film_2d(
    config: "MainConfig",
) -> None:
    """Enable SpatialFiLM2D conditioning before GAP. Modifies config in-place."""
    backbone_cfg = config.model_cfg.model.backbones
    backbone_cfg.use_spatial_film_2d = True


# [LANG_ATTN_POOL] Helper function for Language-Guided Attention Pooling

def _enable_lang_attn_pool(config: "MainConfig") -> None:
    """Enable Language-Guided Attention Pooling for DINOv2 spatial path. Modifies config in-place."""
    config.model_cfg.model.backbones.use_lang_attn_pool = True


# [SPATIAL_SKIP] Helper function for Spatial→Action Skip Connection

def _enable_spatial_skip(config: "MainConfig") -> None:
    """Enable Spatial→Action Skip Connection. Modifies config in-place."""
    config.model_cfg.model.backbones.use_spatial_skip = True


# [SPATIAL_SCALE] Helper function for learnable spatial scale

def _enable_spatial_scale(config: "MainConfig") -> None:
    """Enable learnable spatial scale factor for FiLM conditioning. Modifies config in-place."""
    config.model_cfg.model.backbones.use_spatial_scale = True


# [ENHANCED_SPATIAL_PROJ] Helper function for language-guided spatial projection

def _enable_enhanced_spatial_proj(
    config: "MainConfig",
    hidden_dim: int = 512,
) -> None:
    """Enable LanguageGuidedSpatialProj (concat + lang-gate + MLP). Modifies config in-place."""
    config.model_cfg.model.backbones.use_enhanced_spatial_proj = True
    config.model_cfg.model.backbones.enhanced_spatial_proj_hidden_dim = hidden_dim


# [SPATIAL_DIRECT_BYPASS] Helper function

def _enable_spatial_direct_bypass(config: "MainConfig") -> None:
    """Enable Spatial Direct Bypass (LangAttnPool output → action head). Modifies config in-place."""
    config.model_cfg.model.backbones.use_spatial_direct_bypass = True


# [SPATIAL_PERSTEP_COND] Helper function

def _enable_spatial_perstep_cond(config: "MainConfig") -> None:
    """Enable per-step spatial conditioning (additive injection into decoded_actions after Mamba). Modifies config in-place."""
    config.model_cfg.model.backbones.use_spatial_perstep_cond = True


# [DIRECT_REGRESSION] Helper function

def _enable_direct_regression(config: "MainConfig") -> None:
    """Enable direct regression head (bypasses flow matching denoising; for debugging/ablation). Modifies config in-place."""
    config.model_cfg.model.backbones.use_direct_regression = True


# [DEEP_ACTION_HEAD] Helper function

def _enable_deep_action_head(config: "MainConfig") -> None:
    """Replace action_pred_direct Linear(512,7) → MLP(512,256,7). Modifies config in-place."""
    config.model_cfg.model.backbones.use_deep_action_head = True


def create_libero_object_config_with_spatial_film() -> "MainConfig":
    """Create libero_object config with SpatialFiLM enabled."""
    config = create_libero_object_config()
    _enable_spatial_film(config)
    return config


def create_libero_spatial_config_with_spatial_film() -> "MainConfig":
    """Create libero_spatial config with SpatialFiLM enabled."""
    config = create_libero_spatial_config()
    _enable_spatial_film(config)
    return config


def create_libero_goal_config_with_spatial_film() -> "MainConfig":
    """Create libero_goal config with SpatialFiLM enabled."""
    config = create_libero_goal_config()
    _enable_spatial_film(config)
    return config


def create_libero_90_config_with_spatial_film() -> "MainConfig":
    """Create libero_90 config with SpatialFiLM enabled."""
    config = create_libero_90_config()
    _enable_spatial_film(config)
    return config


def create_libero_10_config_with_spatial_film() -> "MainConfig":
    """Create libero_10 config with SpatialFiLM enabled."""
    config = create_libero_10_config()
    _enable_spatial_film(config)
    return config