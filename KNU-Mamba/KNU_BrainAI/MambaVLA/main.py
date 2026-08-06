"""Shared utilities for all main scripts."""

import os
import pickle
import random
import logging
import wandb
from typing import Any, Optional
from tqdm import tqdm
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, default_collate
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import multiprocessing as mp

from MambaVLA.utils.scaler import Scaler, ActionScaler, MinMaxScaler
from MambaVLA.utils.ema import ExponentialMovingAverage

# Set multiprocessing start method to 'spawn' to avoid CUDA issues
try:
    mp.set_start_method('spawn', force=True)
except RuntimeError:
    # Already set, ignore
    pass

log = logging.getLogger(__name__)


class Trainer:
    """Basic train/test class to be inherited."""

    def __init__(
            self,
            training_dataset: Any,
            validation_dataset: Any,
            training_batch_size: int = 512,
            validation_batch_size: int = 512,
            dataloader_workers: int = 8,
            device: str = 'cpu',
            total_epochs: int = 100,
            enable_data_scaling: bool = True,
            data_scaler_type: str = "minmax",
            evaluation_frequency: int = 50,
            observation_sequence_length: int = 1,
            ema_decay_rate: float = 0.999,
            enable_ema: bool = False,
            checkpoint_frequency: int = 10
    ):
        """Initialize."""
        
        # Dataset and data loading configuration
        self.trainset = training_dataset
        self.valset = validation_dataset
        self.train_batch_size = training_batch_size
        self.val_batch_size = validation_batch_size
        self.num_workers = dataloader_workers
        
        # Training configuration
        self.epoch = total_epochs
        self.perception_seq_len = observation_sequence_length
        self.eval_every_n_epochs = evaluation_frequency
        self.save_every_n_epochs = checkpoint_frequency
        
        # Device and environment configuration
        self.device = device
        self.working_dir = os.getcwd()
        
        # Data scaling configuration
        self.scale_data = enable_data_scaling
        self.scaling_type = data_scaler_type
        
        # EMA configuration
        self.decay_ema = ema_decay_rate
        self.if_use_ema = enable_ema
        
        # Initialize data loaders
        self._setup_data_loaders()

        # Initialize scaler
        self._setup_scaler()

        # [SPATIAL_DIAG] global step counter for periodic logging
        self._global_step = 0

        log.info("Number of training samples: {}".format(len(self.trainset)))

    def _setup_data_loaders(self):
        """Setup training and validation data loaders."""
        self.train_dataloader = DataLoader(
            self.trainset,
            batch_size=self.train_batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
            persistent_workers=True if self.num_workers > 0 else False,
            prefetch_factor=4 if self.num_workers > 0 else None
        )

        # self.test_dataloader = DataLoader(
        #     self.valset,
        #     batch_size=self.val_batch_size,
        #     shuffle=False,
        #     num_workers=0,
        #     pin_memory=True,
        #     drop_last=False
        # )

    def _setup_scaler(self):
        """Setup data scaler based on configuration."""
        if self.scaling_type == 'minmax':
            self.scaler = MinMaxScaler(self.trainset.get_all_actions(), self.scale_data, self.device)
        else:
            self.scaler = ActionScaler(self.trainset.get_all_actions(), self.scale_data, self.device)

    def main(self, model):
        """Run main training/testing pipeline."""
        self._setup_training_components(model)
        self._run_training_loop(model)
        self._finalize_training(model)

    def _setup_training_components(self, model):
        """Setup scaler, EMA, and optimizer for training."""
        # assign scaler to model calss
        model.set_scaler(self.scaler)

        if self.if_use_ema:
            self.ema_helper = ExponentialMovingAverage(model.parameters(), self.decay_ema, self.device)

        # define optimizer
        if model.use_lr_scheduler:
            self.optimizer, self.scheduler = model.configure_optimizers()
        else:
            self.optimizer = model.configure_optimizers()

    def _run_training_loop(self, model):
        """Execute the main training loop over all epochs."""
        for num_epoch in tqdm(range(self.epoch), desc="Epochs", dynamic_ncols=True):
            epoch_loss = self._train_single_epoch(model, num_epoch)
            self._log_epoch_results(num_epoch, epoch_loss)
            self._save_checkpoint_if_needed(model, num_epoch)

    def _train_single_epoch(self, model, num_epoch):
        """Train for a single epoch and return the average loss."""
        epoch_loss = torch.tensor(0.0).to(self.device)

        for data in tqdm(self.train_dataloader, desc="Batches", leave=False, dynamic_ncols=True):
            obs_dict, action, mask = data
            obs_dict, action = self._prepare_batch_data(obs_dict, action)
            batch_loss = self.train_one_step(model, obs_dict, action)
            epoch_loss += batch_loss

        return epoch_loss / len(self.train_dataloader)

    def _prepare_batch_data(self, obs_dict, action):
        """Prepare observation and action data for training."""
        # put data on cuda
        for camera in obs_dict.keys():
            if camera == 'lang':
                continue
            
            obs_dict[camera] = obs_dict[camera].to(self.device)

            if 'rgb' not in camera and 'image' not in camera:
                continue
            obs_dict[camera] = obs_dict[camera][:, :self.perception_seq_len].contiguous()

        action = self.scaler.scale_output(action)
        action = action[:, self.perception_seq_len - 1:, :].contiguous()

        return obs_dict, action

    def _log_epoch_results(self, num_epoch, epoch_loss):
        """Log epoch results to wandb and console."""
        wandb.log({"train_loss": epoch_loss.item()})
        log.info("Epoch {}: Mean train loss is {}".format(num_epoch, epoch_loss.item()))

    def _save_checkpoint_if_needed(self, model, num_epoch):
        """Save model checkpoint if it's time to do so."""
        if (num_epoch + 1) % self.save_every_n_epochs == 0:
            try:
                model.store_model_weights(self.working_dir, sv_name=f"epoch_{num_epoch + 1:05d}")
            except Exception as e:
                log.warning(f"Failed to save checkpoint at epoch {num_epoch + 1}: {e}")

    def _finalize_training(self, model):
        """Finalize training by applying EMA and saving final model."""
        log.info("training done")

        if self.if_use_ema:
            self.ema_helper.store(model.parameters())
            self.ema_helper.copy_to(model.parameters())

        model.store_model_weights(model.working_dir, sv_name='final_model')
        # or send weight out of the class

    def train_one_step(self, model, obs_dict, action):
        """Run a single training step."""
        model.train()

        loss = model(obs_dict, action)

        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        if model.use_lr_scheduler:
            self.scheduler.step()

        if self.if_use_ema:
            self.ema_helper.update(model.parameters())

        # [SPATIAL_DIAG] 100 step마다 spatial conditioning 상태를 W&B에 로깅
        self._global_step += 1
        if self._global_step % 100 == 0:
            self._log_spatial_diagnostics(model)

        return loss

    def _log_spatial_diagnostics(self, model):
        """Log spatial FiLM diagnostics to W&B. No-op if spatial_film is not enabled."""
        # MambaVLA → ActionFlowMatching → MambaVLAPolicy
        policy = model.model.model
        if not getattr(policy, 'use_spatial_film', False):
            return

        stats = {}

        # spatial_cond 분포: std가 0에 가까우면 collapse, 0.1 이상이면 정상
        if hasattr(policy, '_last_spatial_cond'):
            cond = policy._last_spatial_cond
            stats['spatial/cond_std'] = cond.std(dim=0).mean().item()

        # scale weight norm: 단조 증가해야 정상
        stats['spatial/state_film_scale_norm'] = (
            policy.spatial_state_film.scale.weight.norm().item()
        )

        # spatial_proj gradient norm: 0이면 dead
        proj_weight = policy.spatial_proj[0].weight
        if proj_weight.grad is not None:
            stats['spatial/proj_grad_norm'] = proj_weight.grad.norm().item()
        else:
            stats['spatial/proj_grad_norm'] = 0.0

        wandb.log(stats, step=self._global_step)

    @torch.no_grad()
    def evaluate_nsteps(self, model, criterion, loader, step_id, val_iters,
                        split='val'):
        """Run a given number of evaluation steps."""
        return None


# ---------------------------------------------------------------------------
# [SPATIAL_EQUIV] EquivTrainer
# ---------------------------------------------------------------------------

class EquivTrainer(Trainer):
    """
    Trainer + Spatial Equivariance Loss.

    기존 main loss에 equivariance auxiliary loss를 추가:
        L_equiv = relu(-cosine_similarity(delta_action_pos, delta_object)).mean()

    lambda warmup:
        λ(epoch) = min(equiv_lambda_max, epoch/equiv_warmup × equiv_lambda_max)

    배치의 has_equiv=True인 샘플에만 equiv loss 적용 (GPU 절약).
    """

    def __init__(
        self,
        *args,
        equiv_lambda_max: float = 0.5,
        equiv_warmup: int = 20,
        equiv_on_action: bool = False,
        equiv_action_weight: float = 1.0,
        equiv_margin: float = 0.0,
        **kwargs,
    ):
        """
        Args:
            equiv_lambda_max:    equivariance loss 최대 가중치.
            equiv_warmup:        lambda가 equiv_lambda_max에 도달하는 epoch 수.
            equiv_on_action:     최종 action output에 별도 equiv loss 적용.
            equiv_action_weight: equiv_on_action loss의 독립 가중치.
            equiv_margin:        cos_sim margin (0.0 = 기존 동작; >0 → cos_sim < margin 구간을 dead zone에서 제거).
        """
        super().__init__(*args, **kwargs)
        self.equiv_lambda_max = equiv_lambda_max
        self.equiv_warmup = equiv_warmup
        self.equiv_on_action = equiv_on_action
        self.equiv_action_weight = equiv_action_weight
        self.equiv_margin = equiv_margin
        self._current_epoch = 0
        log.info(
            "[EquivTrainer] equiv_lambda_max=%.3f, equiv_warmup=%d, "
            "equiv_on_action=%s, equiv_action_weight=%.3f, equiv_margin=%.3f",
            equiv_lambda_max, equiv_warmup, equiv_on_action, equiv_action_weight,
            equiv_margin,
        )

    def _get_equiv_lambda(self, epoch: int) -> float:
        """Warmup schedule: linearly ramp up to equiv_lambda_max."""
        if self.equiv_warmup <= 0:
            return self.equiv_lambda_max
        return min(self.equiv_lambda_max, (epoch / self.equiv_warmup) * self.equiv_lambda_max)

    # ------------------------------------------------------------------
    # Override training loop to pass epoch number
    # ------------------------------------------------------------------

    def _run_training_loop(self, model):
        for num_epoch in tqdm(range(self.epoch), desc="Epochs", dynamic_ncols=True):
            self._current_epoch = num_epoch
            epoch_loss = self._train_single_epoch(model, num_epoch)
            self._log_epoch_results(num_epoch, epoch_loss)
            self._save_checkpoint_if_needed(model, num_epoch)

    def _train_single_epoch(self, model, num_epoch):
        """
        데이터로더가 LiberoEquivDataset일 때는 6-tuple을 반환함.
        has_equiv 마스크 기반으로 equivariance loss를 조건부 적용.
        """
        epoch_loss = torch.tensor(0.0).to(self.device)

        for data in tqdm(self.train_dataloader, desc="Batches", leave=False, dynamic_ncols=True):
            if len(data) == 6:
                # LiberoEquivDataset
                obs_dict, action, mask, obs_dict_pert, delta_object, has_equiv = data
            else:
                # 일반 LiberoDataset (equiv 없음)
                obs_dict, action, mask = data
                obs_dict_pert, delta_object, has_equiv = None, None, None

            obs_dict, action = self._prepare_batch_data(obs_dict, action)

            if obs_dict_pert is not None:
                obs_dict_pert, _ = self._prepare_batch_data(obs_dict_pert, action)
                delta_object = delta_object.to(self.device)
                has_equiv = has_equiv.to(self.device)

            batch_loss = self.train_one_step(
                model, obs_dict, action,
                obs_dict_pert=obs_dict_pert,
                delta_object=delta_object,
                has_equiv=has_equiv,
                epoch=num_epoch,
            )
            epoch_loss += batch_loss

        return epoch_loss / len(self.train_dataloader)

    def train_one_step(
        self,
        model,
        obs_dict,
        action,
        obs_dict_pert=None,
        delta_object=None,
        has_equiv=None,
        epoch: int = 0,
    ):
        """
        Single training step with optional equivariance loss.

        Args:
            obs_dict:      원본 관찰 (메인 loss용)
            action:        ground-truth action (메인 loss용)
            obs_dict_pert: 섭동 관찰 (equiv loss용, None이면 skip)
            delta_object:  물체 이동 벡터 (B, 3) world coordinate
            has_equiv:     bool tensor (B,) — True인 샘플만 equiv loss 적용
            epoch:         현재 epoch (lambda warmup 계산용)
        """
        model.train()

        # ── Equivariance loss ─────────────────────────────────────────
        loss_equiv = torch.tensor(0.0, device=self.device)
        equiv_lambda = self._get_equiv_lambda(epoch)
        # [EQUIV_MARGIN] cos_sim 통계는 valid pair가 있을 때만 채워짐 (없으면 logging skip)
        cos_sim_stats = None

        # obs_dict는 _input_embeddings에서 in-place 변형되므로
        # main loss forward 전에 미리 valid subset을 슬라이싱해 보존
        obs_orig_valid = obs_pert_valid = delta_obj_valid = None
        if (
            equiv_lambda > 0.0
            and obs_dict_pert is not None
            and has_equiv is not None
            and has_equiv.any()
        ):
            valid_idx = has_equiv.nonzero(as_tuple=True)[0]

            # 유효 샘플만 선택 (불필요한 forward 방지)
            obs_orig_valid = {k: v[valid_idx] for k, v in obs_dict.items()}
            obs_pert_valid = {k: v[valid_idx] for k, v in obs_dict_pert.items()}
            delta_obj_valid = delta_object[valid_idx]  # (n_valid, 3)

        # ── 메인 loss ────────────────────────────────────────────────
        # NOTE: model() calls _input_embeddings which mutates obs_dict in-place
        loss_main = model(obs_dict, action)

        if obs_orig_valid is not None:
            # 두 번 forward_predict (gradient 보존)
            pred_orig = model.forward_predict(obs_orig_valid)   # (n_valid, action_seq_len, 7)
            pred_pert = model.forward_predict(obs_pert_valid)   # (n_valid, action_seq_len, 7)

            # action_seq_len 차원 평균 후 position component만 사용
            delta_action = pred_pert - pred_orig                          # (n_valid, action_seq_len, 7)
            delta_action_pos = delta_action.mean(dim=1)[:, :3]           # (n_valid, 3)

            # Variant A: 방향만 강제 (soft equivariance, with optional margin)
            # equiv_margin=0.0 → F.relu(-cos_sim)        (기존 동작; cos_sim>0 dead zone)
            # equiv_margin>0   → F.relu(margin-cos_sim)  (cos_sim이 margin 이상이어야 loss=0)
            cos_sim = F.cosine_similarity(delta_action_pos, delta_obj_valid, dim=-1)  # (n_valid,)
            loss_equiv = F.relu(self.equiv_margin - cos_sim).mean()
            cos_sim_stats = (
                cos_sim.mean().item(),
                cos_sim.min().item(),
                cos_sim.max().item(),
            )

            # TODO: magnitude constraint (2단계 — 1단계 결과 확인 후 구현)
            # delta_action_norm = delta_action_pos.norm(dim=-1)
            # delta_obj_norm    = delta_obj_valid.norm(dim=-1)
            # ratio = delta_action_norm / (delta_obj_norm + 1e-6)
            # loss_mag = F.relu(min_ratio - ratio).mean()

        # ── [EQUIV_ON_ACTION] Action-output equiv loss ─────────────────
        # forward_predict를 한 번 더 호출하지 않고 위에서 구한 pred_orig/pred_pert를 재사용.
        # obs_orig_valid가 None이면 이미 equiv 조건 미충족이므로 skip.
        loss_equiv_action = torch.tensor(0.0, device=self.device)
        if self.equiv_on_action and obs_orig_valid is not None:
            # pred_orig, pred_pert: (n_valid, action_seq_len, 7) — 위에서 계산됨
            delta_act_pos = (pred_pert - pred_orig).mean(dim=1)[:, :3]  # (n_valid, 3)
            cos_sim_act = F.cosine_similarity(delta_act_pos, delta_obj_valid, dim=-1)
            loss_equiv_action = F.relu(-cos_sim_act).mean()

        # ── Total loss ────────────────────────────────────────────────
        loss = (loss_main
                + equiv_lambda * loss_equiv
                + self.equiv_action_weight * loss_equiv_action)

        # ── Backprop ──────────────────────────────────────────────────
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()

        if model.use_lr_scheduler:
            self.scheduler.step()

        if self.if_use_ema:
            self.ema_helper.update(model.parameters())

        # ── Logging ───────────────────────────────────────────────────
        self._global_step += 1
        if self._global_step % 100 == 0:
            self._log_spatial_diagnostics(model)
            log_dict = {
                "train/loss_main":         loss_main.item(),
                "train/loss_equiv":        loss_equiv.item() if isinstance(loss_equiv, torch.Tensor) else 0.0,
                "train/loss_equiv_action": loss_equiv_action.item(),
                "train/equiv_lambda":      equiv_lambda,
                "train/equiv_margin":      self.equiv_margin,
            }
            # [EQUIV_MARGIN] cos_sim 분포 — margin 효과 모니터링용 (valid pair가 없으면 skip)
            if cos_sim_stats is not None:
                log_dict["equiv/cos_sim_mean"] = cos_sim_stats[0]
                log_dict["equiv/cos_sim_min"]  = cos_sim_stats[1]
                log_dict["equiv/cos_sim_max"]  = cos_sim_stats[2]
            wandb.log(log_dict, step=self._global_step)

        return loss

