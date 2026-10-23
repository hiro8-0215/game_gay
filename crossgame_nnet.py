"""Shared fixed-capacity residual network for Connect Four and Hex."""

from __future__ import annotations

import os

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from tqdm import tqdm

import crossgame_config as config
from NeuralNet import NeuralNet
from experiment_utils import capture_rng_state, restore_rng_state
from checkpoint_io import durable_torch_save, restart_load_path


cudnn.benchmark = False
cudnn.deterministic = True


class ResNetBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)

    def forward(self, inputs):
        residual = inputs
        outputs = F.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return F.relu(outputs + residual)


class CrossGameResNet(nn.Module):
    """Same trunk and value head dimensions as Othello fixed-v4.

    Hex emits one policy logit per cell.  Connect Four has one action per
    column, so its spatial policy map is mean-pooled vertically.  The mapping
    is parameter-free; the trainable trunk and policy convolution remain the
    same size in both games.
    """

    def __init__(self, game):
        super().__init__()
        self.board_rows, self.board_cols = game.getBoardSize()
        self.game_kind = config.GAME
        channels = config.MODEL_CHANNELS
        self.conv1 = nn.Conv2d(1, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.res_blocks = nn.ModuleList(
            [ResNetBlock(channels) for _ in range(config.RESIDUAL_BLOCKS)]
        )
        self.policy_board = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.value_fc1 = nn.Linear(channels, config.VALUE_HEAD_HIDDEN)
        self.value_fc2 = nn.Linear(config.VALUE_HEAD_HIDDEN, 1)

    def forward(self, board):
        features = board.view(-1, 1, self.board_rows, self.board_cols)
        features = F.relu(self.bn1(self.conv1(features)))
        for block in self.res_blocks:
            features = block(features)

        spatial_logits = self.policy_board(features)
        if self.game_kind == "connect4":
            policy_logits = spatial_logits.mean(dim=2).squeeze(1)
        else:
            policy_logits = spatial_logits.flatten(start_dim=1)

        pooled = F.adaptive_avg_pool2d(features, output_size=1).flatten(start_dim=1)
        value = F.relu(self.value_fc1(pooled))
        value = torch.tanh(self.value_fc2(value))
        return F.log_softmax(policy_logits, dim=1), value


class NNetWrapper(NeuralNet):
    def __init__(self, game):
        self.game = game
        self.board_rows, self.board_cols = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.nnet = CrossGameResNet(game).to(self.device)
        self.optimizer = optim.SGD(
            self.nnet.parameters(),
            lr=config.LEARNING_RATE,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=config.LR_MILESTONE_UPDATES,
            gamma=config.LR_GAMMA,
        )
        self.scaler = torch.amp.GradScaler(
            "cuda", enabled=self.device.type == "cuda"
        )
        board_maps, policy_maps = self._symmetry_maps()
        self._board_source_indices = torch.as_tensor(
            np.stack(board_maps), dtype=torch.long, device=self.device
        )
        self._policy_source_indices = torch.as_tensor(
            np.stack(policy_maps), dtype=torch.long, device=self.device
        )

    def _symmetry_maps(self):
        board_indices = np.arange(
            self.board_rows * self.board_cols, dtype=np.int64
        ).reshape(self.board_rows, self.board_cols)
        policy_indices = np.arange(self.action_size, dtype=np.int64)
        if config.GAME == "connect4":
            return (
                [
                    board_indices.reshape(-1),
                    board_indices[:, ::-1].reshape(-1),
                ],
                [policy_indices, policy_indices[::-1]],
            )
        return (
            [
                board_indices.reshape(-1),
                board_indices[::-1, ::-1].reshape(-1),
            ],
            [
                policy_indices,
                policy_indices.reshape(self.board_rows, self.board_cols)[::-1, ::-1].reshape(-1),
            ],
        )

    @staticmethod
    def _storage_for_training(examples):
        if hasattr(examples, "storage_arrays") and hasattr(examples, "physical_indices"):
            return examples.storage_arrays(), examples.physical_indices, len(examples)
        if not examples:
            raise ValueError("Cannot train without replay examples")
        boards, policies, values = zip(*examples)
        arrays = (
            np.asarray(boards, dtype=np.float32),
            np.asarray(policies, dtype=np.float32),
            np.asarray(values, dtype=np.float32),
        )
        return arrays, lambda indices: np.asarray(indices, dtype=np.int64), len(examples)

    def _sample_device_batch(self, storage, physical_indices, replay_size):
        sample_ids = np.random.randint(replay_size, size=config.BATCH_SIZE)
        transform_ids = np.random.randint(
            len(self._board_source_indices), size=config.BATCH_SIZE
        )
        physical = physical_indices(sample_ids)
        physical_t = torch.as_tensor(physical, dtype=torch.long, device=self.device)
        transforms_t = torch.as_tensor(
            np.ascontiguousarray(transform_ids), dtype=torch.long, device=self.device
        )

        board_storage, policy_storage, value_storage = storage
        boards = torch.index_select(board_storage, 0, physical_t).flatten(start_dim=1)
        policies = torch.index_select(policy_storage, 0, physical_t)
        values = torch.index_select(value_storage, 0, physical_t)
        board_sources = torch.index_select(
            self._board_source_indices, 0, transforms_t
        )
        policy_sources = torch.index_select(
            self._policy_source_indices, 0, transforms_t
        )
        boards = torch.gather(boards, 1, board_sources).view(
            -1, self.board_rows, self.board_cols
        )
        policies = torch.gather(policies, 1, policy_sources)
        return boards, policies, values

    def train(self, examples):
        arrays, physical_indices, replay_size = self._storage_for_training(examples)
        snapshot_bytes = sum(array.nbytes for array in arrays)
        storage = tuple(
            torch.as_tensor(array, dtype=torch.float32, device=self.device)
            for array in arrays
        )
        self.nnet.train()
        progress = tqdm(total=config.TRAIN_STEPS, desc="Training Net")
        successful_updates = 0
        attempted_updates = 0
        amp_skipped_updates = 0
        loss_history = torch.empty(
            (config.TRAIN_STEPS, 3), dtype=torch.float32, device=self.device
        )
        while successful_updates < config.TRAIN_STEPS:
            attempted_updates += 1
            boards, target_policies, target_values = self._sample_device_batch(
                storage, physical_indices, replay_size
            )
            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=self.device.type == "cuda"):
                output_policies, output_values = self.nnet(boards)
                policy_loss = self.loss_pi(target_policies, output_policies)
                value_loss = self.loss_v(target_values, output_values)
                total_loss = policy_loss + value_loss
            scale_before = self.scaler.get_scale()
            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < scale_before:
                amp_skipped_updates += 1
                continue
            self.scheduler.step()
            loss_history[successful_updates] = torch.stack(
                (policy_loss.detach(), value_loss.detach(), total_loss.detach())
            )
            successful_updates += 1
            progress.update(1)

        losses = loss_history.cpu().numpy()
        average_policy = float(losses[:, 0].mean())
        average_value = float(losses[:, 1].mean())
        average_total = float(losses[:, 2].mean())
        progress.set_postfix(Loss_pi=f"{average_policy:.2e}", Loss_v=f"{average_value:.2e}")
        progress.close()
        return {
            "policy_loss": average_policy,
            "value_loss": average_value,
            "total_loss": average_total,
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "optimizer_updates": int(self.scheduler.last_epoch),
            "iteration_optimizer_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "amp_skipped_updates": amp_skipped_updates,
            "training_data_backend": "contiguous_replay_device_snapshot",
            "training_snapshot_bytes": int(snapshot_bytes),
        }

    def predict(self, board):
        board_t = torch.as_tensor(
            np.asarray(board, dtype=np.float32), device=self.device
        ).view(1, self.board_rows, self.board_cols)
        self.nnet.eval()
        with torch.inference_mode(), torch.amp.autocast(
            "cuda", enabled=self.device.type == "cuda"
        ):
            policy, value = self.nnet(board_t)
        return torch.exp(policy).cpu().numpy()[0], value.cpu().numpy()[0]

    @staticmethod
    def loss_pi(targets, outputs):
        return -torch.sum(targets * outputs) / targets.size(0)

    @staticmethod
    def loss_v(targets, outputs):
        return torch.sum((targets - outputs.view(-1)) ** 2) / targets.size(0)

    def save_checkpoint(
        self,
        folder="checkpoint",
        filename="checkpoint.pth.tar",
        iteration=None,
        *,
        training_state=True,
    ):
        os.makedirs(folder, exist_ok=True)
        filepath = os.path.join(folder, filename)
        checkpoint = {
            "state_dict": self.nnet.state_dict(),
            "iteration": iteration,
            "protocol": config.protocol_dict(),
            "checkpoint_role": (
                "restart" if training_state else "historical_evaluation"
            ),
        }
        if training_state:
            checkpoint.update({
                "opt_state": self.optimizer.state_dict(),
                "sch_state": self.scheduler.state_dict(),
                "scaler_state": self.scaler.state_dict(),
                "rng_state": capture_rng_state(),
            })
        durable_torch_save(
            checkpoint, filepath, keep_previous=filename == "best.pth.tar"
        )

    def load_checkpoint(
        self,
        folder="checkpoint",
        filename="checkpoint.pth.tar",
        *,
        load_training_state=True,
        restore_rng=True,
        validate_protocol=True,
    ):
        filepath = os.path.join(folder, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"No model in path {filepath}")
        load_path = restart_load_path(filepath)
        checkpoint = torch.load(load_path, map_location=self.device, weights_only=False)
        saved_protocol = checkpoint.get("protocol")
        if (
            validate_protocol
            and saved_protocol
            and saved_protocol != config.protocol_dict()
            and not config.ALLOW_CONFIG_MISMATCH
        ):
            raise ValueError("Checkpoint protocol does not match this cross-game protocol")
        self.nnet.load_state_dict(checkpoint["state_dict"])
        if load_training_state:
            if "opt_state" in checkpoint:
                self.optimizer.load_state_dict(checkpoint["opt_state"])
            if "sch_state" in checkpoint:
                self.scheduler.load_state_dict(checkpoint["sch_state"])
            if "scaler_state" in checkpoint:
                self.scaler.load_state_dict(checkpoint["scaler_state"])
        if restore_rng:
            restore_rng_state(checkpoint.get("rng_state"))
        return checkpoint
