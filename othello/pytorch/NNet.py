"""PyTorch wrapper for the fixed-protocol Othello network."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim
from tqdm import tqdm

import config
from NeuralNet import NeuralNet
from experiment_utils import capture_rng_state, restore_rng_state
from utils import dotdict
from .OthelloNNet import OthelloNNet


cudnn.benchmark = False
cudnn.deterministic = True

args = dotdict({
    "lr": config.LEARNING_RATE,
    "train_steps": config.TRAIN_STEPS,
    "batch_size": config.BATCH_SIZE,
    "cuda": torch.cuda.is_available(),
    "num_channels": config.MODEL_CHANNELS,
    "num_res_blocks": config.RESIDUAL_BLOCKS,
    "value_head_hidden": config.VALUE_HEAD_HIDDEN,
})


class NNetWrapper(NeuralNet):
    def __init__(self, game):
        self.game = game
        self.nnet = OthelloNNet(game, args)
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.device = torch.device("cuda" if args.cuda else "cpu")
        self.nnet.to(self.device)

        self.optimizer = optim.SGD(
            self.nnet.parameters(),
            lr=args.lr,
            momentum=config.MOMENTUM,
            weight_decay=config.WEIGHT_DECAY,
        )
        self.scheduler = optim.lr_scheduler.MultiStepLR(
            self.optimizer,
            milestones=config.LR_MILESTONE_UPDATES,
            gamma=config.LR_GAMMA,
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=args.cuda)
        source_cells = np.arange(self.board_x * self.board_y, dtype=np.int64).reshape(
            self.board_x, self.board_y
        )
        d4_source_indices = []
        for rotation in range(4):
            rotated = np.rot90(source_cells, rotation)
            for flip in (False, True):
                transformed = np.fliplr(rotated) if flip else rotated
                d4_source_indices.append(np.ascontiguousarray(transformed).reshape(-1))
        self._d4_source_indices = torch.as_tensor(
            np.stack(d4_source_indices), dtype=torch.long, device=self.device
        )

    def _augment_batch(self, boards, policies, rotations=None, flips=None):
        """Vectorized NumPy D4 transform retained for validation/CPU tooling."""
        augmented_boards = np.empty_like(boards)
        augmented_policies = np.empty_like(policies)
        policy_boards = policies[:, :-1].reshape(-1, self.board_x, self.board_y)
        if rotations is None:
            rotations = np.random.randint(0, 4, size=len(boards))
        if flips is None:
            flips = np.random.randint(0, 2, size=len(boards)).astype(bool)
        rotations = np.asarray(rotations, dtype=np.int64)
        flips = np.asarray(flips, dtype=bool)
        for rotation in range(4):
            for flip in (False, True):
                selected = np.flatnonzero((rotations == rotation) & (flips == flip))
                if not len(selected):
                    continue
                board_group = np.rot90(boards[selected], rotation, axes=(1, 2))
                policy_group = np.rot90(policy_boards[selected], rotation, axes=(1, 2))
                if flip:
                    board_group = np.flip(board_group, axis=2)
                    policy_group = np.flip(policy_group, axis=2)
                augmented_boards[selected] = board_group
                augmented_policies[selected, :-1] = policy_group.reshape(len(selected), -1)
        augmented_policies[:, -1] = policies[:, -1]
        return augmented_boards, augmented_policies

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
        sample_ids = np.random.randint(replay_size, size=args.batch_size)
        rotations = np.random.randint(0, 4, size=args.batch_size)
        flips = np.random.randint(0, 2, size=args.batch_size).astype(bool)
        physical = physical_indices(sample_ids)
        physical_t = torch.as_tensor(physical, dtype=torch.long, device=self.device)

        board_storage, policy_storage, value_storage = storage
        sampled_boards = torch.index_select(board_storage, 0, physical_t).flatten(start_dim=1)
        sampled_policies = torch.index_select(policy_storage, 0, physical_t)
        values_t = torch.index_select(value_storage, 0, physical_t)

        transform_ids = np.ascontiguousarray(rotations * 2 + flips.astype(np.int64))
        transform_ids_t = torch.as_tensor(transform_ids, dtype=torch.long, device=self.device)
        source_indices = torch.index_select(self._d4_source_indices, 0, transform_ids_t)
        boards_t = torch.gather(sampled_boards, 1, source_indices).view(
            -1, self.board_x, self.board_y
        )
        policy_board = torch.gather(sampled_policies[:, :-1], 1, source_indices)
        policies_t = torch.cat((policy_board, sampled_policies[:, -1:]), dim=1)
        return boards_t, policies_t, values_t

    def train(self, examples):
        arrays, physical_indices, replay_size = self._storage_for_training(examples)
        snapshot_bytes = sum(array.nbytes for array in arrays)
        storage = tuple(
            torch.as_tensor(array, dtype=torch.float32, device=self.device)
            for array in arrays
        )

        self.nnet.train()
        progress = tqdm(total=args.train_steps, desc="Training Net")
        successful_updates = 0
        attempted_updates = 0
        amp_skipped_updates = 0
        loss_history = torch.empty((args.train_steps, 3), dtype=torch.float32, device=self.device)
        while successful_updates < args.train_steps:
            attempted_updates += 1
            boards_t, policies_t, values_t = self._sample_device_batch(
                storage, physical_indices, replay_size
            )

            self.optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=args.cuda):
                out_pi, out_v = self.nnet(boards_t)
                loss_pi = self.loss_pi(policies_t, out_pi)
                loss_v = self.loss_v(values_t, out_v)
                total_loss = loss_pi + loss_v

            scale_before = self.scaler.get_scale()
            self.scaler.scale(total_loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
            if self.scaler.get_scale() < scale_before:
                amp_skipped_updates += 1
                continue
            self.scheduler.step()
            loss_history[successful_updates, 0] = loss_pi.detach()
            loss_history[successful_updates, 1] = loss_v.detach()
            loss_history[successful_updates, 2] = total_loss.detach()
            successful_updates += 1
            progress.update(1)

        loss_values = loss_history.cpu().numpy()
        policy_loss = sum(map(float, loss_values[:, 0])) / successful_updates
        value_loss = sum(map(float, loss_values[:, 1])) / successful_updates
        total_loss_average = sum(map(float, loss_values[:, 2])) / successful_updates
        progress.set_postfix(Loss_pi=f"{policy_loss:.2e}", Loss_v=f"{value_loss:.2e}")
        progress.close()

        return {
            "policy_loss": float(policy_loss),
            "value_loss": float(value_loss),
            "total_loss": float(total_loss_average),
            "learning_rate": float(self.optimizer.param_groups[0]["lr"]),
            "optimizer_updates": int(self.scheduler.last_epoch),
            "iteration_optimizer_updates": successful_updates,
            "attempted_updates": attempted_updates,
            "amp_skipped_updates": amp_skipped_updates,
            "training_data_backend": "contiguous_replay_device_snapshot",
            "training_snapshot_bytes": int(snapshot_bytes),
        }

    def predict(self, board):
        board_t = torch.as_tensor(np.asarray(board, dtype=np.float32), device=self.device)
        board_t = board_t.view(1, self.board_x, self.board_y)
        self.nnet.eval()
        with torch.inference_mode(), torch.amp.autocast("cuda", enabled=args.cuda):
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
        fd, temp_path = tempfile.mkstemp(prefix=filename, suffix=".tmp", dir=folder)
        os.close(fd)
        try:
            checkpoint = {
                "state_dict": self.nnet.state_dict(),
                "iteration": iteration,
                "protocol": config.protocol_dict(),
                "checkpoint_role": "restart" if training_state else "historical_evaluation",
            }
            if training_state:
                checkpoint.update({
                    "opt_state": self.optimizer.state_dict(),
                    "sch_state": self.scheduler.state_dict(),
                    "scaler_state": self.scaler.state_dict(),
                    "rng_state": capture_rng_state(),
                })
            torch.save(checkpoint, temp_path)
            os.replace(temp_path, filepath)
        finally:
            if os.path.exists(temp_path):
                os.unlink(temp_path)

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
        checkpoint = torch.load(filepath, map_location=self.device, weights_only=False)

        saved_protocol = checkpoint.get("protocol")
        current_protocol = config.protocol_dict()
        if validate_protocol and saved_protocol and saved_protocol != current_protocol:
            if not config.ALLOW_CONFIG_MISMATCH:
                raise ValueError(
                    "Checkpoint protocol does not match the current fixed protocol. "
                    "Use a separate experiment directory or explicitly allow the mismatch."
                )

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
