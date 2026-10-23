"""Mancala wrapper using the same optimization protocol as Othello."""

from __future__ import annotations

import os
import tempfile

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

import config
from NeuralNet import NeuralNet
from experiment_utils import capture_rng_state, restore_rng_state
from utils import dotdict
from .MancalaNNet import MancalaNNet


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
        self.nnet = MancalaNNet(game, args)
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

    def train(self, examples):
        if hasattr(examples, "storage_arrays") and hasattr(examples, "physical_indices"):
            arrays = examples.storage_arrays()
            physical_indices = examples.physical_indices
            replay_size = len(examples)
        else:
            if not examples:
                raise ValueError("Cannot train without replay examples")
            boards, policies, values = zip(*examples)
            arrays = (
                np.asarray(boards, dtype=np.float32),
                np.asarray(policies, dtype=np.float32),
                np.asarray(values, dtype=np.float32),
            )
            physical_indices = lambda indices: np.asarray(indices, dtype=np.int64)
            replay_size = len(examples)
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
            sample_ids = np.random.randint(replay_size, size=args.batch_size)
            physical = physical_indices(sample_ids)
            physical_t = torch.as_tensor(physical, dtype=torch.long, device=self.device)
            boards_t = torch.index_select(storage[0], 0, physical_t)
            policies_t = torch.index_select(storage[1], 0, physical_t)
            values_t = torch.index_select(storage[2], 0, physical_t)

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
        if validate_protocol and saved_protocol and saved_protocol != config.protocol_dict():
            if not config.ALLOW_CONFIG_MISMATCH:
                raise ValueError("Checkpoint protocol does not match the current fixed protocol")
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
