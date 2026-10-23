"""Fixed-width residual MLP for the Mancala external-validity experiment."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualMLPBlock(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.fc1 = nn.Linear(width, width)
        self.fc2 = nn.Linear(width, width)
        self.norm1 = nn.LayerNorm(width)
        self.norm2 = nn.LayerNorm(width)

    def forward(self, x):
        residual = x
        x = F.relu(self.norm1(self.fc1(x)))
        x = self.norm2(self.fc2(x))
        return F.relu(x + residual)


class MancalaNNet(nn.Module):
    def __init__(self, game, args):
        super().__init__()
        _, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.total_stones = 2 * game.n * 4
        width = args.num_channels
        self.input_fc = nn.Linear(self.board_y, width)
        self.blocks = nn.ModuleList(
            [ResidualMLPBlock(width) for _ in range(args.num_res_blocks)]
        )
        self.policy = nn.Linear(width, self.action_size)
        self.value_fc1 = nn.Linear(width, args.value_head_hidden)
        self.value_fc2 = nn.Linear(args.value_head_hidden, 1)

    def forward(self, board):
        # A pit/store count can range from 0 to every stone in the game.
        # Normalizing by the size-specific conserved total (32 or 48)
        # removes an input-scale confound relative to Othello's bounded input.
        x = board.view(-1, self.board_y) / float(self.total_stones)
        x = F.relu(self.input_fc(x))
        for block in self.blocks:
            x = block(x)
        policy = self.policy(x)
        value = torch.tanh(self.value_fc2(F.relu(self.value_fc1(x))))
        return F.log_softmax(policy, dim=1), value
