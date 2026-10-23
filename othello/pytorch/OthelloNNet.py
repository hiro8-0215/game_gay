"""Board-size invariant residual network used by the fixed protocol."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResNetBlock(nn.Module):
    def __init__(self, num_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, x):
        residual = x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return F.relu(x + residual)


class OthelloNNet(nn.Module):
    """The trainable trunk has the same parameter count for every board size.

    A fully convolutional policy head emits one logit per square.  The pass
    logit and value head use global average pooling, so no board-size-dependent
    fully connected layer is introduced.
    """

    def __init__(self, game, args):
        super().__init__()
        self.board_x, self.board_y = game.getBoardSize()
        channels = args.num_channels

        self.conv1 = nn.Conv2d(1, channels, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.res_blocks = nn.ModuleList(
            [ResNetBlock(channels) for _ in range(args.num_res_blocks)]
        )

        self.policy_board = nn.Conv2d(channels, 1, kernel_size=1, bias=True)
        self.policy_pass = nn.Linear(channels, 1)

        self.value_fc1 = nn.Linear(channels, args.value_head_hidden)
        self.value_fc2 = nn.Linear(args.value_head_hidden, 1)

    def forward(self, board):
        x = board.view(-1, 1, self.board_x, self.board_y)
        x = F.relu(self.bn1(self.conv1(x)))
        for block in self.res_blocks:
            x = block(x)

        board_logits = self.policy_board(x).flatten(start_dim=1)
        pooled = F.adaptive_avg_pool2d(x, output_size=1).flatten(start_dim=1)
        pass_logit = self.policy_pass(pooled)
        policy = torch.cat((board_logits, pass_logit), dim=1)

        value = F.relu(self.value_fc1(pooled))
        value = torch.tanh(self.value_fc2(value))
        return F.log_softmax(policy, dim=1), value
