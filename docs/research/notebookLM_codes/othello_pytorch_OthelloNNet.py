import sys
sys.path.append('..')
from utils import *

import torch
import torch.nn as nn
import torch.nn.functional as F

class ResNetBlock(nn.Module):
    def __init__(self, num_channels):
        super(ResNetBlock, self).__init__()
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(num_channels)
        self.conv2 = nn.Conv2d(num_channels, num_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(num_channels)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out)
        return out

class OthelloNNet(nn.Module):
    def __init__(self, game, args):
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()
        self.args = args
        # ボードが小さいほどResNetブロックも少なくする（4x4に4ブロックは過剰）
        # ボードサイズに合わせてResNetの深さを自動調整
        # 4x4: 1ブロック (過学習防止)
        # 6x6: 2ブロック
        # 8x8: 4ブロック
        if game.n == 4:
            self.num_res_blocks = 1
        elif game.n == 6:
            self.num_res_blocks = 2
        else:
            self.num_res_blocks = 4


        super(OthelloNNet, self).__init__()
        
        # Initial Convolutional Block
        self.conv1 = nn.Conv2d(1, args.num_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(args.num_channels)
        
        # Residual Blocks
        self.res_blocks = nn.ModuleList([ResNetBlock(args.num_channels) for _ in range(self.num_res_blocks)])
        
        # Policy Head
        self.pi_conv = nn.Conv2d(args.num_channels, 2, kernel_size=1, bias=False)
        self.pi_bn = nn.BatchNorm2d(2)
        self.pi_fc = nn.Linear(2 * self.board_x * self.board_y, self.action_size)
        
        # Value Head
        self.v_conv = nn.Conv2d(args.num_channels, 1, kernel_size=1, bias=False)
        self.v_bn = nn.BatchNorm2d(1)
        self.v_fc1 = nn.Linear(1 * self.board_x * self.board_y, 256)
        self.v_fc2 = nn.Linear(256, 1)

    def forward(self, s):
        # s: batch_size x board_x x board_y
        s = s.view(-1, 1, self.board_x, self.board_y)
        
        # Initial block
        s = F.relu(self.bn1(self.conv1(s)))
        
        # ResNet body
        for block in self.res_blocks:
            s = block(s)
            
        # Policy Head (AZ論文準拠の分岐)
        pi = F.relu(self.pi_bn(self.pi_conv(s)))
        pi = pi.view(-1, 2 * self.board_x * self.board_y)
        pi = self.pi_fc(pi)
        
        # Value Head (AZ論文準拠の分岐)
        v = F.relu(self.v_bn(self.v_conv(s)))
        v = v.view(-1, 1 * self.board_x * self.board_y)
        v = F.relu(self.v_fc1(v))
        v = torch.tanh(self.v_fc2(v))

        return F.log_softmax(pi, dim=1), v
