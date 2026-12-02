import os
import sys
import time

import numpy as np
from tqdm import tqdm

sys.path.append('../../')
from utils import *
from NeuralNet import NeuralNet

import torch
import torch.optim as optim
import torch.backends.cudnn as cudnn
cudnn.benchmark = True

import config

from .OthelloNNet import OthelloNNet as onnet

args = dotdict({
    'lr': 0.01,  # AlphaZero: 0.2 (batch=4096)。batch比(512/4096)でスケーリング→0.025、安全側で0.01
    'train_steps': config.TRAIN_STEPS,
    'batch_size': config.BATCH_SIZE,
    'cuda': torch.cuda.is_available(),
    'num_channels': 32 if config.SIZE == 4 else (128 if config.SIZE == 6 else 512),
})


class NNetWrapper(NeuralNet):
    def __init__(self, game):
        self.nnet = onnet(game, args)
        self.board_x, self.board_y = game.getBoardSize()
        self.action_size = game.getActionSize()

        if args.cuda:
            self.nnet.cuda()

        # AlphaZero本家準拠: SGD + momentum=0.9 + weight_decay=1e-4 (L2正則化)
        self.optimizer = optim.SGD(self.nnet.parameters(), lr=args.lr, momentum=0.9, weight_decay=1e-4)
        # AlphaZero本家準拠: 段階的学習率スケジュール
        # config.LR_MILESTONES は NUM_ITERS の 14%, 43%, 71% で自動計算される
        self.scheduler = optim.lr_scheduler.MultiStepLR(self.optimizer, milestones=config.LR_MILESTONES, gamma=0.1)

    def train(self, examples):
        """
        examples: list of examples, each example is of form (board, pi, v)
        """
        # オプティマイザは self.optimizer を使い回す（毎回作り直さない）
        optimizer = self.optimizer

        self.nnet.train()
        pi_losses = AverageMeter()
        v_losses = AverageMeter()

        # AlphaZero本家に準拠: 巨大な履歴全体に対してエポックを回す（過学習の原因）のではなく、
        # 指定ステップ数（TRAIN_STEPS）だけランダムサンプリングして学習する
        t = tqdm(range(args.train_steps), desc='Training Net')
        for _ in t:
            sample_ids = np.random.randint(len(examples), size=args.batch_size)
            boards, pis, vs = zip(*[examples[i] for i in sample_ids])
            
            # AlphaZero極限高速化: ゼロコピー転送（2重メモリ確保を排除）
            boards = torch.as_tensor(np.array(boards), dtype=torch.float32, device='cuda' if args.cuda else 'cpu')
            target_pis = torch.as_tensor(np.array(pis), dtype=torch.float32, device='cuda' if args.cuda else 'cpu')
            target_vs = torch.as_tensor(np.array(vs), dtype=torch.float32, device='cuda' if args.cuda else 'cpu')

            # compute output with Mixed Precision (AMP)
            with torch.cuda.amp.autocast(enabled=args.cuda):
                out_pi, out_v = self.nnet(boards)
                l_pi = self.loss_pi(target_pis, out_pi)
                l_v = self.loss_v(target_vs, out_v)
                total_loss = l_pi + l_v

            # record loss
            pi_losses.update(l_pi.item(), boards.size(0))
            v_losses.update(l_v.item(), boards.size(0))
            t.set_postfix(Loss_pi=pi_losses, Loss_v=v_losses)

            # compute gradient and do SGD step
            optimizer.zero_grad()
            total_loss.backward()
            optimizer.step()

        # AlphaZero準拠: 世代ベースの学習率スケジュール更新
        self.scheduler.step()

    def predict(self, board):
        """
        board: np array with board
        """
        # timing
        start = time.time()

        # preparing input
        # AlphaZero極限高速化: ゼロコピー転送
        board = torch.as_tensor(board.astype(np.float32), device='cuda' if args.cuda else 'cpu')
        board = board.view(1, self.board_x, self.board_y)
        self.nnet.eval()
        with torch.no_grad():
            with torch.cuda.amp.autocast(enabled=args.cuda):
                pi, v = self.nnet(board)

        return torch.exp(pi).data.cpu().numpy()[0], v.data.cpu().numpy()[0]

    def loss_pi(self, targets, outputs):
        return -torch.sum(targets * outputs) / targets.size()[0]

    def loss_v(self, targets, outputs):
        return torch.sum((targets - outputs.view(-1)) ** 2) / targets.size()[0]

    def save_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        filepath = os.path.join(folder, filename)
        if not os.path.exists(folder):
            print("Checkpoint Directory does not exist! Making directory {}".format(folder))
            os.mkdir(folder)
        else:
            print("Checkpoint Directory exists! ")
        torch.save({
            'state_dict': self.nnet.state_dict(),
            'opt_state': self.optimizer.state_dict(),
            'sch_state': self.scheduler.state_dict(),
        }, filepath)

    def load_checkpoint(self, folder='checkpoint', filename='checkpoint.pth.tar'):
        # https://github.com/pytorch/examples/blob/master/imagenet/main.py#L98
        filepath = os.path.join(folder, filename)
        if not os.path.exists(filepath):
            raise ("No model in path {}".format(filepath))
        map_location = None if args.cuda else 'cpu'
        checkpoint = torch.load(filepath, map_location=map_location)
        self.nnet.load_state_dict(checkpoint['state_dict'])
        
        if 'opt_state' in checkpoint:
            self.optimizer.load_state_dict(checkpoint['opt_state'])
        if 'sch_state' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['sch_state'])
