import logging
import os
import sys
from collections import deque
from pickle import Pickler, Unpickler

import numpy as np
from tqdm import tqdm

from Arena import Arena
from MCTS import MCTS

log = logging.getLogger(__name__)


class Coach():
    """
    This class executes the self-play + learning. It uses the functions defined
    in Game and NeuralNet. args are specified in main.py.
    """

    def __init__(self, game, nnet, args, evaluator=None):
        self.game = game
        self.nnet = nnet
        self.args = args
        self.mcts = MCTS(self.game, self.nnet, self.args)
        self.trainExamplesHistory = []  # history of examples from args.numItersForTrainExamplesHistory latest iterations
        self.skipFirstSelfPlay = False  # can be overriden in loadTrainExamples()
        self.evaluator = evaluator

    def executeEpisode(self):
        """
        This function executes one episode of self-play, starting with player 1.
        As the game is played, each turn is added as a training example to
        trainExamples. The game is played till the game ends. After the game
        ends, the outcome of the game is used to assign values to each example
        in trainExamples.

        It uses a temp=1 if episodeStep < tempThreshold, and thereafter
        uses temp=0.

        Returns:
            trainExamples: a list of examples of the form (canonicalBoard, currPlayer, pi,v)
                           pi is the MCTS informed policy vector, v is +1 if
                           the player eventually won the game, else -1.
        """
        trainExamples = []
        board = self.game.getInitBoard()
        self.curPlayer = 1
        episodeStep = 0

        while True:
            episodeStep += 1
            canonicalBoard = self.game.getCanonicalForm(board, self.curPlayer)
            temp = int(episodeStep < self.args.tempThreshold)

            pi = self.mcts.getActionProb(canonicalBoard, temp=temp)
            sym = self.game.getSymmetries(canonicalBoard, pi)
            for b, p in sym:
                trainExamples.append([b, self.curPlayer, p, None])

            action = np.random.choice(len(pi), p=pi)
            board, self.curPlayer = self.game.getNextState(board, self.curPlayer, action)

            r = self.game.getGameEnded(board, self.curPlayer)

            if r != 0:
                return [(x[0], x[2], r * ((-1) ** (x[1] != self.curPlayer))) for x in trainExamples]

    def learn(self, start_iter=1):
        """
        Performs numIters iterations with numEps episodes of self-play in each
        iteration. After every iteration, it retrains neural network with
        examples in trainExamples (which has a maximum length of maxlenofQueue).
        It then pits the new neural network against the old one and accepts it
        only if it wins >= updateThreshold fraction of games.
        """

        # 初期モデル(Gen 0)を保存しておかないと、Saturatorが Gen 10 vs Gen 0 の比較でスキップしてしまう
        if start_iter == 1:
            self.nnet.save_checkpoint(folder=self.args.checkpoint, filename=self.getCheckpointFile(0))

        for i in range(start_iter, self.args.numIters + 1):
            # bookkeeping
            log.info(f'Starting Iter #{i} ...')
            # examples of the iteration
            # iter = 1 の時にself.skipFirstSelfPlayがTrueならスキップする機能
            if not self.skipFirstSelfPlay or i > 1:
                iterationTrainExamples = deque([], maxlen=self.args.maxlenOfQueue)
                
                # C++モジュール(fast_mcts)がコンパイル済みかチェック
                try:
                    import fast_mcts
                    use_cpp = True
                except ImportError:
                    use_cpp = False
                    log.warning("fast_mcts module not found. Falling back to slow Python MCTS.")
                
                if use_cpp:
                    import torch
                    import numpy as np
                    log.info("Using C++ Parallel Batched MCTS for Self Play...")
                    
                    parallel_games = min(512, self.args.numEps)
                    cpp_engine = fast_mcts.ParallelSelfPlay(
                        parallel_games,
                        self.args.numEps,
                        self.args.numMCTSSims,
                        self.game.n,
                        float(self.args.cpuct_init),       # サイズ別の探索スケール
                        float(self.args.dirichletAlpha),   # サイズ別ノイズ強度
                        int(self.args.tempThreshold))      # 温度切り替え手数
                    
                    with tqdm(total=self.args.numEps, desc="Self Play (Batched)") as pbar:
                        while not cpp_engine.is_finished():
                            boards = cpp_engine.get_states_to_evaluate()
                            if boards.shape[0] > 0:
                                # AlphaZero極限高速化: ゼロコピー転送（2重メモリ確保を排除）
                                boards_tensor = torch.as_tensor(boards, device='cuda' if torch.cuda.is_available() else 'cpu')
                                self.nnet.nnet.eval()
                                with torch.no_grad():
                                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                                        pi, v = self.nnet.nnet(boards_tensor)
                                    pi = torch.exp(pi)
                                
                                pi_np = pi.data.cpu().numpy()
                                v_np = v.data.cpu().numpy().flatten()
                                
                                cpp_engine.set_evaluations(pi_np, v_np)
                        
                        pbar.update(self.args.numEps)
                        
                        b, p, v_arr = cpp_engine.get_train_examples()
                        
                        # Python側で対称性(Symmetries)を適用してデータ拡張
                        for idx in range(len(b)):
                            sym = self.game.getSymmetries(b[idx], p[idx])
                            for sym_b, sym_p in sym:
                                iterationTrainExamples.append((sym_b, sym_p, v_arr[idx]))
                else:
                    for _ in tqdm(range(self.args.numEps), desc="Self Play"):
                        self.mcts = MCTS(self.game, self.nnet, self.args)
                        iterationTrainExamples += self.executeEpisode()
                
                self.trainExamplesHistory.append(list(iterationTrainExamples))

            if len(self.trainExamplesHistory) > self.args.numItersForTrainExamplesHistory:
                log.warning(
                    f"Removing the oldest entry in trainExamples. len(trainExamplesHistory) = {len(self.trainExamplesHistory)}")
                self.trainExamplesHistory.pop(0)
            # backup history to a file
            # NB! the examples were collected using the model from the previous iteration, so (i-1)  
            self.saveTrainExamples(i - 1)

            # shuffle examples before training
            trainExamples = []
            for e in self.trainExamplesHistory:
                trainExamples.extend(e)

            # Train the network on the randomly sampled history
            self.nnet.train(trainExamples)

            # AlphaZero本家と同じく、常に最新のモデルを無条件でAcceptする（計算コスト削減・学習の安定化）
            log.info('ACCEPTING NEW MODEL (True AlphaZero Continuous Update)')
            self.nnet.save_checkpoint(folder=self.args.checkpoint, filename=self.getCheckpointFile(i))
            self.nnet.save_checkpoint(folder=self.args.checkpoint, filename='best.pth.tar')

            if self.evaluator is not None:
                # AlphaZero本家準拠: 飽和ディテクターは観測・記録のみ。学習は止めない。
                # 学習は NUM_ITERS まで必ず回しきり、飽和カーブは事後分析で判断する。
                self.evaluator.evaluate(self, i)

    def getCheckpointFile(self, iteration):
        return 'checkpoint_' + str(iteration) + '.pth.tar'

    def saveTrainExamples(self, iteration):
        folder = self.args.checkpoint
        if not os.path.exists(folder):
            os.makedirs(folder)
            
        # O(N^2)の容量重複バグを修正：
        # 古い実装では self.trainExamplesHistory (全履歴) を毎世代丸ごと保存していたため、
        # ディスク容量が爆発していた。
        # 修正版：その世代(iteration)で生成されたデータのみを保存する。
        # 読み込み時にこれらを再結合することで記憶を復元する。
        if len(self.trainExamplesHistory) > 0:
            iteration_examples = self.trainExamplesHistory[-1]
            filename = os.path.join(folder, self.getCheckpointFile(iteration) + ".examples")
            with open(filename, "wb+") as f:
                Pickler(f).dump(iteration_examples)

    def loadTrainExamples(self):
        import re
        
        modelFile = os.path.join(self.args.load_folder_file[0], self.args.load_folder_file[1])
        match = re.search(r'checkpoint_(\d+)', self.args.load_folder_file[1])
        
        if not match:
            # Fallback for non-standard names (e.g. best.pth.tar)
            examplesFile = modelFile + ".examples"
            if not os.path.isfile(examplesFile):
                log.warning(f'File "{examplesFile}" with trainExamples not found!')
                r = input("Continue? [y|n]")
                if r != "y":
                    sys.exit()
            else:
                with open(examplesFile, "rb") as f:
                    data = Unpickler(f).load()
                    # 旧フォーマット(全履歴入りdeque)として読み込む
                    self.trainExamplesHistory = [list(e) for e in data]
                log.info('Loading done!')
                self.skipFirstSelfPlay = True
            return

        start_iter = int(match.group(1))
        log.info(f"Loading trainExamples up to generation {start_iter}...")
        
        history_list = []
        history_limit = self.args.numItersForTrainExamplesHistory
        
        loaded_examples_count = 0
        for i in range(start_iter, max(0, start_iter - history_limit), -1):
            examplesFile = os.path.join(self.args.load_folder_file[0], self.getCheckpointFile(i) + ".examples")
            if os.path.isfile(examplesFile):
                with open(examplesFile, "rb") as f:
                    data = Unpickler(f).load()
                    if len(data) == 0:
                        continue
                    
                    first = data[0]
                    if isinstance(first, tuple) and len(first) == 3:
                        # 新フォーマット: 逆順なので先頭に追加
                        history_list.insert(0, list(data))
                        loaded_examples_count += len(data)
                    else:
                        # 旧フォーマット: 全履歴が入っているので、これ一つで十分
                        history_list = [list(e) for e in data]
                        break
                    
                    # 既にキューの最大容量(MAXLEN_QUEUE)以上のデータを読み込んだら、これ以上古いデータは不要
                    import config
                    if loaded_examples_count >= config.MAXLEN_QUEUE:
                        break

        if len(history_list) == 0:
            log.warning('No trainExamples found!')
            r = input("Continue? [y|n]")
            if r != "y":
                sys.exit()
        else:
            # trainExamplesHistory は learn() と型を合わせて list で統一
            self.trainExamplesHistory = history_list
            log.info(f'Loading done! Reconstructed {len(self.trainExamplesHistory)} generations of history.')
            self.skipFirstSelfPlay = True
