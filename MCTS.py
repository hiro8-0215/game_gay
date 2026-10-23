import logging
import math

import numpy as np

EPS = 1e-8

log = logging.getLogger(__name__)


class MCTS():
    """
    This class handles the MCTS tree.
    """

    def __init__(self, game, nnet, args):
        self.game = game
        self.nnet = nnet
        self.args = args
        self.Qsa = {}  # stores Q values for s,a (as defined in the paper)
        self.Nsa = {}  # stores #times edge s,a was visited
        self.Ns = {}  # stores #times board s was visited
        self.Ps = {}  # stores initial policy (returned by neural net)

        self.Es = {}  # stores game.getGameEnded ended for board s
        self.Vs = {}  # stores game.getValidMoves for board s
        
        # args から Dirichlet / CPUCT パラメータを取得
        # args になければ config からフォールバックして互換性を保つ
        import config as _config
        self._dirichlet_total_concentration = getattr(
            args,
            'dirichletTotalConcentration',
            getattr(_config, 'DIRICHLET_TOTAL_CONCENTRATION', 10.0),
        )
        self._dirichlet_epsilon = getattr(args, 'dirichletEpsilon', getattr(_config, 'DIRICHLET_EPSILON', 0.25))
        self._cpuct_base = getattr(args, 'cpuct_base', getattr(_config, 'CPUCT_BASE', 1.25))
        self._cpuct_init = getattr(args, 'cpuct_init', getattr(_config, 'CPUCT_INIT', 19652.0))

    def getActionProb(self, canonicalBoard, temp=1):
        """
        This function performs numMCTSSims simulations of MCTS starting from
        canonicalBoard.

        Returns:
            probs: a policy vector where the probability of the ith action is
                   proportional to Nsa[(s,a)]**(1./temp)
        """
        # ディリクレ・ノイズの設定を読み込む（args 経由、__init__ でキャッシュ済み）
        s = self.game.stringRepresentation(canonicalBoard)

        # ルートノードを展開するために1回だけ探索を実行
        self.search(canonicalBoard)

        # AlphaZero本家準拠：ルートノードの事前確率にディリクレ・ノイズを付加 (学習時のみ=temp>0)
        # Evaluation sets epsilon to zero.  During self-play, fresh root noise
        # is applied at every move independently of the action temperature.
        if self._dirichlet_epsilon > 0:
            valids = self.game.getValidMoves(canonicalBoard, 1)
            valid_indices = np.where(valids)[0]
            if len(valid_indices) > 0:
                alpha = self._dirichlet_total_concentration / len(valid_indices)
                noise = np.random.dirichlet([alpha] * len(valid_indices))
                epsilon = self._dirichlet_epsilon
                for i, idx in enumerate(valid_indices):
                    self.Ps[s][idx] = (1 - epsilon) * self.Ps[s][idx] + epsilon * noise[i]

        # 残りのシミュレーションを実行
        for i in range(self.args.numMCTSSims - 1):
            self.search(canonicalBoard)

        s = self.game.stringRepresentation(canonicalBoard)
        counts = [self.Nsa[(s, a)] if (s, a) in self.Nsa else 0 for a in range(self.game.getActionSize())]

        if temp == 0:
            valids = np.asarray(self.game.getValidMoves(canonicalBoard, 1), dtype=bool)
            valid_counts = np.where(valids, np.asarray(counts), -1)
            bestA = int(np.argmax(valid_counts))
            probs = [0] * len(counts)
            probs[bestA] = 1
            return probs

        counts = [x ** (1. / temp) for x in counts]
        counts_sum = float(sum(counts))
        probs = [x / counts_sum for x in counts]
        return probs

    def search(self, canonicalBoard):
        """
        This function performs one iteration of MCTS. It is recursively called
        till a leaf node is found. The action chosen at each node is one that
        has the maximum upper confidence bound as in the paper.

        Once a leaf node is found, the neural network is called to return an
        initial policy P and a value v for the state. This value is propagated
        up the search path. In case the leaf node is a terminal state, the
        outcome is propagated up the search path. The values of Ns, Nsa, Qsa are
        updated.

        NOTE: the return values are the negative of the value of the current
        state. This is done since v is in [-1,1] and if v is the value of a
        state for the current player, then its value is -v for the other player.

        Returns:
            v: the negative of the value of the current canonicalBoard
        """

        s = self.game.stringRepresentation(canonicalBoard)

        if s not in self.Es:
            self.Es[s] = self.game.getGameEnded(canonicalBoard, 1)
        if self.Es[s] != 0:
            # terminal node
            terminal_value = 0.0 if abs(float(self.Es[s])) < 1e-3 else float(self.Es[s])
            return -terminal_value

        if s not in self.Ps:
            # leaf node
            self.Ps[s], v = self.nnet.predict(canonicalBoard)
            valids = self.game.getValidMoves(canonicalBoard, 1)
            self.Ps[s] = self.Ps[s] * valids  # masking invalid moves
            sum_Ps_s = np.sum(self.Ps[s])
            if sum_Ps_s > 0:
                self.Ps[s] /= sum_Ps_s  # renormalize
            else:
                # if all valid moves were masked make all valid moves equally probable

                # NB! All valid moves may be masked if either your NNet architecture is insufficient or you've get overfitting or something else.
                # If you have got dozens or hundreds of these messages you should pay attention to your NNet and/or training process.   
                log.error("All valid moves were masked, doing a workaround.")
                self.Ps[s] = self.Ps[s] + valids
                self.Ps[s] /= np.sum(self.Ps[s])

            self.Vs[s] = valids
            self.Ns[s] = 0
            return -v

        valids = self.Vs[s]
        cur_best = -float('inf')
        best_act = -1

        c_base = self._cpuct_base
        c_init = self._cpuct_init
        cpuct_dynamic = c_base + math.log((self.Ns[s] + c_init + 1) / c_init)

        # pick the action with the highest upper confidence bound
        for a in range(self.game.getActionSize()):
            if valids[a]:
                if (s, a) in self.Qsa:
                    u = self.Qsa[(s, a)] + cpuct_dynamic * self.Ps[s][a] * math.sqrt(self.Ns[s]) / (
                            1 + self.Nsa[(s, a)])
                else:
                    u = cpuct_dynamic * self.Ps[s][a] * math.sqrt(self.Ns[s] + EPS)  # Q = 0 ?

                if u > cur_best:
                    cur_best = u
                    best_act = a

        a = best_act
        next_s, next_player = self.game.getNextState(canonicalBoard, 1, a)
        next_s = self.game.getCanonicalForm(next_s, next_player)

        v = self.search(next_s)

        # If the player hasn't changed (e.g. extra turn in Mancala), we shouldn't negate the value
        # Since we always return -v at the end, we negate it here so it cancels out.
        if next_player == 1:
            v = -v

        if (s, a) in self.Qsa:
            self.Qsa[(s, a)] = (self.Nsa[(s, a)] * self.Qsa[(s, a)] + v) / (self.Nsa[(s, a)] + 1)
            self.Nsa[(s, a)] += 1

        else:
            self.Qsa[(s, a)] = v
            self.Nsa[(s, a)] = 1

        self.Ns[s] += 1
        return -v
