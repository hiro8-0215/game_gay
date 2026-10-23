"""Standard 7x6 Connect Four for the fixed-v4 cross-game study."""

from __future__ import annotations

import numpy as np

from Game import Game


class FixedConnect4Game(Game):
    height = 6
    width = 7
    win_length = 4

    def __init__(self):
        super().__init__()

    def getInitBoard(self):
        return np.zeros((self.height, self.width), dtype=np.int8)

    def getBoardSize(self):
        return self.height, self.width

    def getActionSize(self):
        return self.width

    def getNextState(self, board, player, action):
        action = int(action)
        if action < 0 or action >= self.width:
            raise ValueError(f"Connect Four action {action} is outside [0, {self.width})")
        next_board = np.asarray(board, dtype=np.int8).copy()
        empty_rows = np.flatnonzero(next_board[:, action] == 0)
        if not len(empty_rows):
            raise ValueError(f"Connect Four column {action} is full")
        next_board[int(empty_rows[-1]), action] = int(player)
        return next_board, -int(player)

    def getValidMoves(self, board, player):
        del player
        return (np.asarray(board)[0] == 0).astype(np.int8)

    def _winner(self, board):
        board = np.asarray(board)
        directions = ((0, 1), (1, 0), (1, 1), (1, -1))
        for row in range(self.height):
            for col in range(self.width):
                player = int(board[row, col])
                if player == 0:
                    continue
                for d_row, d_col in directions:
                    end_row = row + (self.win_length - 1) * d_row
                    end_col = col + (self.win_length - 1) * d_col
                    if not (0 <= end_row < self.height and 0 <= end_col < self.width):
                        continue
                    if all(
                        int(board[row + step * d_row, col + step * d_col]) == player
                        for step in range(1, self.win_length)
                    ):
                        return player
        return 0

    def getGameEnded(self, board, player):
        winner = self._winner(board)
        if winner:
            return 1 if winner == int(player) else -1
        if not np.any(np.asarray(board) == 0):
            return 1e-4
        return 0

    def getCanonicalForm(self, board, player):
        return np.asarray(board, dtype=np.int8) * int(player)

    def getSymmetries(self, board, pi):
        board = np.asarray(board)
        pi = np.asarray(pi)
        return [
            (board.copy(), pi.copy()),
            (np.ascontiguousarray(board[:, ::-1]), np.ascontiguousarray(pi[::-1])),
        ]

    def stringRepresentation(self, board):
        return np.ascontiguousarray(board, dtype=np.int8).tobytes()

    @staticmethod
    def display(board):
        print("0 1 2 3 4 5 6")
        print(np.asarray(board))
