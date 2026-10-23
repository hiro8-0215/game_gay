"""Square Hex without the pie rule.

Player ``1`` connects top to bottom.  Player ``-1`` connects left to right.
For player ``-1`` the canonical form transposes the board while swapping
colours, so the side to move always sees its own objective as top-to-bottom.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from Game import Game


class HexGame(Game):
    _NEIGHBOURS = ((-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0))

    def __init__(self, n):
        super().__init__()
        if int(n) <= 0:
            raise ValueError("Hex board size must be positive")
        self.n = int(n)

    def getInitBoard(self):
        return np.zeros((self.n, self.n), dtype=np.int8)

    def getBoardSize(self):
        return self.n, self.n

    def getActionSize(self):
        return self.n * self.n

    def getNextState(self, board, player, action):
        action = int(action)
        if action < 0 or action >= self.getActionSize():
            raise ValueError(f"Hex action {action} is outside the board")
        row, col = divmod(action, self.n)
        # Actions are always expressed in the side-to-move's canonical frame.
        # Player -1's canonical board is transposed, so transpose the selected
        # coordinate back before applying it to the absolute board.
        if int(player) == -1:
            row, col = col, row
        next_board = np.asarray(board, dtype=np.int8).copy()
        if next_board[row, col] != 0:
            raise ValueError(f"Hex cell ({row}, {col}) is occupied")
        next_board[row, col] = int(player)
        return next_board, -int(player)

    def getValidMoves(self, board, player):
        empty = np.asarray(board) == 0
        if int(player) == -1:
            empty = empty.T
        return np.ascontiguousarray(empty).reshape(-1).astype(np.int8)

    def _connected(self, board, player):
        board = np.asarray(board)
        queue = deque()
        visited = np.zeros((self.n, self.n), dtype=bool)
        if player == 1:
            for col in range(self.n):
                if board[0, col] == 1:
                    queue.append((0, col))
                    visited[0, col] = True
        else:
            for row in range(self.n):
                if board[row, 0] == -1:
                    queue.append((row, 0))
                    visited[row, 0] = True

        while queue:
            row, col = queue.popleft()
            if (player == 1 and row == self.n - 1) or (
                player == -1 and col == self.n - 1
            ):
                return True
            for d_row, d_col in self._NEIGHBOURS:
                next_row, next_col = row + d_row, col + d_col
                if not (0 <= next_row < self.n and 0 <= next_col < self.n):
                    continue
                if visited[next_row, next_col] or board[next_row, next_col] != player:
                    continue
                visited[next_row, next_col] = True
                queue.append((next_row, next_col))
        return False

    def getGameEnded(self, board, player):
        player = int(player)
        if self._connected(board, 1):
            return 1 if player == 1 else -1
        if self._connected(board, -1):
            return 1 if player == -1 else -1
        # A full Hex board always has exactly one connecting player.  Keep a
        # defensive draw sentinel so a malformed state cannot loop forever.
        if not np.any(np.asarray(board) == 0):
            return 1e-4
        return 0

    def getCanonicalForm(self, board, player):
        board = np.asarray(board, dtype=np.int8)
        if int(player) == 1:
            return board.copy()
        return np.ascontiguousarray(-board.T)

    def getSymmetries(self, board, pi):
        """Return graph automorphisms that also preserve both player roles.

        A square-array row/column reflection is not an automorphism of Hex's
        skew six-neighbour graph.  Diagonal reflections are automorphisms but
        exchange the two players' connection goals.  Therefore only identity
        and 180-degree rotation are valid label-preserving augmentations.
        """
        board = np.asarray(board)
        policy = np.asarray(pi).reshape(self.n, self.n)
        transforms = (
            (board, policy),
            (board[::-1, ::-1], policy[::-1, ::-1]),
        )
        return [
            (
                np.ascontiguousarray(transformed_board),
                np.ascontiguousarray(transformed_policy).reshape(-1),
            )
            for transformed_board, transformed_policy in transforms
        ]

    def stringRepresentation(self, board):
        return np.ascontiguousarray(board, dtype=np.int8).tobytes()

    @staticmethod
    def display(board):
        board = np.asarray(board)
        for row, values in enumerate(board):
            print(" " * row + " ".join(f"{int(value):2d}" for value in values))
