from Game import Game
from .MancalaLogic import Board
import numpy as np

class MancalaGame(Game):
    def __init__(self, n):
        self.n = n

    def getInitBoard(self):
        b = Board(self.n)
        return b.pieces

    def getBoardSize(self):
        return (1, 2 * self.n + 2)

    def getActionSize(self):
        return self.n

    def getNextState(self, board, player, action):
        b = Board(self.n)
        b.pieces = np.copy(board)
        extra_turn = b.execute_move(action, player)
        
        b.is_game_over()
        
        if extra_turn:
            return b.pieces, player
        else:
            return b.pieces, -player

    def getValidMoves(self, board, player):
        valids = [0]*self.getActionSize()
        b = Board(self.n)
        b.pieces = np.copy(board)
        legalMoves = b.get_legal_moves(player)
        for move in legalMoves:
            valids[move] = 1
        return np.array(valids)

    def getGameEnded(self, board, player):
        b = Board(self.n)
        b.pieces = np.copy(board)
        if not b.is_game_over():
            return 0
        
        my_store = self.n if player == 1 else 2 * self.n + 1
        opp_store = 2 * self.n + 1 if player == 1 else self.n
        
        diff = b.pieces[my_store] - b.pieces[opp_store]
        if diff > 0: return 1
        if diff < 0: return -1
        return 1e-4

    def getCanonicalForm(self, board, player):
        if player == 1:
            return np.copy(board)
        else:
            new_board = np.copy(board)
            new_board[0:self.n] = board[self.n+1:2*self.n+1]
            new_board[self.n] = board[2*self.n+1]
            new_board[self.n+1:2*self.n+1] = board[0:self.n]
            new_board[2*self.n+1] = board[self.n]
            return new_board

    def getSymmetries(self, board, pi):
        return [(board, pi)]

    def stringRepresentation(self, board):
        return board.tostring()
