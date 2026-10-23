import numpy as np

class Board:
    def __init__(self, n, initial_stones=4):
        self.n = n
        self.initial_stones = initial_stones
        self.total_size = 2 * n + 2
        
        self.pieces = np.zeros(self.total_size, dtype=np.int32)
        for i in range(n):
            self.pieces[i] = initial_stones
            self.pieces[i + n + 1] = initial_stones
            
    def __getitem__(self, index):
        return self.pieces[index]

    def get_legal_moves(self, player):
        moves = []
        start, end = (0, self.n) if player == 1 else (self.n + 1, 2 * self.n + 1)
        for i in range(start, end):
            if self.pieces[i] > 0:
                moves.append(i if player == 1 else i - (self.n + 1))
        return moves

    def execute_move(self, move, player):
        idx = move if player == 1 else move + self.n + 1
        stones = self.pieces[idx]
        self.pieces[idx] = 0
        
        current_idx = idx
        my_store = self.n if player == 1 else 2 * self.n + 1
        opp_store = 2 * self.n + 1 if player == 1 else self.n
        
        while stones > 0:
            current_idx = (current_idx + 1) % self.total_size
            if current_idx == opp_store:
                continue
            self.pieces[current_idx] += 1
            stones -= 1
            
        extra_turn = (current_idx == my_store)
        
        start, end = (0, self.n) if player == 1 else (self.n + 1, 2 * self.n + 1)
        if start <= current_idx < end and self.pieces[current_idx] == 1:
            opposite_idx = 2 * self.n - current_idx
            # Irving, Donkers & Uiterwijk (2000), Kalah rule 2: the last
            # counter is captured even when the opposite pit is empty.
            self.pieces[my_store] += self.pieces[opposite_idx] + 1
            self.pieces[opposite_idx] = 0
            self.pieces[current_idx] = 0
                
        return extra_turn

    def is_game_over(self):
        p1_stones = sum(self.pieces[0:self.n])
        p2_stones = sum(self.pieces[self.n+1:2*self.n+1])
        
        if p1_stones == 0 or p2_stones == 0:
            self.pieces[self.n] += p1_stones
            self.pieces[2*self.n+1] += p2_stones
            for i in range(self.n):
                self.pieces[i] = 0
                self.pieces[i + self.n + 1] = 0
            return True
        return False
