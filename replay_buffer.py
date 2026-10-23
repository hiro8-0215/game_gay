"""Contiguous fixed-capacity replay storage with deque-equivalent ordering."""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """A NumPy ring buffer measured in raw positions.

    Logical index zero is always the oldest retained position, matching a
    ``deque(maxlen=capacity)``.  Only the representation changes: three dense
    arrays replace hundreds of thousands of Python tuples.
    """

    def __init__(self, capacity: int, board_shape, action_size: int):
        self.capacity = int(capacity)
        if self.capacity <= 0:
            raise ValueError("Replay capacity must be positive")
        self.board_shape = tuple(map(int, board_shape))
        self.action_size = int(action_size)
        self.boards = np.empty((self.capacity, *self.board_shape), dtype=np.float32)
        self.policies = np.empty((self.capacity, self.action_size), dtype=np.float32)
        self.values = np.empty(self.capacity, dtype=np.float32)
        self.start = 0
        self.size = 0

    def __len__(self):
        return self.size

    @property
    def storage_bytes(self):
        return self.boards.nbytes + self.policies.nbytes + self.values.nbytes

    def clear(self):
        self.start = 0
        self.size = 0

    def extend(self, boards, policies, values):
        boards = np.asarray(boards, dtype=np.float32)
        policies = np.asarray(policies, dtype=np.float32)
        values = np.asarray(values, dtype=np.float32).reshape(-1)
        count = len(values)
        if boards.shape != (count, *self.board_shape):
            raise ValueError(f"Replay board shape mismatch: {boards.shape}")
        if policies.shape != (count, self.action_size):
            raise ValueError(f"Replay policy shape mismatch: {policies.shape}")
        if count == 0:
            return

        if count >= self.capacity:
            np.copyto(self.boards, boards[-self.capacity:])
            np.copyto(self.policies, policies[-self.capacity:])
            np.copyto(self.values, values[-self.capacity:])
            self.start = 0
            self.size = self.capacity
            return

        write_at = (self.start + self.size) % self.capacity
        first = min(count, self.capacity - write_at)
        second = count - first
        np.copyto(self.boards[write_at:write_at + first], boards[:first])
        np.copyto(self.policies[write_at:write_at + first], policies[:first])
        np.copyto(self.values[write_at:write_at + first], values[:first])
        if second:
            np.copyto(self.boards[:second], boards[first:])
            np.copyto(self.policies[:second], policies[first:])
            np.copyto(self.values[:second], values[first:])

        overflow = max(0, self.size + count - self.capacity)
        self.start = (self.start + overflow) % self.capacity
        self.size = min(self.capacity, self.size + count)

    def storage_arrays(self):
        """Return valid physical storage for one device upload per generation."""
        if self.size == 0:
            raise ValueError("Cannot access an empty replay buffer")
        if self.size < self.capacity:
            # Before first overflow, start remains zero and the valid prefix is
            # contiguous.  Once full, every physical slot is valid.
            if self.start != 0:
                raise RuntimeError("Partial replay storage unexpectedly wrapped")
            return (
                self.boards[:self.size],
                self.policies[:self.size],
                self.values[:self.size],
            )
        return self.boards, self.policies, self.values

    def physical_indices(self, logical_indices):
        logical = np.asarray(logical_indices, dtype=np.int64)
        if np.any(logical < 0) or np.any(logical >= self.size):
            raise IndexError("Replay logical index out of range")
        return np.ascontiguousarray((self.start + logical) % self.capacity)

    def chronological_arrays(self):
        """Return chronological copies, primarily for validation and analysis."""
        logical = np.arange(self.size, dtype=np.int64)
        physical = self.physical_indices(logical)
        return (
            self.boards[physical],
            self.policies[physical],
            self.values[physical],
        )
