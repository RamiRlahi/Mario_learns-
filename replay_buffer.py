"""Compact uint8 replay memory for image-based DQN."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ReplayBatch:
    states: np.ndarray
    actions: np.ndarray
    rewards: np.ndarray
    next_states: np.ndarray
    terminated: np.ndarray


class ReplayBuffer:
    """Ring buffer storing pixel states without converting them to float32."""

    def __init__(self, capacity: int, observation_shape: tuple[int, ...], seed: int = 0):
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = int(capacity)
        self.observation_shape = tuple(observation_shape)
        self.states = np.empty((capacity, *self.observation_shape), dtype=np.uint8)
        self.next_states = np.empty_like(self.states)
        self.actions = np.empty(capacity, dtype=np.int32)
        self.rewards = np.empty(capacity, dtype=np.float32)
        self.terminated = np.empty(capacity, dtype=np.bool_)
        self.position = 0
        self.size = 0
        self.rng = np.random.default_rng(seed)

    def add(self, state, action, reward, next_state, terminated):
        self.states[self.position] = np.asarray(state, dtype=np.uint8)
        self.next_states[self.position] = np.asarray(next_state, dtype=np.uint8)
        self.actions[self.position] = int(action)
        self.rewards[self.position] = float(reward)
        self.terminated[self.position] = bool(terminated)
        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int) -> ReplayBatch:
        if self.size < batch_size:
            raise ValueError("Not enough transitions to sample a batch")
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        return ReplayBatch(
            states=self.states[indices],
            actions=self.actions[indices],
            rewards=self.rewards[indices],
            next_states=self.next_states[indices],
            terminated=self.terminated[indices],
        )
