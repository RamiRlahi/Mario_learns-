"""DQN learning logic shared by the CNN and CNN-transformer models."""

from __future__ import annotations

import numpy as np

from models import build_q_network
from replay_buffer import ReplayBuffer


class DQNAgent:
    def __init__(
        self,
        architecture: str,
        observation_shape: tuple[int, int, int],
        num_actions: int,
        learning_rate: float = 2.5e-4,
        gamma: float = 0.99,
        seed: int = 0,
    ):
        self.architecture = architecture
        self.observation_shape = observation_shape
        self.num_actions = num_actions
        self.gamma = gamma
        self.rng = np.random.default_rng(seed)
        self.online = build_q_network(
            architecture, observation_shape, num_actions, learning_rate
        )
        self.target = build_q_network(
            architecture, observation_shape, num_actions, learning_rate, compile_model=False
        )
        self.update_target()
        self.gradient_updates = 0

    def act(self, observation, epsilon: float = 0.0) -> int:
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.num_actions))
        state = np.asarray(observation, dtype=np.float32)[np.newaxis, ...]
        q_values = self.online(state, training=False).numpy()[0]
        return int(np.argmax(q_values))

    def learn(self, replay: ReplayBuffer, batch_size: int) -> float:
        batch = replay.sample(batch_size)
        next_states = batch.next_states.astype(np.float32)
        states = batch.states.astype(np.float32)
        next_q = self.target(next_states, training=False).numpy()
        targets = batch.rewards + self.gamma * (1.0 - batch.terminated.astype(np.float32)) * np.max(
            next_q, axis=1
        )
        current_q = self.online(states, training=False).numpy()
        current_q[np.arange(batch_size), batch.actions] = targets
        loss = self.online.train_on_batch(states, current_q)
        self.gradient_updates += 1
        return float(np.asarray(loss).mean())

    def update_target(self):
        self.target.set_weights(self.online.get_weights())

    def save(self, path):
        self.online.save(path, include_optimizer=False)
