import gymnasium as gym
import gym_super_mario_bros
from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from gymnasium.wrappers import GrayscaleObservation, ResizeObservation, FrameStackObservation


class SkipFrame(gym.Wrapper):
    """Repeat the same action across `skip` consecutive frames and accumulate reward."""

    def __init__(self, env: gym.Env, skip: int = 4):
        if skip < 1:
            raise ValueError("skip must be at least 1")
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}

        for _ in range(self._skip):
            obs, reward, term, trunc, info = self.env.step(action)
            total_reward += reward
            if term or trunc:
                terminated = term
                truncated = trunc
                break

        return obs, total_reward, terminated, truncated, info


def make_mario_env(
    env_id: str = "SuperMarioBros-v0",
    movement=SIMPLE_MOVEMENT,
    render_mode: str | None = None,
    shape: tuple[int, int] = (84, 84),
    stack_size: int = 4,
    skip: int = 4,
) -> gym.Env:
    """Create and wrap the Super Mario Bros environment with standard RL preprocessing.

    Pipeline:
      1. nes_py / gym_super_mario_bros base environment
      2. JoypadSpace: reduces action space from 256 to simplified discrete set
      3. SkipFrame: repeats actions across `skip` frames to speed up training
      4. GrayscaleObservation: reduces 3 RGB channels to 1 channel
      5. ResizeObservation: rescales NES (240, 256) resolution to `shape` (e.g. 84x84)
      6. FrameStackObservation: stacks `stack_size` frames to capture motion/velocity -> shape (stack_size, H, W)
    """
    if skip < 1:
        raise ValueError("skip must be at least 1")
    if stack_size < 1:
        raise ValueError("stack_size must be at least 1")
    if len(shape) != 2 or any(dimension < 1 for dimension in shape):
        raise ValueError("shape must be a (height, width) pair of positive integers")

    env = gym.make(env_id, render_mode=render_mode)
    env = JoypadSpace(env, movement)

    if skip > 1:
        env = SkipFrame(env, skip=skip)

    env = GrayscaleObservation(env, keep_dim=False)
    env = ResizeObservation(env, shape)

    if stack_size > 1:
        env = FrameStackObservation(env, stack_size=stack_size)

    return env

