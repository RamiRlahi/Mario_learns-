"""Super Mario Bros environments and preprocessing (same pipeline as the D2 notebook).

Pipeline: raw 240x256x3 -> D2 reward (dx + clock, -15 on death, clipped) -> repeat action 4 frames + max-pool last 2 (flicker) -> one life per
episode -> truncate when stuck -> crop HUD -> grayscale -> 84x84 -> stack the last k frames
-> reward / 15.  The same `make_env` is used for training, evaluation, `watch.py` and the demo.
"""

from __future__ import annotations

import functools
import json
from collections import deque
from pathlib import Path

import cv2
import gymnasium as gym
import gym_super_mario_bros  # noqa: F401  (registers the SuperMarioBros-* ids)
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

# Level split from the proposal / D2 notebook: split by level, never by frame.
SPLITS = {"train": ["1-1", "1-2", "1-3"], "val": ["1-4"], "test": ["2-1", "3-1", "4-1"]}
LEVEL_TO_SPLIT = {level: split for split, levels in SPLITS.items() for level in levels}
ACTIONS = SIMPLE_MOVEMENT
ACTION_NAMES = ["+".join(buttons) for buttons in ACTIONS]
HUD_ROWS = 32  # score / coins / world / timer rows carry no control information
REWARD_SCALE = 1 / 15
PRACTICE_FILE = Path(__file__).resolve().parent / "practice_starts.json"  # from make_practice_starts.py


def levels_for(spec: str) -> list[str]:
    """Turn "train", "test", "1-1" or "1-1,2-1" into a list of levels."""
    if spec in SPLITS:
        return list(SPLITS[spec])
    if spec == "all":
        return [level for levels in SPLITS.values() for level in levels]
    return [level.strip() for level in spec.split(",") if level.strip()]


class D2Reward(gym.Wrapper):
    """The reward used in the D2 notebook (gym-super-mario-bros 7.4.0 + nes-py 8.2.1), per emulator frame:

        r = dx (|dx| > 5 -> 0) + clock penalty (<= 0) - 25 if Mario is dying/dead, clipped to [-15, 15].

    gym-super-mario-bros 9.x changed the built-in reward (only new max-x progress, plus score, coins,
    power-ups, +50 at the flag, -25 on death, not clipped). This wrapper rebuilds the original reward from
    `info`, so returns stay comparable with D2 and reward / 15 stays in [-1, 1]. The library's own reward
    is kept in `info["env_reward"]`. Must wrap the raw env (before frame skipping).
    """

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.x_last, self.time_last = info.get("x_pos", 0), info.get("time", 0)
        return obs, info

    def step(self, action):
        obs, env_reward, terminated, truncated, info = self.env.step(action)
        x, clock = info.get("x_pos", self.x_last), info.get("time", self.time_last)
        dx, self.x_last = x - self.x_last, x
        if dx < -5 or dx > 5:  # x jumps after death / pipes / area changes
            dx = 0
        dt, self.time_last = clock - self.time_last, clock
        if dt > 0:
            dt = 0
        death = -25 if (info.get("is_dying") or info.get("is_dead")) else 0
        info["env_reward"] = env_reward
        return obs, float(np.clip(dx + dt + death, -15, 15)), terminated, truncated, info


class PracticeStart(gym.Wrapper):
    """Training only: with probability `prob`, start the episode somewhere further into the level.

    `file` holds recorded button presses: up to the hard spots (`practice_starts.json`) or through the whole level
    (`explored_starts.json`, see explore_levels.py). The emulator is deterministic, so they
    are replayed once here and the states inside each window are saved; a practice reset just loads one of them.
    Must sit right on top of JoypadSpace, so every wrapper above sees a normal reset at the new position.
    """

    def __init__(self, env, level: str, prob: float, skip: int = 4, file: Path = PRACTICE_FILE):
        super().__init__(env)
        self.prob, self.practice, self.spots = prob, False, {}
        for start in json.loads(Path(file).read_text()).get(level, []):
            env.reset()
            states = self.spots.setdefault(start["spot"], [])
            for n, action in enumerate(start["actions"], 1):
                for _ in range(skip):
                    env.step(action)
                if n >= start["first"]:
                    states.append(env.unwrapped.dump_state())

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.practice = bool(self.spots) and self.np_random.random() < self.prob
        if self.practice:
            states = list(self.spots.values())[self.np_random.integers(len(self.spots))]
            game = self.env.unwrapped
            game.load_state(states[self.np_random.integers(len(states))])
            game._did_reset()  # the library's own bookkeeping (last time, last x) for the new position
            obs, info = game.screen, game._get_info()
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["practice"] = self.practice
        return obs, reward, terminated, truncated, info


class MaxAndSkip(gym.Wrapper):
    """Repeat the action `skip` frames, sum rewards and max-pool the last two frames."""

    def __init__(self, env, skip: int = 4):
        super().__init__(env)
        self.skip = skip
        self.raw_frame = None  # last max-pooled RGB frame, used by the visualizer

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.raw_frame = obs
        return obs, info

    def step(self, action):
        total, frames = 0.0, deque(maxlen=2)
        terminated = truncated = False
        info = {}
        for _ in range(self.skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            frames.append(obs)
            total += reward
            if terminated or truncated:
                break
        obs = frames[-1] if len(frames) == 1 else np.maximum(frames[0], frames[1])
        self.raw_frame = obs
        return obs, total, terminated, truncated, info


class EpisodicLife(gym.Wrapper):
    """End the episode as soon as Mario loses a life."""

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.lives = info.get("life", 2)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        lives = info.get("life", self.lives)
        if lives < self.lives:
            terminated = True
        self.lives = lives
        return obs, reward, terminated, truncated, info


class NoProgressTimeout(gym.Wrapper):
    """Truncate when max x has not improved for `patience` steps, or after `max_steps`."""

    def __init__(self, env, patience: int = 150, max_steps: int = 3000):
        super().__init__(env)
        self.patience, self.max_steps = patience, max_steps

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.best_x, self.since, self.t = info.get("x_pos", 0), 0, 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.t += 1
        if info.get("x_pos", 0) > self.best_x:
            self.best_x, self.since = info["x_pos"], 0
        else:
            self.since += 1
        stuck = self.patience > 0 and self.since >= self.patience
        if not terminated and (stuck or self.t >= self.max_steps):
            truncated = True
        info["stuck"] = stuck
        return obs, reward, terminated, truncated, info


class ProcessFrame(gym.ObservationWrapper):
    """Crop the HUD, convert to grayscale and resize to size x size (uint8)."""

    def __init__(self, env, size: int = 84, crop_hud: bool = True):
        super().__init__(env)
        self.size, self.crop_hud = size, crop_hud
        self.observation_space = gym.spaces.Box(0, 255, (size, size), np.uint8)

    def observation(self, obs):
        if self.crop_hud:
            obs = obs[HUD_ROWS:]
        gray = cv2.cvtColor(obs, cv2.COLOR_RGB2GRAY)
        return cv2.resize(gray, (self.size, self.size), interpolation=cv2.INTER_AREA)


class FrameStack(gym.Wrapper):
    """Stack the last k processed frames -> (k, H, W) uint8. Pads with the first frame."""

    def __init__(self, env, k: int = 4):
        super().__init__(env)
        self.k = k
        self.frames = deque(maxlen=k)
        h, w = env.observation_space.shape
        self.observation_space = gym.spaces.Box(0, 255, (k, h, w), np.uint8)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(self.k):
            self.frames.append(obs)
        return np.stack(self.frames), info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frames.append(obs)
        return np.stack(self.frames), reward, terminated, truncated, info


class EpisodeStats(gym.Wrapper):
    """Track raw return / distance / flag; report them in `info` on the last step."""

    def __init__(self, env, level: str):
        super().__init__(env)
        self.level = level

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.ret, self.max_x, self.length = 0.0, info.get("x_pos", 0), 0
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ret += reward
        self.max_x = max(self.max_x, info.get("x_pos", 0))
        self.length += 1
        info["raw_reward"] = reward
        if terminated or truncated:
            info["ep_return"] = self.ret
            info["ep_level"] = self.level
            info["ep_max_x"] = self.max_x
            info["ep_flag"] = bool(info.get("flag_get", False))
            info["ep_len"] = self.length
            info["ep_practice"] = bool(info.get("practice", False))
        return obs, reward, terminated, truncated, info


class DeathPenalty(gym.Wrapper):
    """Subtract `penalty` (raw reward units) when Mario dies. Sits outside EpisodeStats, so logged returns
    stay comparable between runs with and without it."""

    def __init__(self, env, penalty: float):
        super().__init__(env)
        self.penalty = penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        if terminated and not info.get("flag_get", False):
            reward -= self.penalty
        return obs, reward, terminated, truncated, info


class SafeLanding(gym.Wrapper):
    """Take back the points of a jump that ends in death, so falling into a pit earns nothing.

    Points are paid in the air as usual. If Mario dies before touching the ground, everything earned since he left it
    is subtracted, grown by 1/gamma per step, so the discounted value of the failed jump is exactly zero at take-off.
    """

    AIR = 0x001D  # RAM: 0 = on the ground, anything else = jumping, falling or on the flagpole

    def __init__(self, env, gamma: float):
        super().__init__(env)
        self.gamma = gamma

    def reset(self, **kwargs):
        self.owed = 0.0
        return self.env.reset(**kwargs)

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        info["taken_back"] = 0.0
        self.owed /= self.gamma
        if terminated and not info.get("flag_get", False):
            info["taken_back"] = self.owed
            reward -= self.owed
        elif self.env.unwrapped.ram[self.AIR] == 0:
            self.owed = 0.0
        else:
            self.owed += max(reward, 0.0)
        return obs, reward, terminated, truncated, info


class RewardScale(gym.RewardWrapper):
    def __init__(self, env, scale: float = REWARD_SCALE):
        super().__init__(env)
        self.scale = scale

    def reward(self, reward):
        return reward * self.scale


def make_env(
    level: str = "1-1",
    history: int = 4,
    skip: int = 4,
    patience: int = 150,
    max_steps: int = 3000,
    crop_hud: bool = True,
    scale_reward: bool = True,
    render_mode: str | None = None,
    reward: str = "d2",
    death_penalty: float = 0.0,
    landing_gamma: float = 0.0,
    practice_prob: float = 0.0,
    practice_file: Path = PRACTICE_FILE,
) -> gym.Env:
    """reward="d2" (default) uses the D2 / proposal reward; reward="env" keeps the library's reward."""
    env = gym.make(f"SuperMarioBros-{level}-v0", render_mode=render_mode)
    env = JoypadSpace(env, ACTIONS)
    if practice_prob:
        env = PracticeStart(env, level, practice_prob, skip, practice_file)
    if reward == "d2":
        env = D2Reward(env)
    elif reward != "env":
        raise ValueError(f"unknown reward {reward!r} (use 'd2' or 'env')")
    env = MaxAndSkip(env, skip)
    env = EpisodicLife(env)
    env = NoProgressTimeout(env, patience, max_steps)
    env = EpisodeStats(env, level)
    if death_penalty:
        env = DeathPenalty(env, death_penalty)
    if landing_gamma:
        env = SafeLanding(env, landing_gamma)
    env = ProcessFrame(env, crop_hud=crop_hud)
    env = FrameStack(env, history)
    if scale_reward:
        env = RewardScale(env)
    return env


class LevelMix(gym.Env):
    """Training on several levels: every new game is played on the level this worker has practised least so far."""

    def __init__(self, levels: list[str], first: int = 0, **env_kwargs):
        self.games = {level: make_env(level, **env_kwargs) for level in levels[first:] + levels[:first]}
        self.steps = dict.fromkeys(self.games, 0)
        self.env = next(iter(self.games.values()))
        self.observation_space, self.action_space = self.env.observation_space, self.env.action_space

    def reset(self, *, seed=None, options=None):
        self.level = min(self.steps, key=self.steps.get)
        self.env = self.games[self.level]
        return self.env.reset(seed=seed, options=options)

    def step(self, action):
        self.steps[self.level] += 1
        return self.env.step(action)

    def close(self):
        for env in self.games.values():
            env.close()


def make_vec_env(levels: list[str], num_envs: int, asynchronous: bool = True, **env_kwargs):
    """Vectorized envs; every worker plays all levels, see LevelMix. Auto-resets in the same step."""
    fns = [functools.partial(LevelMix, levels, i % len(levels), **env_kwargs) for i in range(num_envs)]
    vec_cls = gym.vector.AsyncVectorEnv if asynchronous and num_envs > 1 else gym.vector.SyncVectorEnv
    return vec_cls(fns, autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)


def finished_episodes(infos: dict, dones: np.ndarray):
    """Yield (env_index, stats dict) for every env that finished an episode this step."""
    source = infos.get("final_info", infos)
    for i in np.flatnonzero(dones):
        mask = source.get("_ep_return")
        if mask is not None and not mask[i]:
            continue
        yield int(i), {
            "level": str(source["ep_level"][i]),
            "return": float(source["ep_return"][i]),
            "max_x": float(source["ep_max_x"][i]),
            "flag": bool(source["ep_flag"][i]),
            "length": int(source["ep_len"][i]),
            "practice": bool(source["ep_practice"][i]),
        }


def final_observations(infos: dict, next_obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
    """Return the true last observation for envs that auto-reset this step."""
    out = next_obs.copy()
    if dones.any() and "final_obs" in infos:
        for i in np.flatnonzero(dones):
            if infos.get("_final_obs", dones)[i]:
                out[i] = infos["final_obs"][i]
    return out
