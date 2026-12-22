"""Super Mario Bros environments and preprocessing (same pipeline as the D2 notebook).

Pipeline: raw 240x256x3 -> D2 reward (dx + clock, -15 on death, clipped) -> repeat action 4 frames + max-pool last 2 (flicker) -> one life per
episode -> truncate when stuck -> crop HUD -> grayscale -> 84x84 -> stack the last k frames
-> reward / 15.  The same `make_env` is used for training, evaluation, `watch.py` and the demo.
"""

from __future__ import annotations

import functools
from collections import deque

import cv2
import gymnasium as gym
import gym_super_mario_bros  # noqa: F401  (registers the SuperMarioBros-* ids)
import numpy as np
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace

# Level split from the proposal / D2 notebook: split by level, never by frame.
SPLITS = {"train": ["1-1", "1-2", "1-3"], "val": ["1-4"], "test": ["2-1", "3-1", "4-1"]}
# A wider training set against overfitting: every non-castle level of worlds 1-4 that is not val/test.
# More visual and layout variety is the strongest guard against memorising one button sequence.
ALL_LEVELS = [f"{w}-{st}" for w in range(1, 9) for st in range(1, 5)]
MAZE_CASTLES = ["4-4", "7-4", "8-4"]  # need a hidden route; x progress is a misleading signal there
EXTRA_SETS = {
    "train_wide": ["1-1", "1-2", "1-3", "2-2", "2-3", "3-2", "3-3", "4-2", "4-3"],
    # every level that is not val / test and not a maze castle: 25 levels
    "train_all": [lv for lv in ALL_LEVELS
                  if lv not in SPLITS["val"] + SPLITS["test"] + MAZE_CASTLES],
}
LEVEL_TO_SPLIT = {level: split for split, levels in SPLITS.items() for level in levels}
for _level in EXTRA_SETS["train_all"]:
    LEVEL_TO_SPLIT.setdefault(_level, "train")
ACTIONS = SIMPLE_MOVEMENT
ACTION_NAMES = ["+".join(buttons) for buttons in ACTIONS]
HUD_ROWS = 32  # score / coins / world / timer rows carry no control information
REWARD_SCALE = 1 / 15


def levels_for(spec: str) -> list[str]:
    """Turn "train", "test", "1-1" or "1-1,2-1" into a list of levels."""
    if spec in SPLITS:
        return list(SPLITS[spec])
    if spec in EXTRA_SETS:
        return list(EXTRA_SETS[spec])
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


class SavestateStarts(gym.Wrapper):
    """MarI/O / Go-Explore idea: remember emulator states along the level and start some episodes there.

    Every episode normally starts at x = 0, so the late, hard parts of a level are rarely practised. While
    playing, a state is stored each time Mario first passes another `spacing` pixels; it is the state from
    about 2 s earlier (so it is not already doomed). On reset, with probability `prob`, play resumes from
    one of the stored states instead of the level start. Wraps the raw env, before frame skipping.
    """

    def __init__(self, env, prob: float = 0.5, spacing: int = 250, every: int = 30):
        super().__init__(env)
        self.prob, self.spacing, self.every = prob, spacing, every
        self.states: dict[int, object] = {}  # x bucket -> emulator snapshot
        self.recent = deque(maxlen=5)

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.frame, self.recent = 0, deque(maxlen=5)
        info["start_x"] = info.get("x_pos", 0)
        if self.states and self.np_random.random() < self.prob:
            bucket = list(self.states)[int(self.np_random.integers(len(self.states)))]
            self.env.unwrapped.load_state(self.states[bucket])
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
            info["start_x"] = info.get("x_pos", 0)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.frame += 1
        alive = not (terminated or info.get("is_dying") or info.get("is_dead") or info.get("flag_get"))
        if alive and self.frame % self.every == 0:
            self.recent.append(self.env.unwrapped.dump_state())
            bucket = int(info.get("x_pos", 0)) // self.spacing
            if bucket > 0 and bucket not in self.states and len(self.recent) == self.recent.maxlen:
                self.states[bucket] = self.recent[0]
        return obs, reward, terminated, truncated, info


class MultiLevelEnv(gym.Env):
    """One env that plays many levels: each episode picks a level by weight. `set_level_weights` lets the
    trainer give more practice to the levels the shared model is worst at (prioritised level sampling)."""

    def __init__(self, levels: list[str], **env_kwargs):
        self.levels = levels
        self.envs = {lv: make_env(lv, **env_kwargs) for lv in levels}
        first = self.envs[levels[0]]
        self.observation_space, self.action_space = first.observation_space, first.action_space
        self.weights = np.ones(len(levels)) / len(levels)
        self.current = first

    def set_level_weights(self, weights):
        w = np.asarray(weights, dtype=np.float64)
        self.weights = w / w.sum()

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        level = self.levels[int(self.np_random.choice(len(self.levels), p=self.weights))]
        self.current = self.envs[level]
        return self.current.reset(seed=None if seed is None else seed + len(level))

    def step(self, action):
        return self.current.step(action)

    @property
    def raw_frame(self):
        return self.current.get_wrapper_attr("raw_frame")

    def close(self):
        for env in self.envs.values():
            env.close()


class StickyActions(gym.Wrapper):
    """With probability p, each emulator frame repeats the previous action instead of the new one
    (as in the Arcade Learning Environment). Exact frame-perfect timing can't be memorised."""

    def __init__(self, env, p: float = 0.25):
        super().__init__(env)
        self.p, self.last = p, 0

    def reset(self, **kwargs):
        self.last = 0
        return self.env.reset(**kwargs)

    def step(self, action):
        if self.np_random.random() >= self.p:
            self.last = action
        return self.env.step(self.last)


class NoopReset(gym.Wrapper):
    """Start every episode after 0..noop_max random no-op steps, so episodes don't all begin identically."""

    def __init__(self, env, noop_max: int = 30):
        super().__init__(env)
        self.noop_max = noop_max

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        for _ in range(int(self.np_random.integers(0, self.noop_max + 1))):
            obs, _, terminated, truncated, info = self.env.step(0)
            if terminated or truncated:
                obs, info = self.env.reset()
        return obs, info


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


class TileFrame(gym.ObservationWrapper):
    """MarI/O-style symbolic view read from NES RAM instead of pixels: solid tiles, enemies and Mario drawn as
    flat shapes on a black canvas, resized to size x size (uint8). Backgrounds, palettes and decorations
    differ between worlds but the tile layout does not, so this view should transfer to unseen levels far
    better. Same shape as ProcessFrame, so every network, the frame bank and the visualizer work unchanged."""

    EMPTY, SOLID, MARIO, ENEMY = 0, 110, 180, 255

    def __init__(self, env, size: int = 84):
        super().__init__(env)
        self.size = size
        self.observation_space = gym.spaces.Box(0, 255, (size, size), np.uint8)

    def observation(self, obs):
        ram = self.env.unwrapped.ram
        mario_x = int(ram[0x6D]) * 256 + int(ram[0x86])
        cam_x = mario_x - int(ram[0x3AD])
        canvas = np.zeros((208, 256), np.uint8)  # playfield below the HUD: 13 rows of 16 px
        first = cam_x // 16
        for bx in range(first, first + 17):
            page, col = (bx // 16) % 2, bx % 16
            base = 0x500 + page * 208 + col
            tiles = ram[base: base + 208: 16]  # the 13 rows of this column
            x0, x1 = max(bx * 16 - cam_x, 0), max(bx * 16 - cam_x + 16, 0)
            for r in np.nonzero(tiles)[0]:
                canvas[r * 16:(r + 1) * 16, x0:x1] = self.SOLID
        for i in range(5):  # enemy slots
            if ram[0x0F + i] and ram[0xB6 + i] == 1:
                ex = int(ram[0x6E + i]) * 256 + int(ram[0x87 + i]) - cam_x
                ey = int(ram[0xCF + i]) - 32 + 8
                if -16 < ex < 256:
                    canvas[max(ey, 0):max(ey + 16, 0), max(ex, 0):max(ex + 16, 0)] = self.ENEMY
        if ram[0xB5] == 1:  # Mario is on screen vertically
            mx, my = int(ram[0x3AD]), int(ram[0xCE]) - 32 + 8
            tall = 32 if ram[0x754] == 0 else 16  # 0x754 == 0 -> big Mario
            canvas[max(my + 16 - tall, 0):max(my + 16, 0), mx:mx + 16] = self.MARIO
        return cv2.resize(canvas, (self.size, self.size), interpolation=cv2.INTER_AREA)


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
        self.start_x = info.get("start_x", info.get("x_pos", 0))
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self.ret += reward
        self.max_x = max(self.max_x, info.get("x_pos", 0))
        self.length += 1
        info["raw_reward"] = reward
        if terminated or truncated:
            info["ep_return"] = self.ret
            info["ep_max_x"] = self.max_x
            info["ep_flag"] = bool(info.get("flag_get", False))
            info["ep_len"] = self.length
            info["ep_level"] = ALL_LEVELS.index(self.level)
            info["ep_start_x"] = self.start_x
        return obs, reward, terminated, truncated, info


class FinishShaping(gym.Wrapper):
    """MarI/O-style shaping (fitness = distance - time, +bonus for finishing): a bonus when the flag is
    reached and a small penalty per agent step, so the fastest finishing run earns the most.
    Only the learning signal changes; EpisodeStats still logs the game reward."""

    def __init__(self, env, flag_bonus: float = 0.0, step_penalty: float = 0.0):
        super().__init__(env)
        self.flag_bonus, self.step_penalty = flag_bonus, step_penalty

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        reward -= self.step_penalty
        if info.get("flag_get"):
            reward += self.flag_bonus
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
    flag_bonus: float = 0.0,
    step_penalty: float = 0.0,
    sticky: float = 0.0,
    noop_max: int = 0,
    savestate_prob: float = 0.0,
    obs: str = "pixels",
) -> gym.Env:
    """reward="d2" (default) uses the D2 / proposal reward; reward="env" keeps the library's reward."""
    env = gym.make(f"SuperMarioBros-{level}-v0", render_mode=render_mode)
    env = JoypadSpace(env, ACTIONS)
    if savestate_prob:
        env = SavestateStarts(env, savestate_prob)
    if reward == "d2":
        env = D2Reward(env)
    elif reward != "env":
        raise ValueError(f"unknown reward {reward!r} (use 'd2' or 'env')")
    if sticky:
        env = StickyActions(env, sticky)
    env = MaxAndSkip(env, skip)
    if noop_max:
        env = NoopReset(env, noop_max)
    env = EpisodicLife(env)
    env = NoProgressTimeout(env, patience, max_steps)
    env = EpisodeStats(env, level)
    if flag_bonus or step_penalty:
        env = FinishShaping(env, flag_bonus, step_penalty)
    if obs == "tiles":
        env = TileFrame(env)
    elif obs == "pixels":
        env = ProcessFrame(env, crop_hud=crop_hud)
    else:
        raise ValueError(f"unknown obs {obs!r} (use 'pixels' or 'tiles')")
    env = FrameStack(env, history)
    if scale_reward:
        env = RewardScale(env)
    return env


def make_vec_env(levels: list[str], num_envs: int, asynchronous: bool = True, mix_levels: bool = False,
                 **env_kwargs):
    """Vectorized envs that auto-reset in the same step. By default worker i always plays
    levels[i % len(levels)]; with mix_levels every worker can play every level (MultiLevelEnv)."""
    if mix_levels:
        fns = [functools.partial(MultiLevelEnv, levels, **env_kwargs) for _ in range(num_envs)]
    else:
        fns = [functools.partial(make_env, levels[i % len(levels)], **env_kwargs) for i in range(num_envs)]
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
            "return": float(source["ep_return"][i]),
            "max_x": float(source["ep_max_x"][i]),
            "flag": bool(source["ep_flag"][i]),
            "length": int(source["ep_len"][i]),
            "level": ALL_LEVELS[int(source["ep_level"][i])],
            "start_x": float(source["ep_start_x"][i]),
        }


def final_observations(infos: dict, next_obs: np.ndarray, dones: np.ndarray) -> np.ndarray:
    """Return the true last observation for envs that auto-reset this step."""
    out = next_obs.copy()
    if dones.any() and "final_obs" in infos:
        for i in np.flatnonzero(dones):
            if infos.get("_final_obs", dones)[i]:
                out[i] = infos["final_obs"][i]
    return out
