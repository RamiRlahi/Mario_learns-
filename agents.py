"""Load any MarioMind checkpoint (PPO / PPO+ICM / DQN / SB3 / random) behind one interface."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from envs import ACTIONS
from networks import ICM, QNetwork, build_policy, pick_device

N_ACTIONS = len(ACTIONS)


def save_checkpoint(path: Path, algo: str, model, config: dict, step: int, icm=None, extra=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "algo": algo,
        "arch": model.arch,
        "history": model.history,
        "n_actions": N_ACTIONS,
        "state_dict": model.state_dict(),
        "icm_state_dict": icm.state_dict() if icm is not None else None,
        "config": config,
        "step": step,
        **(extra or {}),
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


class Agent:
    """Wraps a network. `act` picks an action; `inspect` also returns what the network 'sees'."""

    def __init__(self, name: str, algo: str, model=None, icm=None, history: int = 4, device="cpu", config=None):
        self.name, self.algo, self.model, self.icm = name, algo, model, icm
        self.history, self.device, self.config = history, torch.device(device), config or {}
        self.rng = np.random.default_rng()

    @property
    def is_random(self):
        return self.model is None

    def _tensor(self, obs):
        return torch.as_tensor(np.asarray(obs)[None], device=self.device)

    def _probs(self, out):
        if self.algo == "dqn":
            q = out
            return torch.softmax(q / 0.1, -1), q  # sharpened softmax of Q, for display only
        return torch.softmax(out, -1), out

    @torch.no_grad()
    def act(self, obs, greedy: bool = True) -> int:
        if self.is_random:
            return int(self.rng.integers(N_ACTIONS))
        if self.algo == "sb3":
            action, _ = self.model.predict(np.asarray(obs), deterministic=greedy)
            return int(action)
        out = self.model(self._tensor(obs))
        logits = out if self.algo == "dqn" else out[0]
        if self.algo == "dqn" and not greedy and self.rng.random() < 0.05:  # same epsilon as at the end of training;
            return int(self.rng.integers(N_ACTIONS))                         # without it every game is identical
        if greedy or self.algo == "dqn":
            return int(logits.argmax(-1))
        return int(torch.distributions.Categorical(logits=logits).sample())

    def inspect(self, obs, greedy: bool = True, saliency: bool = True) -> dict:
        """Action, probabilities, value, hidden features, attention and an input-saliency map."""
        if self.is_random or self.algo == "sb3":
            action = self.act(obs, greedy)
            probs = np.full(N_ACTIONS, 1 / N_ACTIONS, np.float32)
            return {"action": action, "probs": probs, "value": None, "features": None, "head": None,
                    "attention": None, "saliency": None}
        x = self._tensor(obs).float().requires_grad_(saliency)
        with torch.set_grad_enabled(saliency):
            out = self.model(x, return_details=True)
            head_out, value, details = out
            probs, scores = self._probs(head_out)
            if greedy or self.algo == "dqn":
                action = int(scores.argmax(-1))
            else:
                action = int(torch.distributions.Categorical(probs=probs).sample())
            sal = None
            if saliency:
                scores[0, action].backward()
                sal = x.grad[0].abs().amax(0).cpu().numpy()  # (H, W): max over the stacked frames
                sal = sal / (sal.max() + 1e-8)
        head = self.model.head if self.algo == "dqn" else self.model.actor
        attention = details.get("attention")
        if attention:
            attention = [a[0].detach().cpu().numpy() for a in attention if a is not None]
        return {
            "action": action,
            "probs": probs[0].detach().cpu().numpy(),
            "value": float(value[0].detach()) if value is not None else None,
            "features": details["features"][0].detach().cpu().numpy(),
            "head": head.weight.detach().cpu().numpy(),
            "attention": attention,
            "saliency": sal,
        }

    @torch.no_grad()
    def curiosity(self, obs, next_obs, action) -> float | None:
        if self.icm is None:
            return None
        r, _, _ = self.icm(self._tensor(obs), self._tensor(next_obs),
                           torch.tensor([action], device=self.device))
        eta = float(self.config.get("icm_eta", 0.05))
        return min(1.0, eta * float(r[0]))  # same scaling/clamp as the training bonus


def load_agent(path: str | Path | None, device: str = "auto") -> Agent:
    if path is None or str(path) == "random":
        return Agent("random", "random")
    path = Path(path)
    dev = pick_device(device)
    if path.suffix == ".zip":
        from stable_baselines3 import PPO

        model = PPO.load(path, device=str(dev))
        history = int(model.observation_space.shape[0])
        return Agent(f"sb3:{path.stem}", "sb3", model, history=history, device=dev)
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    if ckpt["algo"] == "dqn":
        model = QNetwork(ckpt["n_actions"], ckpt["history"])
    else:
        model = build_policy(ckpt["arch"], ckpt["n_actions"], ckpt["history"])
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev).eval()
    icm = None
    if "error_scale" in (ckpt.get("icm_state_dict") or {}):  # older ICM checkpoints have a diverged, unusable bonus
        icm = ICM(ckpt["n_actions"]).to(dev).eval()
        icm.load_state_dict(ckpt["icm_state_dict"])
    name = f"{ckpt['algo']}-{ckpt['arch']}" + ("+icm" if icm is not None else "")
    return Agent(name, ckpt["algo"], model, icm, ckpt["history"], dev, ckpt.get("config"))
