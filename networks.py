"""PyTorch networks for MarioMind (all trained from scratch).

* CNNActorCritic        - Nature-DQN CNN over a 4-frame stack, actor + critic heads (PPO baseline).
* TransformerActorCritic- shared CNN per frame -> token, causal Transformer over the last 16 frames.
* ICM                   - Intrinsic Curiosity Module (inverse + forward model), Pathak et al. 2017.
* QNetwork              - Nature-DQN Q-network (DQN baseline, Double-DQN target).

Every policy network exposes `forward(obs, return_details=False)`; with details it also returns the
feature vector fed to the heads and (for the Transformer) the attention maps, which `vision.py` draws.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _init(module: nn.Module, gain: float = math.sqrt(2)):
    for m in module.modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.orthogonal_(m.weight, gain)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return module


def nature_cnn(in_channels: int, out_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_channels, 32, 8, 4), nn.ReLU(),
        nn.Conv2d(32, 64, 4, 2), nn.ReLU(),
        nn.Conv2d(64, 64, 3, 1), nn.ReLU(),
        nn.Flatten(), nn.Linear(64 * 7 * 7, out_dim), nn.ReLU(),
    )


class CNNActorCritic(nn.Module):
    arch = "cnn"

    def __init__(self, n_actions: int, history: int = 4, feature_dim: int = 512):
        super().__init__()
        self.history = history
        self.encoder = _init(nature_cnn(history, feature_dim))
        self.actor = nn.Linear(feature_dim, n_actions)
        self.critic = nn.Linear(feature_dim, 1)
        _init(self.actor, 0.01)
        _init(self.critic, 1.0)

    def forward(self, obs, return_details: bool = False):
        h = self.encoder(obs.float() / 255.0)
        logits, value = self.actor(h), self.critic(h).squeeze(-1)
        if return_details:
            return logits, value, {"features": h}
        return logits, value


class CausalBlock(nn.Module):
    """Pre-norm Transformer block that can return its attention weights."""

    def __init__(self, d_model: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d_model, d_model)
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask, need_weights: bool = False):
        y = self.norm1(x)
        y, weights = self.attn(y, y, y, attn_mask=mask, need_weights=need_weights, average_attn_weights=True)
        x = x + self.dropout(y)
        x = x + self.dropout(self.mlp(self.norm2(x)))
        return x, weights


class TransformerActorCritic(nn.Module):
    """Each frame -> CNN token; causal attention over the last `history` frames; heads on the newest token."""

    arch = "transformer"

    def __init__(self, n_actions: int, history: int = 16, d_model: int = 256, layers: int = 2,
                 heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.history = history
        self.frame_encoder = _init(nature_cnn(1, d_model))
        self.position = nn.Parameter(torch.zeros(1, history, d_model))
        nn.init.normal_(self.position, std=0.02)
        self.blocks = nn.ModuleList(CausalBlock(d_model, heads, dropout) for _ in range(layers))
        self.norm = nn.LayerNorm(d_model)
        self.actor = nn.Linear(d_model, n_actions)
        self.critic = nn.Linear(d_model, 1)
        _init(self.actor, 0.01)
        _init(self.critic, 1.0)
        mask = torch.triu(torch.ones(history, history, dtype=torch.bool), diagonal=1)
        self.register_buffer("causal_mask", mask, persistent=False)

    def encode_frames(self, frames):
        """(..., H, W) uint8 frames -> (..., d_model) tokens. Lets callers encode each frame only once."""
        lead, (h, w) = frames.shape[:-2], frames.shape[-2:]
        tokens = self.frame_encoder(frames.reshape(-1, 1, h, w).float() / 255.0)
        return tokens.reshape(*lead, -1)

    def forward(self, obs, return_details: bool = False):
        return self.forward_tokens(self.encode_frames(obs), return_details)

    def forward_tokens(self, tokens, return_details: bool = False):
        t = tokens.shape[1]
        x = tokens + self.position[:, -t:]
        attention = []
        for block in self.blocks:
            x, weights = block(x, self.causal_mask[:t, :t], need_weights=return_details)
            attention.append(weights)
        last = self.norm(x[:, -1])
        logits, value = self.actor(last), self.critic(last).squeeze(-1)
        if return_details:
            return logits, value, {"features": last, "attention": attention}
        return logits, value


class ICM(nn.Module):
    """Intrinsic Curiosity Module. Works on the last 4 frames of an observation.

    Features are layer-normalized and the forward error is averaged over them. Without this nothing bounds
    the feature scale: the error grows without limit and the bonus saturates at its cap.
    The intrinsic reward is that error relative to its recent average (`error_scale`), so a typical step
    gives about 1 and an unusually surprising one gives more, however small the raw error becomes.
    """

    def __init__(self, n_actions: int, frames: int = 4, beta: float = 0.2):
        super().__init__()
        self.n_actions, self.frames, self.beta = n_actions, frames, beta
        layers, ch = [], frames
        for _ in range(4):
            layers += [nn.Conv2d(ch, 32, 3, 2, 1), nn.ELU()]
            ch = 32
        self.phi = nn.Sequential(*layers, nn.Flatten())  # 84 -> 6x6x32 = 1152
        feat = 32 * 6 * 6
        self.inverse = nn.Sequential(nn.Linear(2 * feat, 256), nn.ReLU(), nn.Linear(256, n_actions))
        self.forward_model = nn.Sequential(nn.Linear(feat + n_actions, 256), nn.ReLU(), nn.Linear(256, feat))
        self.register_buffer("error_scale", torch.tensor(0.0))  # saved in checkpoints, used by the viewer

    @torch.no_grad()
    def normalize(self, reward, decay: float = 0.95):
        """Update the running error scale from one rollout of `forward` rewards and rescale them to it."""
        old = self.error_scale.clone()
        error = reward * (old if old > 0 else 1.0)
        self.error_scale.copy_(decay * old + (1 - decay) * error.mean() if old > 0 else error.mean())
        return error / self.error_scale.clamp(min=1e-8)

    def _encode(self, obs):
        phi = self.phi(obs[:, -self.frames:].float() / 255.0)
        return F.layer_norm(phi, phi.shape[1:])

    def forward(self, obs, next_obs, actions):
        """Return (intrinsic reward per sample, inverse loss, forward loss)."""
        phi, phi_next = self._encode(obs), self._encode(next_obs)
        one_hot = F.one_hot(actions, self.n_actions).float()
        pred_next = self.forward_model(torch.cat([phi, one_hot], 1))
        forward_error = 0.5 * (pred_next - phi_next.detach()).pow(2).mean(1)
        inverse_logits = self.inverse(torch.cat([phi, phi_next], 1))
        inverse_loss = F.cross_entropy(inverse_logits, actions)
        scale = self.error_scale if self.error_scale > 0 else 1.0
        return forward_error.detach() / scale, inverse_loss, forward_error.mean()

    def loss(self, obs, next_obs, actions):
        _, inverse_loss, forward_loss = self(obs, next_obs, actions)
        return (1 - self.beta) * inverse_loss + self.beta * forward_loss, inverse_loss, forward_loss


class QNetwork(nn.Module):
    arch = "cnn"

    def __init__(self, n_actions: int, history: int = 4, feature_dim: int = 512):
        super().__init__()
        self.history = history
        self.encoder = _init(nature_cnn(history, feature_dim))
        self.head = nn.Linear(feature_dim, n_actions)
        _init(self.head, 1.0)

    def forward(self, obs, return_details: bool = False):
        h = self.encoder(obs.float() / 255.0)
        q = self.head(h)
        if return_details:
            return q, q.max(-1).values, {"features": h}
        return q


def build_policy(arch: str, n_actions: int, history: int | None = None) -> nn.Module:
    if arch == "cnn":
        return CNNActorCritic(n_actions, history or 4)
    if arch == "transformer":
        return TransformerActorCritic(n_actions, history or 16)
    raise ValueError(f"unknown architecture {arch!r}")


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    import random

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
