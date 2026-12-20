"""Draw "how the model sees the game": the network overlaid on the gameplay frame.

Layout (inspired by classic neuro-evolution Mario visualizers):
  * top banner      - agent, level, step, return, distance, critic value, curiosity bonus
  * input box       - the 84x84 grayscale frame the network actually receives, with a saliency heat map
                      (which pixels change the chosen action's score the most); the most salient cells are boxed
  * hidden nodes    - the most influential units of the layer that feeds the action head (brightness = activation)
  * output nodes    - one per controller action, filled by probability; the chosen one is highlighted
  * connections     - input cell -> hidden unit (salient cells) and hidden unit -> action
                      (green = pushes the action up, red = pushes it down, brighter = stronger)
  * memory strip    - the frames in the model's history; for the Transformer the bar under each frame is how
                      much the newest frame attends to it
"""

from __future__ import annotations

import cv2
import numpy as np

from envs import ACTION_NAMES

GREEN, RED, WHITE, BLACK = (40, 190, 40), (40, 40, 210), (255, 255, 255), (0, 0, 0)
BLUE, GRAY = (230, 90, 30), (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX
PRETTY = {"NOOP": "Wait", "right": "Right", "right+A": "Right+Jump", "right+B": "Right+Run",
          "right+A+B": "Run+Jump", "A": "Jump", "left": "Left"}


def _text(img, s, org, scale=0.55, color=BLACK, thick=1):
    cv2.putText(img, s, org, FONT, scale, WHITE if color == BLACK else BLACK, thick + 2, cv2.LINE_AA)
    cv2.putText(img, s, org, FONT, scale, color, thick, cv2.LINE_AA)


def _blend_rect(img, p1, p2, color, alpha):
    x1, y1 = max(p1[0], 0), max(p1[1], 0)
    x2, y2 = min(p2[0], img.shape[1]), min(p2[1], img.shape[0])
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(color) * alpha).astype(np.uint8)


class VisionRenderer:
    def __init__(self, scale: int = 3, hidden_nodes: int = 10, salient_cells: int = 8, grid: int = 12):
        self.s, self.k, self.n_cells, self.grid = scale, hidden_nodes, salient_cells, grid
        self.W, self.H = 256 * scale, 240 * scale
        self.strip_h = 104  # memory strip height

    def _hidden_pos(self, unit: int, rank: int, total: int) -> tuple[int, int]:
        # Stable-ish layout: x jitter from the unit id, y from its rank, so nodes don't jump around.
        rng = np.random.default_rng(unit)
        x = int(self.W * (0.40 + 0.22 * rng.random()))
        y = int(self.H * (0.24 + 0.34 * (rank + 0.5) / max(1, total)))
        return x, y

    def render(self, raw_rgb, obs, view: dict, hud: dict, show_saliency: bool = True) -> np.ndarray:
        W, H = self.W, self.H
        game = cv2.resize(cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2BGR), (W, H), interpolation=cv2.INTER_NEAREST)
        canvas = np.full((H + self.strip_h, W, 3), 245, np.uint8)
        canvas[:H] = game
        lines = np.zeros_like(canvas)

        # ---- banner -------------------------------------------------------------------------------
        _blend_rect(canvas, (0, 0), (W, 62), WHITE, 1.0)
        _text(canvas, f"{hud.get('agent', '')}   level {hud.get('level', '?')}   episode {hud.get('episode', 1)}"
                      f"   step {hud.get('step', 0)}", (12, 24), 0.62)
        val = view.get("value")
        cur = hud.get("curiosity")
        line2 = (f"Return: {hud.get('return', 0):.0f}   Max x: {hud.get('max_x', 0):.0f}"
                 + (f"   Value: {val:+.2f}" if val is not None else "")
                 + (f"   Curiosity: {cur:.3f}" if cur is not None else ""))
        _text(canvas, line2, (12, 50), 0.62)

        # ---- input box: what the network receives -------------------------------------------------
        box = int(W * 0.24)
        bx, by = int(W * 0.06), int(H * 0.17)
        latest = obs[-1]
        inp = cv2.cvtColor(cv2.resize(latest, (box, box), interpolation=cv2.INTER_NEAREST), cv2.COLOR_GRAY2BGR)
        sal = view.get("saliency")
        cells = []
        if sal is not None:
            sal = cv2.GaussianBlur(sal, (0, 0), 1.5)
            sal = sal / (sal.max() + 1e-8)
            heat = cv2.resize(sal, (box, box), interpolation=cv2.INTER_LINEAR)
            if show_saliency:
                colored = cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET)
                alpha = np.clip((heat[..., None] - 0.3) / 0.4, 0, 0.6)
                inp = (inp * (1 - alpha) + colored * alpha).astype(np.uint8)
            g = self.grid
            c = sal.shape[0] // g
            pooled = sal[: c * g, : c * g].reshape(g, c, g, c).mean((1, 3))
            order = np.argsort(pooled.ravel())[::-1][: self.n_cells]
            top = pooled.ravel()[order[0]] + 1e-8
            cells = [(i // g, i % g, pooled.ravel()[i] / top) for i in order]
        canvas[by:by + box, bx:bx + box] = (0.82 * inp + 0.18 * 200).astype(np.uint8)
        cv2.rectangle(canvas, (bx - 1, by - 1), (bx + box, by + box), BLACK, 2)
        _text(canvas, "model input (84x84)", (bx, by - 8), 0.45)
        cell_px = box / self.grid
        cell_centers = []
        for r, c, strength in cells:
            x1, y1 = int(bx + c * cell_px), int(by + r * cell_px)
            cv2.rectangle(canvas, (x1, y1), (int(x1 + cell_px), int(y1 + cell_px)), WHITE, 1)
            cell_centers.append(((int(x1 + cell_px / 2), int(y1 + cell_px / 2)), strength))

        # ---- output nodes ---------------------------------------------------------------------------
        probs = np.asarray(view["probs"])
        ox, oy, step_y = int(W * 0.80), int(H * 0.20), int(H * 0.055)
        out_pos = []
        for a, name in enumerate(ACTION_NAMES):
            y = oy + a * step_y
            out_pos.append((ox, y))
            p = float(probs[a])
            sz = 9
            _blend_rect(canvas, (ox - sz, y - sz), (ox + sz, y + sz), WHITE, 1.0)
            fill = int(255 * (1 - p))
            cv2.rectangle(canvas, (ox - sz + 2, y - sz + 2), (ox + sz - 2, y + sz - 2), (fill, fill, fill), -1)
            cv2.rectangle(canvas, (ox - sz, y - sz), (ox + sz, y + sz), BLACK, 1)
            chosen = a == view["action"]
            _text(canvas, f"{PRETTY.get(name, name)} {p:.0%}", (ox + sz + 6, y + 6), 0.5,
                  BLUE if chosen else BLACK, 2 if chosen else 1)

        # ---- hidden nodes + connections ------------------------------------------------------------
        feats, head = view.get("features"), view.get("head")
        if feats is not None and head is not None:
            contrib = head * feats[None, :]                      # (actions, units)
            chosen = view["action"]
            score = np.abs(contrib[chosen]) + 0.25 * np.abs(contrib).mean(0)
            units = np.argsort(score)[::-1][: self.k]
            units = units[np.argsort(-contrib[chosen, units])]   # strongest supporters on top
            act_max = np.abs(feats[units]).max() + 1e-8
            cmax = np.abs(contrib[:, units]).max() + 1e-8
            hidden_pos = [self._hidden_pos(int(u), r, len(units)) for r, u in enumerate(units)]
            for j, ((hx, hy), u) in enumerate(zip(hidden_pos, units)):  # input -> hidden (2 cells per unit)
                act = abs(feats[u]) / act_max
                for (cx, cy), strength in [cell_centers[(j + m) % len(cell_centers)] for m in range(2)] \
                        if cell_centers else []:
                    w = max(0.35, strength * act)
                    cv2.line(lines, (cx, cy), (hx, hy), tuple(int(v * w) for v in GREEN), 1, cv2.LINE_AA)
            for (hx, hy), u in zip(hidden_pos, units):           # hidden -> output (strongest links only)
                strongest = set(np.argsort(-np.abs(contrib[:, u]))[:2]) | {chosen}
                for a, (px, py) in enumerate(out_pos):
                    w = contrib[a, u] / cmax
                    if a not in strongest or abs(w) < 0.1:
                        continue
                    color = GREEN if w > 0 else RED
                    cv2.line(lines, (hx, hy), (px - 10, py), tuple(int(v * min(1, 0.35 + abs(w))) for v in color),
                             2 if a == chosen else 1, cv2.LINE_AA)
            mask = lines.any(-1)
            canvas[mask] = (0.25 * canvas[mask] + 0.75 * lines[mask]).astype(np.uint8)
            for (hx, hy), u in zip(hidden_pos, units):
                a = abs(feats[u]) / act_max
                shade = int(255 * (1 - a))
                cv2.rectangle(canvas, (hx - 6, hy - 6), (hx + 6, hy + 6), (shade, shade, shade), -1)
                cv2.rectangle(canvas, (hx - 6, hy - 6), (hx + 6, hy + 6), BLACK, 1)
        elif view.get("probs") is not None and hud.get("agent") == "random":
            _text(canvas, "random agent: no network", (int(W * 0.40), int(H * 0.40)), 0.55)

        # ---- memory strip ---------------------------------------------------------------------------
        self._memory_strip(canvas, obs, view.get("attention"), H)
        return canvas

    def _memory_strip(self, canvas, obs, attention, top):
        n = len(obs)
        W = self.W
        thumb = min(56, (W - 20) // n - 4)
        y = top + 8
        if attention:
            weights = attention[-1][-1]   # last layer, newest token's attention over the history
            label = "memory (oldest -> newest): how much the newest frame attends to each of the last %d frames" % n
        else:
            weights = None
            label = "memory (oldest -> newest): %d stacked frames fed to the network as channels" % n
        _text(canvas, label, (10, y + 12), 0.45)
        y += 20
        wmax = float(np.max(weights)) + 1e-8 if weights is not None else 1.0
        for i, frame in enumerate(obs):
            x = 10 + i * (thumb + 4)
            canvas[y:y + thumb, x:x + thumb] = cv2.cvtColor(cv2.resize(frame, (thumb, thumb)), cv2.COLOR_GRAY2BGR)
            cv2.rectangle(canvas, (x - 1, y - 1), (x + thumb, y + thumb), BLACK, 1)
            if weights is not None:
                w = float(weights[i] / wmax)
                cv2.rectangle(canvas, (x, y + thumb + 3), (x + max(1, int(thumb * w)), y + thumb + 11), BLUE, -1)
                cv2.rectangle(canvas, (x, y + thumb + 3), (x + thumb, y + thumb + 11), GRAY, 1)
                if w > 0.6:
                    cv2.rectangle(canvas, (x - 2, y - 2), (x + thumb + 1, y + thumb + 1), BLUE, 2)
