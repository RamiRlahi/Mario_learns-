# Mario nhebou nrodouh sentient AI 🍄🎮

Reinforcement learning environment setup and preprocessing pipeline for **Super Mario Bros** on the NES using [Gymnasium](https://gymnasium.farama.org/) and [gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros).

---

## 📁 Project Structure

```text
Mario-ai/
├── test_env.py      # Quick test script: runs random actions and renders the game window
├── wrappers.py      # RL preprocessing wrappers (grayscale, resize, frame-stack, frame-skip)
├── README.md        # Project documentation
└── .venv/           # Python virtual environment
```

---

## 🚀 Getting Started

### 1. Activate the Virtual Environment

On Windows (PowerShell):
```powershell
.\.venv\Scripts\Activate.ps1
```

Or on Command Prompt:
```cmd
.\.venv\Scripts\activate.bat
```

### 2. Run the Environment Test

Test that the NES emulator, Gymnasium interface, and visual display work correctly:

```powershell
python test_env.py
```

- Mario will appear in a separate window and perform random actions for 1,000 steps.
- Press **Ctrl+C** in the terminal to stop at any time.

---

## 🕹️ Controls & Action Space

The raw NES controller has 256 potential button combinations. Using `JoypadSpace` with `SIMPLE_MOVEMENT` reduces this to **7 discrete actions**:

| Action ID | Buttons Pressed | Description |
|-----------|-----------------|-------------|
| `0` | `NOOP` | Do nothing |
| `1` | `Right` | Walk right |
| `2` | `Right + A` | Jump right |
| `3` | `Right + B` | Run right |
| `4` | `Right + A + B` | Speed jump right |
| `5` | `A` | Jump up |
| `6` | `Left` | Walk left |

---

## 🧠 Preprocessing Pipeline (`wrappers.py`)

For training Reinforcement Learning algorithms (such as DQN or PPO), raw `(240, 256, 3)` RGB frames are preprocessed to improve sample efficiency:

1. **Frame Skip (`skip=4`)**: Repeats each action across 4 frames, accumulating the reward and speeding up training.
2. **Grayscale**: Converts RGB images to single-channel luminance, removing color noise.
3. **Resize (`84x84`)**: Downsamples frames from `(240, 256)` to `(84, 84)`.
4. **Frame Stack (`stack_size=4`)**: Stacks the last 4 frames into shape `(4, 84, 84)`, allowing the agent to infer Mario's velocity, jumping direction, and enemy movement.

### Usage in Code

```python
from wrappers import make_mario_env

# Create fully wrapped training environment
env = make_mario_env(env_id="SuperMarioBros-v0", skip=4, stack_size=4)

obs, info = env.reset()
print("Observation shape:", obs.shape)  # -> (4, 84, 84)
```

---

## 🛠️ Requirements & Notes

- **Python**: 3.10+ (compatible with Python 3.14)
- **Key Libraries**: `gymnasium`, `gym-super-mario-bros`, `nes-py`, `opencv-python`, `numpy`
- **Display Renderer**: Uses an OpenCV (`cv2`) backend fallback for seamless window rendering on modern Python and Windows versions.

