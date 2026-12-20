# MarioMind: Curiosity-Driven, Memory-Augmented PPO Agent for Super Mario Bros

CS495 Deep Learning, Fall 2026 (Theme 4: Robotics, Simulation & Gaming AI).
Team: Skander Bedoui, Rami Riahi, Mohamed Aymen Hassini, Mohamed Lassad Boubarma.

MarioMind learns to play Super Mario Bros from raw game frames only. It is a **PPO actor-critic** with a
**CNN encoder**, a **causal Transformer over the last 16 frames** and an **ICM curiosity module**, written and
trained from scratch in **PyTorch**. Baselines: random agent, DQN, a CNN-only PPO and Stable-Baselines3 PPO.

## How the repo maps to the proposal

| Proposal item | Where |
|---|---|
| Data from `gym-super-mario-bros`, frames + rewards collected while playing | `envs.py` |
| Preprocessing: grayscale, 84x84, frame skip, frame stack (+ flicker max-pool, HUD crop, stuck timeout, reward/15 from D2) | `envs.py` |
| Split by level: train 1-1/1-2/1-3, val 1-4, unseen test 2-1/3-1/4-1 | `envs.SPLITS` |
| CNN reads the frames | `networks.nature_cnn` |
| Transformer remembers the last 16 frames | `networks.TransformerActorCritic` |
| Actor-critic + PPO | `train_ppo.py` |
| Curiosity module (ICM) | `networks.ICM`, `train_ppo.py --icm` |
| Baselines: random, DQN, library PPO (SB3) | `evaluate.py --checkpoint random`, `train_dqn.py`, `train_sb3.py` |
| Metrics: completion rate, distance reached, training speed | `evaluate.py`, `episodes.csv`/`updates.csv` (`sps`) |
| Gradio demo of the agent playing live | `app.py` |
| See how the model sees the game | `watch.py` |

## Setup

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

A GPU is strongly recommended for the Transformer (on CPU it runs at about 25 steps/s, CNN PPO about 200).
On Colab use `colab_train.ipynb`.

## Train

```powershell
python train_ppo.py --arch transformer --icm --steps 3000000 --run-name mariomind
python train_ppo.py --arch cnn --steps 3000000 --run-name ppo_cnn
python train_ppo.py --arch transformer --steps 3000000 --run-name ppo_transformer
python train_ppo.py --arch cnn --icm --steps 3000000 --run-name ppo_cnn_icm
python train_dqn.py --steps 1000000 --run-name dqn
python train_sb3.py --steps 3000000 --run-name sb3_ppo
```

Each run writes `runs/<name>/config.json`, `episodes.csv` (one row per episode), `updates.csv` (losses,
entropy, KL, curiosity, steps/s, validation score), and `checkpoints/best.pt` (best on the validation level
1-4) and `checkpoints/last.pt`. Continue a run with `--resume runs/<name>/checkpoints/last.pt`.
`--levels 1-1` trains on one level only (the first objective: complete World 1-1).

## Evaluate and compare

```powershell
python evaluate.py --checkpoint runs/mariomind/checkpoints/best.pt --levels all --episodes 10
python evaluate.py --checkpoint random --levels all --episodes 10
python evaluate.py --checkpoint runs/sb3_ppo/model.zip --levels all --episodes 10
python compare_results.py runs/mariomind/evaluation/summary.json runs/ppo_cnn/evaluation/summary.json runs/dqn/evaluation/summary.json runs/sb3_ppo/evaluation/summary.json runs/random/evaluation/summary.json
python plot_results.py runs/mariomind runs/ppo_cnn
```

The test levels are never used for training or checkpoint selection, so the `test` row measures generalization.

## See how the model sees the game

```powershell
python watch.py --checkpoint runs/mariomind/checkpoints/best.pt --level 1-1
```

The network is drawn on top of the gameplay:

* **model input**: the 84x84 grayscale frame the network actually receives (HUD cropped), with a saliency
  heat map of the pixels that most change the chosen action's score; the most salient cells are boxed.
* **hidden nodes**: the units that most influence the decision (darker = more active).
* **outputs**: one box per action, filled by its probability; the chosen action is blue.
* **lines**: green pushes an action up, red pushes it down.
* **memory strip**: the frames the model remembers; for the Transformer, the bars show how much the newest
  frame attends to each past frame.
* **banner**: return, distance, the critic's value estimate and the curiosity bonus.

Keys: `space` pause, `n` step, `s` heat map on/off, `g` greedy/sampled, `+`/`-` speed, `q` quit.
`--save play.mp4 --headless` records a video instead of opening a window. Use `--checkpoint random` to try it
before training. The same view runs in the browser with `python app.py`.

## Files

| File | Purpose |
|---|---|
| `envs.py` | env creation, wrappers, level split, vectorized envs |
| `networks.py` | CNN / Transformer actor-critics, ICM, DQN Q-network |
| `agents.py` | checkpoint save/load, one interface for every agent, `inspect()` for the visualizer |
| `train_ppo.py` | PPO (+Transformer, +ICM) |
| `train_dqn.py`, `train_sb3.py` | baselines |
| `evaluate.py`, `compare_results.py`, `plot_results.py` | metrics, tables, curves |
| `vision.py`, `watch.py`, `app.py` | model-vision renderer, desktop viewer, Gradio demo |

## References

1. J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017. https://arxiv.org/abs/1707.06347
2. D. Pathak et al., "Curiosity-driven Exploration by Self-supervised Prediction," ICML 2017. https://arxiv.org/abs/1705.05363
3. A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017. https://arxiv.org/abs/1706.03762
4. V. Mnih et al., "Human-level control through deep reinforcement learning," Nature 518, 2015.
5. H. van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning," AAAI 2016.
6. K. Simonyan et al., "Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps," 2013.
7. Kautenja, gym-super-mario-bros. https://github.com/Kautenja/gym-super-mario-bros
