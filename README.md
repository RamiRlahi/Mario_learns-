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
| Reward exactly as in D2 (dx + clock penalty, -15 on death, clipped to [-15, 15]) | `envs.D2Reward` |
| Split by level: train 1-1/1-2/1-3, val 1-4, unseen test 2-1/3-1/4-1 | `envs.SPLITS` |
| CNN reads the frames | `networks.nature_cnn` |
| Transformer remembers the last 16 frames (one token per 84x84 frame, see note below) | `networks.TransformerActorCritic` |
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

On **Python 3.14 (Windows)** also run `pip install --no-deps pyglet==1.5.31` after the line above: nes-py
asks for pyglet<=1.5.21, which crashes on 3.14. Versions of the game stack are pinned in `requirements.txt`.

### Differences from the D2 notebook

* **Library versions.** D2 ran on gym 0.26.2 / gym-super-mario-bros 7.4.0 / nes-py 8.2.1. This repo uses
  gymnasium 1.4.0 / gym-super-mario-bros 9.1.0 / nes-py 9.0.1. Version 9 changed the built-in reward, so
  `envs.D2Reward` rebuilds the D2 reward; everything else in the pipeline is unchanged.
* **Transformer input.** D2 section 8 sketched 16 steps of 4-frame stacks. The model here uses 16 single
  frames, one CNN token per frame (64 emulator frames of memory); motion is read across tokens by attention.
* **PPO details.** Same hyperparameters as the D2 baseline, plus value clipping, a target-KL early stop
  (0.05), per-minibatch advantage normalization, and truncated episodes bootstrapped with V(last obs).
* **D2 checkpoint.** `checkpoints/ppo_baseline_1-1.pt` from the notebook uses other layer names and cannot be
  loaded by `agents.py`; retrain `ppo_cnn` instead.
* The D2 notebook itself is in `notebooks/`.

A GPU is strongly recommended for the Transformer (on CPU it runs at about 25 steps/s, CNN PPO about 200).
On Colab use `colab_train.ipynb`.

## Train

```powershell
python train_ppo.py --arch transformer --icm --steps 3000000 --run-name mariomind
python train_ppo.py --arch cnn --steps 3000000 --run-name ppo_cnn
python train_ppo.py --arch cnn --levels 1-1 --steps 3000000 --run-name ppo_cnn_1-1
python train_ppo.py --arch transformer --steps 3000000 --run-name ppo_transformer
python train_ppo.py --arch cnn --icm --steps 3000000 --run-name ppo_cnn_icm
python train_dqn.py --steps 3000000 --run-name dqn
python train_sb3.py --steps 3000000 --run-name sb3_ppo
```

Each run writes `runs/<name>/config.json`, `episodes.csv` (one row per episode), `updates.csv` (losses,
entropy, KL, curiosity, steps/s, validation score), and `checkpoints/best.pt` (best on the validation level
1-4) and `checkpoints/last.pt`. Continue a run with `--resume runs/<name>/checkpoints/last.pt`.
`--levels 1-1` trains on one level only (the first objective: complete World 1-1).

**Sharing trained models.** `.gitignore` keeps `best.pt`, `last.pt`, SB3 `model.zip`, the CSV logs,
`config.json` and `evaluation/` results of every run in git (TensorBoard, monitor files and videos stay
ignored). After a run finishes: `git add runs` / commit / push; on another PC `git pull` and use the
checkpoint directly with `watch.py`, `evaluate.py` or `app.py`.

## Evaluate and compare

```powershell
python evaluate.py --checkpoint runs/mariomind/checkpoints/best.pt --levels all --episodes 10
python evaluate.py --checkpoint random --levels all --episodes 10
python evaluate.py --checkpoint runs/sb3_ppo/model.zip --levels all --episodes 10
python compare_results.py runs/mariomind/evaluation/summary.json runs/ppo_cnn/evaluation/summary.json runs/dqn/evaluation/summary.json runs/sb3_ppo/evaluation/summary.json runs/random/evaluation/summary.json
python plot_results.py runs/mariomind runs/ppo_cnn
```

`plot_results.py` also prints the agent step of the first flag in training for each run (training speed).

The test levels are never used for training or checkpoint selection, so the `test` row measures generalization.

## Generalisation (against overfitting)

A general model should be judged on the unseen test levels (2-1, 3-1, 4-1). These options make memorising one
button sequence harder; all are off by default:

| Option | What it does |
|---|---|
| `--levels train_wide` | trains on 9 levels (every non-castle level of worlds 1-4 except val/test) instead of 3 |
| `--levels train_all --mix-levels` | one model, 25 levels (all except val/test and the maze castles 4-4, 7-4, 8-4); every env can play every level |
| `--prioritize` | levels the model is worst at are sampled more often (needs `--mix-levels`) |
| `--savestate-prob 0.5` | half the episodes resume from a remembered mid-level state, so late, hard sections get practice |
| `--sticky 0.25` | each emulator frame repeats the previous action with 25% chance (as in the Arcade Learning Environment) |
| `--noop-max 30` | every episode starts after 0-30 random no-op steps |
| `--aug-coef 0.1` | DrAC regulariser: policy and value must stay the same on shifted (±4 px), re-lit frames |
| `--weight-decay 1e-4` | AdamW weight decay |

```powershell
python train_ppo.py --arch transformer --icm --levels train_all --mix-levels --prioritize --savestate-prob 0.5 --sticky 0.25 --noop-max 30 --aug-coef 0.1 --weight-decay 1e-4 --steps 20000000 --run-name mariomind_general
python evaluate.py --checkpoint runs/mariomind_general/checkpoints/best.pt --levels all --episodes 10
```

A large gap between the `train` and `test` rows of `evaluate.py` means the model is overfitting. For a single-level
"perfect run" demo, the opposite is fine: fine-tune on one level with `--finetune <checkpoint> --levels 1-1
--flag-bonus 150 --step-penalty 1 --patience 60` (finish bonus and time penalty, as in MarI/O's fitness).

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
| `notebooks/MarioMind_D2_Dataset_Preprocessing.ipynb` | Deliverable 2: dataset, preprocessing, EDA, first baselines |
| `results/archive_tf_pilot/` | old TensorFlow DQN pilot (5,000 steps), kept for history only |

## References

1. J. Schulman et al., "Proximal Policy Optimization Algorithms," 2017. https://arxiv.org/abs/1707.06347
2. D. Pathak et al., "Curiosity-driven Exploration by Self-supervised Prediction," ICML 2017. https://arxiv.org/abs/1705.05363
3. A. Vaswani et al., "Attention Is All You Need," NeurIPS 2017. https://arxiv.org/abs/1706.03762
4. V. Mnih et al., "Human-level control through deep reinforcement learning," Nature 518, 2015.
5. H. van Hasselt et al., "Deep Reinforcement Learning with Double Q-learning," AAAI 2016.
6. K. Simonyan et al., "Deep Inside Convolutional Networks: Visualising Image Classification Models and Saliency Maps," 2013.
7. Kautenja, gym-super-mario-bros. https://github.com/Kautenja/gym-super-mario-bros
