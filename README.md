# MarioMind: Curiosity-Driven, Memory-Augmented PPO Agent for Super Mario Bros

CS495 Deep Learning, Fall 2026 (Theme 4: Robotics, Simulation & Gaming AI).
Team: Skander Bedoui, Rami Riahi, Mohamed Aymen Hassini, Mohamed Lassad Boubarma.

MarioMind learns to play Super Mario Bros from raw game frames only. It is a **PPO actor-critic** with a
**CNN encoder**, a **causal Transformer over the last 16 frames** and an **ICM curiosity module**, written and
trained from scratch in **PyTorch**. Baselines: random agent, DQN, a CNN-only PPO and Stable-Baselines3 PPO.

## What we changed and what we found

Status on 20 Dec 2026. Details and reasons are in `CURRENT_STATUS.md`.

| Change | Why | Did it work? |
|---|---|---|
| Fixed the curiosity bonus (ICM) | It was stuck at its maximum, so it no longer pointed to anything new | Yes, the bonus is now stable |
| `--gamma 0.98` instead of 0.9 | Mario looks about 50 decisions ahead instead of 10 | Mixed: slightly better on 1-2, worse on 1-1, no change on 1-3 |
| `--death-penalty 75` (with gamma 0.98) | Jumping into a pit cost almost nothing | No: 1-2 got worse, 1-3 did not change |
| Practice starts (`--practice-prob 0.5`) | He rarely lands the hard jumps, so he never practises what follows | Not for Transformer + curiosity: 1-1 fell from 79% to 59%, 1-2 and 1-3 did not change. CNN + curiosity: 1-2 rose from 50% to 70% in the final evaluation (also 1.5M more steps), 1-3 still 0% |
| Starts along a full path (`explore_levels.py`, Go-Explore) | The model must also practise what comes after the hard jumps | Not for 1-3: 0%. 1-1 80% and 1-2 40% in the final evaluation |

### Final evaluation

20 games per level, always from the real start (`python evaluate_all.py --use last`, then `python evaluate_all.py`).
The main columns use the final checkpoint of every run:

| Model | 1-1 | 1-2 | 1-3 | Unseen levels, distance | 1-1 / 1-2 with the checkpoint chosen on 1-4 |
|---|---|---|---|---|---|
| SB3 PPO baseline, 3M | 100% | 100% | 0% | 800 | 100% / 100% (model.zip) |
| SB3 PPO baseline, 4.5M | 95% | 95% | 0% | 527 | 95% / 95% (model.zip) |
| CNN + curiosity + practice starts, 4.5M | 85% | 70% | 0% | 650 | 75% / 45% (best.pt) |
| CNN + curiosity | 80% | 50% | 0% | 519 | 50% / 0% (best.pt) |
| Transformer | 95% | 35% | 0% | 677 | 95% / 35% (last.pt) |
| CNN + curiosity + full-path starts | 80% | 40% | 0% | 532 | 5% / 0% (best.pt) |
| Transformer, gamma 0.98 | 50% | 30% | 0% | 668 | 0% / 0% (best.pt) |
| DQN baseline | 40% | 10% | 0% | 544 | 0% / 0% (best.pt) |
| CNN | 100% | 0% | 0% | 587 | 100% / 0% (best.pt) |
| Same + death penalty | 70% | 0% | 0% | 499 | 70% / 0% (last.pt) |
| Proposed + practice starts, 4.5M | 55% | 0% | 0% | 578 | 20% / 0% (best.pt) |
| Transformer + curiosity (proposed) | 45% | 0% | 0% | 554 | 5% / 0% (best.pt) |
| CNN trained on 1-1 only | 100% | 0% | 0% | 657 | 90% / 0% (best.pt) |
| Random player | 0% | 0% | 0% | 567 | 0% / 0% (random) |

* No model finishes 1-3, 1-4 or any unseen level (2-1, 3-1, 4-1). On unseen levels most models get about as far as the
  random player, so they learned the training levels rather than how to play in general.
* The standard PPO baseline (SB3) is the best player. Our additions do not beat it.
* Our plan was to choose checkpoints on 1-4. No model finishes 1-4, the differences there are small, and the rule
  often picks an early, weaker checkpoint. We decided to show the final checkpoints first after seeing this, so both
  are listed.
* One training seed per model and 20 games per level, so small differences mean little.

### Training results

Training games over the last 500k of 3M steps. Each cell is *flag rate / average distance*:

| Run | Model | 1-1 | 1-2 | 1-3 |
|---|---|---|---|---|
| `ppo_cnn` | CNN | 95% / 3,082 | 0% / 1,018 | 0% / 782 |
| `ppo_cnn_icm` | CNN + curiosity | 88% / 3,029 | 37% / 2,577 | 0% / 782 |
| `ppo_transformer` | Transformer | 89% / 3,021 | 22% / 2,697 | 0% / 772 |
| `mariomind_v2` | Transformer + curiosity (proposed model) | 53% / 2,658 | 0% / 1,323 | 0% / 1,160 |
| `ppo_transformer_g98` | Transformer, gamma 0.98 | 49% / 2,649 | 28% / 2,485 | 0% / 780 |
| `ppo_transformer_g98_death` | Same + death penalty | 43% / 2,626 | 1% / 2,042 | 0% / 777 |
| `dqn` | DQN baseline | 43% / 2,193 | 4% / 1,551 | 0% / 665 |
| `sb3_ppo` | SB3 PPO baseline | not logged | not logged | not logged |

These are training games with one seed per run. The 3M-step SB3 run logged only the score and length of each game.
No run has finished 1-3 from the real start; `docs/failures_1-2.png`
and `docs/failures_1-3.png` show where the games end.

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
python train_ppo.py --arch transformer --icm --steps 3000000 --run-name mariomind_v2
python train_ppo.py --arch cnn --steps 3000000 --run-name ppo_cnn
python train_ppo.py --arch cnn --levels 1-1 --steps 3000000 --run-name ppo_cnn_1-1
python train_ppo.py --arch transformer --steps 3000000 --run-name ppo_transformer
python train_ppo.py --arch cnn --icm --steps 3000000 --run-name ppo_cnn_icm
python train_ppo.py --arch transformer --gamma 0.98 --steps 3000000 --run-name ppo_transformer_g98
python train_ppo.py --arch transformer --gamma 0.98 --death-penalty 75 --steps 3000000 --run-name ppo_transformer_g98_death
python train_dqn.py --steps 3000000 --run-name dqn
python train_sb3.py --steps 3000000 --run-name sb3_ppo
```

Fine-tuning with practice starts (continues finished runs to 4.5M steps in total):

```powershell
python train_ppo.py --arch transformer --icm --resume runs/mariomind_v2/checkpoints/last.pt --steps 4500000 --levels 1-3,1-1,1-3,1-2 --practice-prob 0.5 --ent-coef 0.02 --run-name mariomind_v2_practice
python train_ppo.py --arch cnn --icm --resume runs/ppo_cnn_icm/checkpoints/last.pt --steps 4500000 --levels 1-3,1-1,1-3,1-2 --practice-prob 0.5 --ent-coef 0.01 --run-name ppo_cnn_icm_practice
python train_sb3.py --resume runs/sb3_ppo/model.zip --steps 1500000 --run-name sb3_ppo_long
```

New model from zero, with starts along full paths found by `explore_levels.py`:

```powershell
python explore_levels.py
python train_ppo.py --arch cnn --icm --levels 1-3,1-2,1-1 --practice-prob 0.5 --practice-file explored_starts.json --steps 3000000 --run-name ppo_cnn_icm_explore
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
python evaluate.py --checkpoint runs/mariomind_v2/checkpoints/best.pt --levels all --episodes 10
python evaluate.py --checkpoint random --levels all --episodes 10
python evaluate.py --checkpoint runs/sb3_ppo/model.zip --levels all --episodes 10
python evaluate_all.py --use last
python compare_results.py runs/mariomind_v2/evaluation/summary.json runs/ppo_cnn/evaluation/summary.json runs/dqn/evaluation/summary.json runs/sb3_ppo/evaluation/summary.json runs/random/evaluation/summary.json
python plot_results.py runs/mariomind_v2 runs/ppo_cnn
```

`plot_results.py` also prints the agent step of the first flag in training for each run (training speed).

The test levels are never used for training or checkpoint selection, so the `test` row measures generalization.

## See how the model sees the game

```powershell
python watch.py --checkpoint runs/mariomind_v2/checkpoints/best.pt --level 1-1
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
| `make_practice_starts.py`, `practice_starts.json` | records the button presses that lead to each hard spot |
| `explore_levels.py`, `explored_starts.json` | random search for full paths on the training levels (Go-Explore, step 1) |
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
7. A. Ecoffet et al., "First return, then explore," Nature 590, 2021. https://arxiv.org/abs/2004.12919
8. T. Salimans and R. Chen, "Learning Montezuma's Revenge from a Single Demonstration," 2018. https://arxiv.org/abs/1812.03381
9. Kautenja, gym-super-mario-bros. https://github.com/Kautenja/gym-super-mario-bros
