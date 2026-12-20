# Experiment Plan

## Questions

1. Can a from-scratch PPO agent complete World 1-1 from pixels?
2. Does 16-frame Transformer memory help over a 4-frame CNN?
3. Does ICM curiosity help exploration, especially on harder / unseen levels?
4. How does MarioMind compare with random, DQN and a library PPO (SB3)?

## Conditions (ablation grid)

| Run | Command |
|---|---|
| Random | `python evaluate.py --checkpoint random --levels all` |
| DQN | `python train_dqn.py --run-name dqn` |
| SB3 PPO | `python train_sb3.py --run-name sb3_ppo` |
| PPO CNN | `python train_ppo.py --arch cnn --run-name ppo_cnn` |
| PPO CNN, World 1-1 only (objective 1: complete 1-1) | `python train_ppo.py --arch cnn --levels 1-1 --run-name ppo_cnn_1-1` |
| PPO CNN + ICM | `python train_ppo.py --arch cnn --icm --run-name ppo_cnn_icm` |
| PPO Transformer | `python train_ppo.py --arch transformer --run-name ppo_transformer` |
| MarioMind (Transformer + ICM) | `python train_ppo.py --arch transformer --icm --run-name mariomind_v2` |
| Side test: longer horizon | `python train_ppo.py --arch transformer --gamma 0.98 --run-name ppo_transformer_g98` |
| Side test: longer horizon + death penalty | `python train_ppo.py --arch transformer --gamma 0.98 --death-penalty 75 --run-name ppo_transformer_g98_death` |

All PPO runs share: 8 envs x 128 steps, 4 epochs, minibatch 256, Adam 2.5e-4 with linear decay, gamma 0.9,
lambda 0.95, clip 0.2, entropy 0.01, value 0.5, grad-norm 0.5 (the side tests change only the options shown). Every condition uses the same budget,
3M agent steps (the default of `train_ppo.py`, `train_dqn.py` and `train_sb3.py`), and at least 3 seeds (`--seed 495/496/497 --run-name <name>_s<seed>`) for claims.

## Split

Train 1-1, 1-2, 1-3 / validation 1-4 (checkpoint selection) / unseen test 2-1, 3-1, 4-1.

## Metrics

Completion rate (flag reached), mean max x (distance), mean return, and training speed (steps/s in
`updates.csv`, and steps until the first flag, printed by `plot_results.py`). Report the mean and spread across seeds.

## Reward

All runs use the D2 reward (`envs.D2Reward`: dx + clock penalty, -15 on death, clipped to [-15, 15], then
/15), so returns are comparable with the D2 notebook. `make_env(..., reward="env")` switches to the
gym-super-mario-bros 9.x built-in reward.
