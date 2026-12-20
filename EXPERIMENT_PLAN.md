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
| PPO CNN + ICM | `python train_ppo.py --arch cnn --icm --run-name ppo_cnn_icm` |
| PPO Transformer | `python train_ppo.py --arch transformer --run-name ppo_transformer` |
| MarioMind (Transformer + ICM) | `python train_ppo.py --arch transformer --icm --run-name mariomind` |

All PPO runs share: 8 envs x 128 steps, 4 epochs, minibatch 256, Adam 2.5e-4 with linear decay, gamma 0.9,
lambda 0.95, clip 0.2, entropy 0.01, value 0.5, grad-norm 0.5. Use the same step budget for every
condition and at least 3 seeds (`--seed 495/496/497 --run-name <name>_s<seed>`) for claims.

## Split

Train 1-1, 1-2, 1-3 / validation 1-4 (checkpoint selection) / unseen test 2-1, 3-1, 4-1.

## Metrics

Completion rate (flag reached), mean max x (distance), mean return, and training speed (steps/s in
`updates.csv`, and steps until the first flag in `episodes.csv`). Report the mean and spread across seeds.
