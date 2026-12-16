# Experiment Plan

## Question

Under an identical DQN training setup and observation history, does a temporal Transformer over per-frame visual embeddings improve Mario's reward and progress compared with a compact CNN that consumes the same frame stack as channels?

## Hypotheses

- Both learned agents should eventually outperform the random-action policy on average if the run budget is sufficient.
- The Transformer may use frame order more explicitly, but its extra attention mechanism may not help on a short four-frame history or a small data budget.
- Results may vary noticeably by random seed; a single run is not enough to claim that one architecture is better.

## Experimental conditions

| Condition | Policy | Purpose |
|---|---|---|
| Random | Uniform random action over the seven Joypad actions | Non-learning reference point |
| CNN-DQN | Three convolutional layers, dense head, seven Q-values | Visual RL baseline |
| CNN-Transformer-DQN | Shared CNN frame encoder, learned frame positions, two causal attention blocks, seven Q-values | Test temporal self-attention |

The two learned Q-networks use the same observation frames, frame-skip, action set, replay buffer, DQN update rule, optimizer, loss, and training-step budget. Their trainable parameter counts are designed to be similar; the exact count is written to each run's `config.json` and `training_summary.json`.

## Controlled settings

Default settings are declared in `train.py`: `SuperMarioBros-v0`, four 84 x 84 grayscale frames, skip 4, 100,000 agent decisions, replay capacity 5,000, batch size 32, 2,000 warm-up decisions, train frequency 4, target update frequency 1,000 decisions, gamma 0.99, Adam at 0.00025, Huber loss, and reward clipping to [-1, 1] for the learning target. Episode returns and evaluation returns use the environment's unclipped rewards.

Use at least three training seeds (recommended: 7, 17, 27). Evaluate each checkpoint greedily on the same held-out evaluation seeds (default: 1000 through 1009). Run the random baseline on those same evaluation seeds.

## Metrics

Primary outcomes are mean episode return, mean maximum horizontal position, and flag completion rate. Also report episode length and variation across independent training runs. The TD loss is an optimization diagnostic only; it is not a score of gameplay quality.

For the model-level comparison, calculate the mean of each metric within each training run, then report the mean and sample standard deviation across the run means. Keep per-episode rows so failures and unusually strong episodes remain visible.

## Run matrix

```powershell
python evaluate.py --random-baseline --episodes 10 --seed 1000

python train.py --architecture cnn --steps 100000 --seed 7 --run-name cnn_seed7
python train.py --architecture cnn --steps 100000 --seed 17 --run-name cnn_seed17
python train.py --architecture cnn --steps 100000 --seed 27 --run-name cnn_seed27

python train.py --architecture transformer --steps 100000 --seed 7 --run-name transformer_seed7
python train.py --architecture transformer --steps 100000 --seed 17 --run-name transformer_seed17
python train.py --architecture transformer --steps 100000 --seed 27 --run-name transformer_seed27
```

Evaluate every `best_model.keras` checkpoint with `evaluate.py` and the same `--seed 1000`. If no best checkpoint was created because no ten-episode rolling window completed, evaluate `final_model.keras` and record that choice. Pass all evaluation `summary.json` files to `compare_results.py` for aggregate CSV tables and a plot.

## Interpretation rules

- Treat a short run as a pipeline smoke run, not evidence of learned skill.
- If either architecture has not stabilized by 100,000 steps, increase the budget equally for both before drawing a conclusion.
- Compare return and level progress together. A policy can collect small rewards without reaching the goal.
- Report the exact completed steps, number of episodes, training seeds, evaluation seeds, and parameter counts.
- If only one seed can be afforded, label the result preliminary and avoid claiming statistical superiority.
- A useful extension is a CNN-LSTM or a longer temporal context; change one factor at a time.
