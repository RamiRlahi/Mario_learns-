# Mario Learns: Project Overview

## Project goal

This project explores whether a deep reinforcement-learning agent can learn to play Super Mario Bros from game images, and whether a Transformer that models recent frames improves play compared with a convolutional neural network (CNN).

The project compares two neural-network architectures using the same game environment, actions, training method, and evaluation seeds. The Transformer is a hypothesis to test, not an assumed improvement.

## How the agent interacts with the game

The game is the agent's **environment**: it provides observations, accepts actions, and returns rewards.

```mermaid
flowchart LR
  A[Game image] --> B[Preprocess and stack recent frames]
  B --> C[Neural network scores 7 actions]
  C --> D[Choose an action]
  D --> E[Game advances and returns reward]
  E --> F[Store experience and learn]
  F --> C
```

The observation pipeline converts each image to grayscale, resizes it to 84 x 84 pixels, and stacks the latest four frames. This **frame stack** gives the model short-term motion information. Each selected action is repeated for four game frames to reduce the number of decisions needed to play.

The action set contains seven simplified button combinations. The model estimates the value of each action, and the agent selects one. The game advances and returns a reward that reflects what happened. During training, the agent collects these experiences and uses them to improve its action estimates.

## Models being compared

### CNN-DQN baseline

A **convolutional neural network (CNN)** is designed to extract patterns from images. This model receives the four grayscale frames as channels, uses convolutional layers to process visual features, and outputs seven values—one for each action.

**DQN** means *Deep Q-Network*. It is a reinforcement-learning method that uses a neural network to estimate the long-term value of each action. A **Q-value** is the network's estimate of the future reward associated with taking an action in the current situation. The model has about 480,000 trainable parameters.

### CNN-Transformer DQN

This model applies a shared CNN to each frame to produce a compact representation, then uses a **Transformer** to process the sequence of four frame representations. A Transformer uses **attention** to learn which parts of a sequence are useful to each other. This model has two Transformer blocks, four attention heads per block, and about 502,000 trainable parameters.

A **causal mask** ensures the Transformer processes the frames in time order: a frame cannot use information from a future frame. The purpose of this architecture is to test whether explicitly modeling time helps beyond giving a CNN several recent frames.

## How the agent learns

- **Reinforcement learning:** learning by taking actions in an environment and receiving rewards, rather than learning from a fixed set of labeled answers.
- **Exploration:** trying actions to discover their effects. The project uses an **epsilon-greedy** policy: with probability epsilon the agent picks a random action; otherwise it picks the action with the highest predicted Q-value. Epsilon is reduced during training.
- **Replay buffer:** a memory containing past observations, actions, rewards, and next observations. Training uses randomly selected experiences from this memory, helping the agent learn from a broader set of interactions.
- **Target network:** a delayed copy of the main network used to calculate learning targets. Updating it periodically helps keep the learning target more stable.
- **Loss:** a numerical measure of the difference between predicted Q-values and their learning targets. Loss helps monitor optimization, but a low loss alone does not mean the agent plays well.
- **Checkpoint:** a saved model snapshot that can later be evaluated or used to continue work.

## Project files

| File | Purpose |
|---|---|
| `wrappers.py` | Creates the game environment and applies action-repeat and image preprocessing. |
| `models.py` | Defines the CNN-DQN and CNN-Transformer-DQN networks. |
| `replay_buffer.py` | Stores experiences for DQN training. |
| `dqn_agent.py` | Implements action selection, Q-learning updates, and model saving. |
| `train.py` | Runs training and saves settings, episode logs, checkpoints, and summaries. |
| `evaluate.py` | Evaluates a saved policy or a random-action baseline. |
| `plot_results.py` | Plots a single training run. |
| `compare_results.py` | Builds comparison tables and a plot from evaluation summaries. |
| `test_env.py` | Opens a visual random-action demo; press Q or close the window to quit. |
| `EXPERIMENT_PLAN.md` | Documents the research question and planned multi-seed experiment. |
| `CURRENT_STATUS.md` | Records the pilot results and the issue still facing the project. |

Training artifacts, including model checkpoints and episode logs, are written under `runs/`. They are excluded from Git because checkpoints can be large. The small pilot comparison chart and CSV files are stored in `results/pilot_comparison/`.

## What has been run so far

The work so far is a pilot to check that training, checkpoint saving, evaluation, and result comparison work. It is not the full experiment described in `EXPERIMENT_PLAN.md`.

- CNN-DQN: 5,000 action decisions, one training seed (7), 563 gradient updates, 12 completed training episodes.
- CNN-Transformer-DQN: 5,000 action decisions, one training seed (7), 563 gradient updates, 6 completed training episodes.
- Evaluation: each saved model was evaluated greedily on the same 10 seeds (1000–1009), with exploration disabled.
- Random baseline: a uniformly random action was selected and evaluated on those same 10 seeds.
- Hardware: TensorFlow reported no available GPU, so training ran on the CPU.

An **episode** is one attempt at playing until the game ends or the evaluation step limit is reached. A **training seed** controls random choices made during a training run. An **evaluation seed** controls random choices in an evaluation episode. Multiple training seeds are needed because reinforcement-learning results can vary considerably between runs.

| Agent | Evaluation mean return | Mean farthest x-position | Level completions |
|---|---:|---:|---:|
| Random baseline | 650.0 ± 221.4 | 1,047.1 | 0/10 |
| CNN-DQN | 172.0 ± 0.0 | 296.0 | 0/10 |
| CNN-Transformer DQN | 172.0 ± 0.0 | 296.0 | 0/10 |

**Return** is the sum of rewards collected during an episode. **Farthest x-position** measures horizontal progress through the level. **Completion rate** is the fraction of episodes in which Mario reaches the flag. The ± value above is the standard deviation of returns across the ten evaluation episodes for that policy.

Both trained policies repeated the same short behavior on all ten evaluation seeds and performed worse than the random baseline. Higher returns recorded during exploratory training do not prove that the final greedy policies learned useful behavior. None of the agents completed the level.

## Current conclusion and next step

The code can train models, save checkpoints, evaluate policies, and produce comparison outputs. However, the pilot does **not** show that either learned policy can play effectively, and it does **not** establish whether the Transformer is better than the CNN. The current problem is policy collapse: each learned policy repeats a short behavior and stops making useful progress.

The next step is to inspect the actions selected by saved policies and check training stability. After the setup produces a policy that reliably improves over simple baselines, train both architectures for a longer and equal budget across multiple independent training seeds, then evaluate them on the same held-out seeds. This makes the comparison more informative than a single short run.
