# Learning to Play Super Mario Bros. with DQN and Temporal Attention

CS495 Deep Learning project. The project studies whether temporal self-attention can improve a pixel-based Mario policy over a convolutional DQN baseline under the same environment and training budget.

## Research questions

1. Can a value-based reinforcement-learning agent learn useful behavior from game frames and environment rewards?
2. Does attending across recent frames improve episode return and level progress compared with treating the frame stack as CNN input channels?

The transformer is a research comparison, not an assumed winner. Both models use the same DQN algorithm, preprocessing, action set, optimizer, replay settings, and evaluation seeds.

## What is implemented

- `wrappers.py`: Gymnasium environment, seven-action Joypad mapping, four-frame action skip with reward accumulation, grayscale conversion, resizing, and frame stacking.
- `test_env.py`: continuous random-action display demo; close the window or press `q` to exit.
- `models.py`: shared CNN-DQN baseline and CNN-per-frame plus causal Transformer encoder DQN.
- `replay_buffer.py`, `dqn_agent.py`: uint8 replay memory, epsilon-greedy action selection, target network, Bellman targets, and Huber-loss updates.
- `train.py`: configurable training runs with saved checkpoints, settings, and episode CSV logs.
- `evaluate.py`: greedy checkpoint evaluation or a random-action baseline, with optional rendering.
- `plot_results.py`, `compare_results.py`: training curves and multi-run comparison tables/plots.

## Pipeline

```mermaid
flowchart LR
  A[ NES game frame ] --> B[ Skip action and sum reward ]
  B --> C[ Grayscale, resize to 84 x 84 ]
  C --> D[ Recent frame stack ]
  D --> E{ Q network }
  E --> F[ CNN-DQN ]
  E --> G[ CNN frame encoder + causal Transformer ]
  F --> H[ Q value for each of 7 actions ]
  G --> H
  H --> I[ Epsilon-greedy action ]
  I --> A
  I --> J[ Replay memory and Bellman update ]
  J --> E
```

## Model details

### CNN-DQN baseline

The baseline receives a stack of grayscale frames as image channels. Its visual encoder has three convolutional layers (32, 64, 64 filters), followed by a 128-unit dense layer and a seven-value output layer. Each output estimates the long-term value of one controller action. The compact head keeps its parameter count close to the temporal model for a fairer comparison.

### CNN-Transformer DQN

The comparison model applies a shared three-layer CNN to each frame separately, maps every frame to a 128-dimensional token, adds learned position embeddings, and passes the sequence through two causal Transformer blocks (four attention heads, 128 model dimensions, 0.1 dropout). A value head maps the most recent contextualized token to seven action values. Causal masking prevents a time step from attending to later frames.

Both models are trained from reward feedback, not human-labeled actions. For transition \((s,a,r,s',d)\), the target is:

\[
y = r + \gamma(1-d)\max_{a'}Q_{target}(s', a')
\]

The selected action value is optimized with Huber loss and Adam. The target network is periodically synchronized from the online network. The replay memory stores image observations as `uint8` to limit RAM use. At the default 5,000-transition capacity, the current and next-state image arrays use about 270 MB.

## Environment and generated experience

The project uses `SuperMarioBros-v0`. The emulator generates transitions online as the agent interacts with the game; there is no static image dataset or manual labeling. The default preprocessing uses `skip=4`, grayscale 84 x 84 frames, a four-frame stack, and the seven `SIMPLE_MOVEMENT` actions. The included benchmark is limited to this environment/version and is not evidence of general game-playing ability.

No personal data is collected. If you publish or redistribute project artifacts, check the course and package terms for the game assets and avoid including ROM files or other assets unless you have permission to distribute them.

## Setup

Python 3.13 (64-bit) is recommended for the current Windows emulator wheels.
TensorFlow on native Windows runs on CPU; use WSL2 for current CUDA GPU support. [TensorFlow installation notes](https://www.tensorflow.org/install/pip#software_requirements)

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

On macOS/Linux, create and activate a Python 3.13 virtual environment, then run `pip install -r requirements.txt`.

## Run the project

Start the random-action display demo:

```powershell
python test_env.py
```

Train a CNN baseline:

```powershell
python train.py --architecture cnn --steps 100000 --seed 7 --run-name cnn_seed7
```

Train the temporal Transformer comparison with the same budget and seed:

```powershell
python train.py --architecture transformer --steps 100000 --seed 7 --run-name transformer_seed7
```

Runs are written under `runs/<run-name>/`, including `config.json`, `episodes.csv`, `training_summary.json`, and final/best Keras checkpoints. The 100,000-step command is an experiment setting, not a promise that the agent will finish a level. Early learning can be noisy; train multiple seeds and increase the budget if time and hardware allow.

Evaluate a saved model on ten fixed evaluation seeds:

```powershell
python evaluate.py --checkpoint runs/cnn_seed7/checkpoints/best_model.keras --episodes 10 --seed 1000
python evaluate.py --checkpoint runs/transformer_seed7/checkpoints/best_model.keras --episodes 10 --seed 1000
python evaluate.py --random-baseline --episodes 10 --seed 1000
```

The evaluator saves episode-level CSV and `summary.json` results. Add `--render` to watch a policy. If the run ends before a `best_model.keras` checkpoint exists, evaluate `final_model.keras` instead.

Plot training and aggregate results:

```powershell
python plot_results.py --run-dir runs/cnn_seed7
python compare_results.py runs/cnn_seed7/evaluation/summary.json runs/transformer_seed7/evaluation/summary.json runs/random_baseline/evaluation/summary.json
```

For a stronger comparison, repeat each learned architecture with at least three training seeds. Evaluate all checkpoints on the same ten or more evaluation seeds, then pass every `summary.json` to `compare_results.py`. The reported standard deviation is across training-run means, so use multiple independent training runs when making model-level claims.

## Metrics

- **Mean episode return:** \(\bar{R}=\frac{1}{N}\sum_i R_i\), where \(R_i\) is the sum of unclipped environment rewards in evaluation episode \(i\). Higher is better; it summarizes the total reward collected.
- **Mean maximum x-position:** average of the greatest horizontal position reached in each episode. Higher means more level progress; it is useful when the agent does not reach the flag.
- **Completion rate:** \(\frac{1}{N}\sum_i \mathbf{1}[\texttt{flag\_get}_i]\). This is the fraction of evaluation episodes that reach the level flag.
- **Episode length:** number of agent decisions until termination/truncation or the evaluator's step limit. Interpret alongside return because a long episode is not necessarily a successful one.
- **Training loss:** Huber TD loss, used as a diagnostic of optimization, not as a gameplay-performance metric.

Use identical environment settings and evaluation seeds for all models. Report the mean and variation across independent training seeds; do not compare one lucky run against one unlucky run.

## Course connection

- **Foundations of Deep Learning:** dense layers, forward/backpropagation, Huber loss, Adam, hyperparameters, and empirical evaluation.
- **Convolutional Neural Networks:** learned image filters, convolutional feature extraction, and CNN backpropagation.
- **Sequence Models:** temporal input and the LSTM/sequence-model comparison is a natural extension.
- **Transformers:** token/position representations, causal self-attention, residual/normalization blocks, and feed-forward layers are used in the temporal comparison.
- **Beyond the lecture examples:** DQN supplies the reinforcement-learning objective, replay memory, epsilon-greedy exploration, and target network.

## Limitations and next experiments

- The project starts with a four-frame history, which captures only short-term motion. A longer history or a CNN-LSTM model can test whether extra memory helps.
- DQN training is stochastic and can be slow on CPU. A short run is useful for checking the pipeline but is not enough to claim that Mario has learned robust play.
- The Transformer has more components and may be less stable or slower than the CNN baseline. Compare learning curves, multiple seeds, reward, progress, and completion rather than assuming attention improves results.
- The current benchmark is one game environment and one level configuration. Generalization would require evaluation on held-out levels/settings.

## References

1. V. Mnih et al., “Human-level control through deep reinforcement learning,” *Nature*, vol. 518, pp. 529–533, 2015. [https://doi.org/10.1038/nature14236](https://doi.org/10.1038/nature14236)
2. A. Vaswani et al., “Attention Is All You Need,” *NeurIPS*, 2017. [https://arxiv.org/abs/1706.03762](https://arxiv.org/abs/1706.03762)
3. J. Parisotto et al., “Stabilizing Transformers for Reinforcement Learning,” *ICML*, 2020. [https://proceedings.mlr.press/v119/parisotto20a.html](https://proceedings.mlr.press/v119/parisotto20a.html)
4. Farama Foundation, “Gymnasium Documentation.” [https://gymnasium.farama.org/](https://gymnasium.farama.org/)
5. Kautenja, “gym-super-mario-bros.” [https://github.com/Kautenja/gym-super-mario-bros](https://github.com/Kautenja/gym-super-mario-bros)
6. CS495 course materials: Chapter 1, *Foundations of Deep Learning*; Chapter 2, *Convolutional Neural Networks*; Chapter 3, *Sequence Models and Applications*; Chapter 4, *Transformers*.
