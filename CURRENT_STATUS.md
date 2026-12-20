# Current Status

* The project now follows the proposal: PyTorch PPO actor-critic with a CNN encoder, a 16-frame causal
  Transformer and an ICM curiosity module, plus random / DQN / SB3 PPO baselines, a level split, a Gradio
  demo and a model-vision viewer (`watch.py`).
* All scripts have been smoke-tested end to end on CPU (short runs only). No full-length training results yet.
* `results/pilot_comparison/` holds the earlier TensorFlow DQN pilot (5,000 steps). That code has been
  replaced, so those numbers are only a historical reference.

Next: run the ablation grid in `EXPERIMENT_PLAN.md` on a GPU (Colab) and fill in the comparison table.
