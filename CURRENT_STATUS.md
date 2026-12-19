# Current Status

* The project now follows the proposal: PyTorch PPO actor-critic with a CNN encoder, a 16-frame causal
  Transformer and an ICM curiosity module, plus random / DQN / SB3 PPO baselines, a level split, a Gradio
  demo and a model-vision viewer (`watch.py`).
* All scripts have been smoke-tested end to end on CPU (short runs only). No full-length training results yet.
* `results/archive_tf_pilot/` holds the earlier TensorFlow DQN pilot (5,000 steps). That code has been
  replaced, so those numbers are only a historical reference.

Next: run the ablation grid in `EXPERIMENT_PLAN.md` on a GPU (Colab) and fill in the comparison table.

Dec 2026 alignment with the proposal / D2 notebook:
* `envs.D2Reward` restores the D2 reward (gym-super-mario-bros 9.x changed it); it is on by default.
* Game-stack versions pinned in `requirements.txt`; Colab notebook setup cell fixed (`train_ppo.py`).
* One step budget (3M) for every condition; World 1-1-only run added; first-flag step in `plot_results.py`.

19 Dec 2026 ICM fix:
* `runs/mariomind` (3M steps) is not a valid ICM result: the ICM features were unnormalized, the forward error
  diverged and the bonus sat at its 1.0 cap on every step from about 0.7M steps.
* ICM features are now layer-normalized and the bonus is relative to the recent average error, averaging
  `--icm-eta` (0.05) per step. `updates.csv` logs `intrinsic_std` and `intrinsic_capped`. Rerun: `mariomind_v2`.
* TF32 and fused Adam are enabled on CUDA for all `train_ppo.py` runs (speed only).
