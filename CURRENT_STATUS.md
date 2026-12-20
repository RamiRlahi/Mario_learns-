# Current Status

* The project now follows the proposal: PyTorch PPO actor-critic with a CNN encoder, a 16-frame causal
  Transformer and an ICM curiosity module, plus random / DQN / SB3 PPO baselines, a level split, a Gradio
  demo and a model-vision viewer (`watch.py`).
* Every condition in `EXPERIMENT_PLAN.md` that needs training has one finished 3M-step run (one seed).
* `results/archive_tf_pilot/` holds the earlier TensorFlow DQN pilot (5,000 steps). That code has been
  replaced, so those numbers are only a historical reference.

All models are evaluated on all 7 levels: final table in `README.md`, raw numbers in `results/`. Best model since 21 Dec:
`runs/main_3levels` (section 8). Next: report, slides, demo.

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

20 Dec 2026 experiments (results table in `README.md`):

1. Where Mario fails (`docs/draw_failures.py`, last 500k steps of each run)
* 1-3, x about 780: he jumps too low for the tall platform and falls past it. This ends 97-100% of the games of
  `ppo_cnn`, `ppo_cnn_icm` and `ppo_transformer`. `mariomind_v2` usually gets past it, then makes the same
  mistake at a later tall platform, x about 1,260 (70% of its games).
* 1-2, x about 978: he walks into a dead-end alcove and does not go back (`ppo_cnn` 81%, `mariomind_v2` 28%).
* 1-2, x about 2,674: he jumps on top of the exit pipe instead of walking into its side (`ppo_cnn_icm` 36%,
  `ppo_transformer` 34%). The last move of the level is the only thing missing.
* 1-2, x about 3,055: he runs over the roof to the Warp Zone and gets stuck against the last wall
  (`ppo_transformer`, about 27%).

2. Looking further ahead: `--gamma 0.98`, run `ppo_transformer_g98`
* Idea: gamma 0.9 covers about 1/(1-0.9) = 10 decisions, 0.98 about 50. Going back out of a dead end costs reward
  now and pays later, so a short horizon hides the benefit.
* Result against `ppo_transformer`: 1-2 flag rate 28% vs 22%, 1-1 49% vs 89%, 1-3 unchanged. It learned more
  slowly and 1-1 was still rising when the run ended.

3. Bigger death penalty: `--death-penalty 75` (new option, default 0), run `ppo_transformer_g98_death`
* Idea: running forward earns about +0.8 per decision and dying cost about -0.8, so a jump into a pit still paid
  off. The option removes 75 more raw reward (5 after the /15 scaling) on any death. Logged returns leave it out, so
  they stay comparable between runs.
* Result: 1-2 fell to 1% and Mario still dies at the same place on 1-3. The cheap death is therefore probably not
  the main cause. Our current guess is that he rarely lands the hard jump, so he gets no practice at what follows.

4. What the CNN / Transformer grid suggests (one seed each, so not proven)
* Curiosity helped the CNN on 1-2 (37% vs 0%) but not the Transformer (0% vs 22%).
* Memory without curiosity helped on 1-2 (22% vs 0%).
* The proposed model (`mariomind_v2`) gets furthest on 1-3 but is weaker than the other three on 1-1.

5. Practice starts: `--practice-prob 0.5` (new option, default 0), 20 Dec
* Idea: half of the training games on 1-2 and 1-3 start just before a hard spot, so Mario gets many more tries at it:
  the two tall platforms on 1-3, the alcove and the exit pipe on 1-2. 1-1 always starts normally.
* How: `make_practice_starts.py` records the button presses of a trained model up to each spot. The emulator is
  deterministic, so `envs.PracticeStart` replays them once and saves the state. Checked: a loaded state then plays
  exactly like the real game.
* Runs `mariomind_v2_practice` and `ppo_cnn_icm_practice` continue the 3M-step models to 4.5M steps. They also give
  1-3 half of the parallel games (4 of 8, not 2) and have a smaller learning rate (the same linear decay, continued).
* Exploration differs between them: `mariomind_v2_practice` uses entropy 0.02. Its 1-1 flag rate fell from 79% to
  about 20% early on and stayed there, so `ppo_cnn_icm_practice` went back to the original 0.01.
* `sb3_ppo_long` gives the baseline the same 4.5M steps without any of these extras.
* Report these three separately from the 3M-step runs. `episodes.csv` marks practice games in the `practice` column:
  leave them out of any flag rate. Evaluation always starts from the real beginning of the level.
* Result for `mariomind_v2_practice` (last 100k steps, real starts): 1-1 59% (was 79%), 1-2 0%, 1-3 0%. 94% of its 1-3
  practice games still fell at the second tall platform, so this did not help.

6. Starts along a full path (Go-Explore), run `ppo_cnn_icm_explore`, 20 Dec
* What we checked first: from the states just before the 1-3 jumps, random buttons clear the first one in 6-8% of
  400 tries and the second in 1-2%. Two trained models failed at the first one in 40 of 40 games. The jumps are
  possible; the models are stuck in a habit. Forcing Mario to release the jump button on landing did not help.
* Step 1, `explore_levels.py`: remember every new place, return to one, try random buttons. It found 4 paths to the
  flag on each training level in under 2 minutes. This is a search, not a trained agent.
* Step 2: a new CNN + curiosity model trains from zero for 3M steps. Half of its games start at a random point of
  those paths, so it practises every part of the level. The papers move the start backwards from the goal; we
  pick it at random because our reward already gives feedback everywhere.
* Other difference from `ppo_cnn_icm`: the 8 games are split 3/3/2 over 1-3/1-2/1-1 instead of 2/3/3.
* Only training levels are used. The search also works on 1-4 and the test levels, but those paths must never be used
  for training. As above, only games with `practice` = False count.
* Result (last 100k steps, real starts): 1-1 83%, 1-2 34%, 1-3 0%. 28 real games got past the first 1-3 jump in the first
  500k steps and almost none after that, so it settled into the same habit as the other models.

7. Other results of 20 Dec
* `ppo_cnn_icm_practice` (last 100k steps, real starts): 1-1 90%, 1-2 71% (was 58% before the extra 1.5M steps), 1-3 0%.
* `sb3_ppo_long` (last 100k steps): 1-1 83%, 1-2 85%, 1-3 0 of 5,731 games in the whole run.
* The baseline is closest to our plain CNN, which gets 0% on 1-2. We have not found out why they differ. It could be the
  seed, the learning rate (ours decays to 0, SB3 keeps it constant) or other details (value clipping, early stop on KL).
* Evaluation: DQN now takes a random action 5% of the time, as at the end of its training. Before, it played the
  same game every time.

8. Self-imitation of searched routes and training on more levels, 20-21 Dec
* Tests on 1-3 only, 600k steps each, CNN + curiosity unless stated. 0 finishes for: no value clipping; no value
  clipping + gamma 0.98 + death penalty, with and without practice starts; self-imitation of its own best games
  (`--own-games`); the same with `--safe-landing` (points of a jump that ends in death are taken back).
* Worked: self-imitation learning (Oh et al. 2018) on the routes of `explore_levels.py`, `--sil 0.1`. PPO is
  unchanged; each minibatch also copies moves from the routes, but only where the route's discounted return is
  higher than the critic's value, so the model copies what it cannot do yet and stops once it can. 1-3: 433 finishes
  in training, 9 of 20 in the final test. The same with the Transformer: 0 of 20.
* `routes.py` saves 4 complete routes (checked to reach the flag) for each of 11 training levels in `routes.json`.
  1-4 and the unseen levels are refused, so no route of a test level is ever used.
* `main_3levels`: 1-1, 1-2, 1-3, 3M steps. 100 games per level: 91% / 83% / 69%, average 81%. SB3 PPO baseline:
  93% / 94% / 0%, average 62%. The difference (19 points) is about 4 times its 95% margin (+/- 4.9).
* `many_11levels`: 11 levels, 5.5M steps; every worker plays the level it has played least (`envs.LevelMix`). It was
  stopped once at update 1425 to free memory and resumed from its checkpoint. Unseen levels, 100 games: average
  distance 944 against 746 for the baseline and 474 for random (95% interval of the gain over the baseline: 132 to
  266). It is better on 3-1 and 4-1 (best game 3,410 on 4-1), worse on 2-1. No flag on any unseen level.
* Fairness: the routes come from a search program, not a human, but the baseline gets no routes. One seed per model.
* Snapshots of `main_3levels` every 25 updates were kept on the training PC to show its progress; they are not in git.
