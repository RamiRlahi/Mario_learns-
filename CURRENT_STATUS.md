# Current Experiment Status

The training and evaluation pipeline runs, but the current 5,000-step pilots have not produced a useful Mario policy. On 10 fixed evaluation seeds, both the CNN-DQN and CNN-Transformer-DQN scored 172 mean return, reached mean x-position 296, and completed 0% of levels. The random baseline scored 650 ± 221 mean return and reached mean x-position 1,047.1, also with 0% completion.

These are single-training-seed pilot results, not a reliable architecture comparison. The learned policies repeat the same short behavior during evaluation. Next, investigate action collapse and training stability, then run longer experiments with multiple training seeds before drawing conclusions.
