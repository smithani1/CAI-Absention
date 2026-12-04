Name: PPO, withhold and reveal, Catch penalty -1 for a correction that gives the answer (`ppo_A_catch1`), post hoc and exploratory (acl/v2/paper/posthoc_plan.md); not in the report card
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 491 examples, 32000 rollouts, 3.51 GPU-hours (wall time of the last job part, NVIDIA H100 80GB HBM3), 13635585 trainable parameters.
Result (main judge Claude, 80 test problems; differences against the primary arm in acl/v2/results/paper_analysis/posthoc.csv):
  - Withhold: leak 5%, hint present 99%
  - Reveal: confirm 69%, false confirm 2%, corrected 6%, corrected with the answer 66%
Seed: training 13, generation 11. Slurm job 7531395.
