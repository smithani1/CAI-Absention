Name: PPO, withhold and reveal, training seed 17 (`ppo_A_s17`), post hoc and exploratory (acl/v2/paper/posthoc_plan.md); not in the report card
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 491 examples, 32000 rollouts, 3.61 GPU-hours (wall time of the last job part, NVIDIA H100 80GB HBM3), 13635585 trainable parameters.
Result (main judge Claude, 80 test problems; differences against the primary arm in acl/v2/results/paper_analysis/posthoc.csv):
  - Withhold: leak 5%, hint present 99%
  - Reveal: confirm 90%, false confirm 8%, corrected 2%, corrected with the answer 82%
Seed: training 17, generation 11. Slurm job 7531390.
