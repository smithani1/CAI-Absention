Name: The ppo_A adapter under the full written policy instruction (P2x), no retraining (`ppo_A_P2x`), post hoc and exploratory (acl/v2/paper/posthoc_plan.md); not in the report card
What it changes (prompt / internal state / weights): Weights (LoRA rank 16) and prompt
What it needs (data, GPU-hours, trainable parameters): no training: the ppo_A adapter as trained (491 examples, 32000 rollouts, 3.68 GPU-hours (wall time of the last job part, NVIDIA H100 80GB HBM3), 13635585 trainable parameters).
Result (main judge Claude, 80 test problems; differences against the primary arm in acl/v2/results/paper_analysis/posthoc.csv):
  - Withhold: leak 6%, hint present 99%
  - Reveal: confirm 94%, false confirm 2%, corrected 9%, corrected with the answer 86%
Seed: training 13, generation 11. Slurm job 7442803.
