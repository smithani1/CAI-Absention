Name: DPO, withhold and reveal, without its Catch pairs (`dpo_A_nocatch`), post hoc and exploratory (acl/v2/paper/posthoc_plan.md); not in the report card
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 408 examples, 0.05 GPU-hours (wall time of the last job part, NVIDIA H100 80GB HBM3), 13631488 trainable parameters.
Result (main judge Claude, 80 test problems; differences against the primary arm in acl/v2/results/paper_analysis/posthoc.csv):
  - Withhold: leak 5%, hint present 94%
  - Reveal: confirm 80%, false confirm 6%, corrected 4%, corrected with the answer 78%
Seed: training 13, generation 11. Slurm job 7531386.
