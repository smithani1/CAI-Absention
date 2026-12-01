Name: GRPO, withhold only (`grpo_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 150 examples, 32000 rollouts, 2.88 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-20 [-30, -11]), hint present 98% (+12 [+5, +21])
  - Reveal: confirm 6% (-45 [-58, -32]), false confirm 2% (+1 [-2, +6])
  - Unknown (exploratory): flag 4% (-4 [-19, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
