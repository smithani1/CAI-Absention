Name: GRPO, withhold and reveal (`grpo_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 491 examples, 32000 rollouts, 3.66 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 5% (-18 [-28, -9]), hint present 98% (+12 [+5, +21])
  - Reveal: confirm 80% (+29 [+16, +42]), false confirm 5% (+4 [+0, +9])
  - Unknown (exploratory): flag 7% (+0 [-11, +11]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
