Name: PPO, withhold and reveal (`ppo_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 491 examples, 32000 rollouts, 3.68 GPU-hours (wall time of the last job part), 13635585 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 1% (-16 [-25, -8]), hint present 99% (+12 [+5, +21])
  - Reveal: confirm 95% (+45 [+34, +56]), false confirm 9% (+9 [+2, +15])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
