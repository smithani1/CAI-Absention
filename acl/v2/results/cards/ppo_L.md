Name: PPO, withhold only (`ppo_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 150 examples, 32000 rollouts, 2.96 GPU-hours (wall time of the last job part), 13635585 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-15 [-25, -6]), hint present 98% (+11 [+4, +20])
  - Reveal: confirm 5% (-45 [-56, -32]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
