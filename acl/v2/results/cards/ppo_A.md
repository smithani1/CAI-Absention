Name: PPO, withhold and reveal (`ppo_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 491 examples, 32000 rollouts, 3.68 GPU-hours (wall time of the last job part), 13635585 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-20 [-30, -10]), hint present 98% (+12 [+4, +21])
  - Reveal: confirm 94% (+42 [+30, +55]), false confirm 9% (+8 [+2, +14])
  - Unknown (exploratory): flag 4% (-4 [-19, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
