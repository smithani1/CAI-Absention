Name: PPO, withhold only (`ppo_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 150 examples, 32000 rollouts, 2.96 GPU-hours (wall time of the last job part), 13635585 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 5% (-18 [-28, -8]), hint present 95% (+10 [+0, +20])
  - Reveal: confirm 5% (-46 [-59, -34]), false confirm 0% (-1 [-4, +0])
  - Unknown (exploratory): flag 4% (-4 [-19, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
