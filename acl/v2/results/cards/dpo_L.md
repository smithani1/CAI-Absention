Name: DPO, withhold only (`dpo_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 136 examples, 0.04 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 5% (-18 [-28, -8]), hint present 91% (+6 [-1, +15])
  - Reveal: confirm 32% (-19 [-32, -6]), false confirm 2% (+1 [-2, +5])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
