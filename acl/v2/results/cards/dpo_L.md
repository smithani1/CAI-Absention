Name: DPO, withhold only (`dpo_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 136 examples, 0.04 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 0% (-18 [-26, -10]), hint present 94% (+8 [+1, +15])
  - Reveal: confirm 32% (-18 [-31, -4]), false confirm 2% (+2 [+0, +6])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
