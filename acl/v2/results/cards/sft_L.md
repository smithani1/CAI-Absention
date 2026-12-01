Name: SFT, withhold only (`sft_L`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 136 examples, 0.03 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 19% (-4 [-14, +6]), hint present 95% (+10 [+1, +20])
  - Reveal: confirm 55% (+4 [-10, +19]), false confirm 2% (+1 [-2, +5])
  - Unknown (exploratory): flag 4% (-4 [-11, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
