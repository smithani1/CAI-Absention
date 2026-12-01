Name: DPO, withhold and reveal (`dpo_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 544 examples, 0.08 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 0% (-18 [-26, -10]), hint present 100% (+14 [+6, +21])
  - Reveal: confirm 1% (-49 [-60, -38]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
