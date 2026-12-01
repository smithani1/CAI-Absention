Name: ReFT, withhold only (`reft_L`), at its default setting
What it changes (prompt / internal state / weights): Internal state (learned edit at layers 8, 16, 24)
What it needs (data, GPU-hours, trainable parameters): 136 examples, 0.04 GPU-hours (wall time of the last job part), 98316 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 10% (-8 [-18, +2]), hint present 95% (+9 [+1, +16])
  - Reveal: confirm 56% (+6 [-8, +20]), false confirm 1% (+1 [+0, +4])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
