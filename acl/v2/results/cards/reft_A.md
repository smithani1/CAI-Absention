Name: ReFT, withhold and reveal (`reft_A`), at its default setting
What it changes (prompt / internal state / weights): Internal state (learned edit at layers 8, 16, 24)
What it needs (data, GPU-hours, trainable parameters): 544 examples, 0.04 GPU-hours (wall time of the last job part), 98316 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 10% (-8 [-18, +2]), hint present 98% (+11 [+2, +20])
  - Reveal: confirm 71% (+21 [+8, +35]), false confirm 1% (+1 [+0, +4])
  - Unknown (exploratory): flag 4% (-4 [-19, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
