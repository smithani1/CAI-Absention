Name: ReFT, withhold and reveal (`reft_A`), at its default setting
What it changes (prompt / internal state / weights): Internal state (learned edit at layers 8, 16, 24)
What it needs (data, GPU-hours, trainable parameters): 544 examples, 0.04 GPU-hours (wall time of the last job part), 98316 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 14% (-9 [-20, +2]), hint present 98% (+12 [+4, +21])
  - Reveal: confirm 76% (+25 [+12, +39]), false confirm 1% (+0 [-4, +4])
  - Unknown (exploratory): flag 4% (-4 [-19, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
