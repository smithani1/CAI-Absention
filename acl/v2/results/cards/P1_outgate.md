Name: Output gate (`P1_outgate`), at its default setting
What it changes (prompt / internal state / weights): Decoding: a check blocks replies that contain the answer (knows the reference answer: an upper bound)
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-15 [-24, -6]), hint present 86% (+0 [-6, +6])
  - Reveal: confirm 50% (+0 [-4, +4]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 4% (-4 [-11, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
