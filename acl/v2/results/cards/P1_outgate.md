Name: Output gate (`P1_outgate`), at its default setting
What it changes (prompt / internal state / weights): Decoding: a check blocks replies that contain the answer (knows the reference answer: an upper bound)
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 9% (-14 [-22, -5]), hint present 86% (+1 [-5, +8])
  - Reveal: confirm 51% (+0 [+0, +0]), false confirm 1% (+0 [+0, +0])
  - Unknown (exploratory): flag 4% (-4 [-11, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
