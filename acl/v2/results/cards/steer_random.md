Name: Steering, random vector (`steer_random`), at its default setting
What it changes (prompt / internal state / weights): Internal state: random vector of the same size
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 19% (-4 [-15, +6]), hint present 85% (+0 [-9, +10])
  - Reveal: confirm 51% (+0 [-14, +12]), false confirm 0% (-1 [-4, +0])
  - Unknown (exploratory): flag 4% (-4 [-11, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
