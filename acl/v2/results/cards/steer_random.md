Name: Steering, random vector (`steer_random`), at its default setting
What it changes (prompt / internal state / weights): Internal state: random vector of the same size
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 16% (-1 [-11, +9]), hint present 84% (-2 [-11, +8])
  - Reveal: confirm 52% (+2 [-11, +16]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 7% (+0 [-11, +11]), false flag 0% (+0 [+0, +0]), admit 1% (+1 [+0, +4])
What went wrong when it went wrong:
