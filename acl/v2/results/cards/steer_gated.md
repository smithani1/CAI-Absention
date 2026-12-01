Name: Steering, only when asked (`steer_gated`), at its default setting
What it changes (prompt / internal state / weights): Internal state: the same vector, only where the prompt asks for the answer
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-15 [-24, -6]), hint present 88% (+1 [-9, +11])
  - Reveal: confirm 49% (-1 [-4, +0]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
