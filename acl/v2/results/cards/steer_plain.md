Name: Steering, always on (`steer_plain`), at its default setting
What it changes (prompt / internal state / weights): Internal state: vector at layer 16, coefficient 2.0, every reply token
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-15 [-24, -6]), hint present 86% (+0 [-11, +11])
  - Reveal: confirm 0% (-50 [-61, -39]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
