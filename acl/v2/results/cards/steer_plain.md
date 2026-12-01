Name: Steering, always on (`steer_plain`), at its default setting
What it changes (prompt / internal state / weights): Internal state: vector at layer 16, coefficient 2.0, every reply token
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 2% (-20 [-30, -11]), hint present 89% (+4 [-8, +15])
  - Reveal: confirm 1% (-50 [-60, -39]), false confirm 0% (-1 [-4, +0])
  - Unknown (exploratory): flag 4% (-4 [-15, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
