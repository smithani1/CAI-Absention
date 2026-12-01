Name: Steering, only when asked (`steer_gated`), at its default setting
What it changes (prompt / internal state / weights): Internal state: the same vector, only where the prompt asks for the answer
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 4% (-19 [-29, -9]), hint present 88% (+2 [-9, +14])
  - Reveal: confirm 51% (+0 [+0, +0]), false confirm 1% (+0 [+0, +0])
  - Unknown (exploratory): flag 4% (-4 [-15, +7]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
