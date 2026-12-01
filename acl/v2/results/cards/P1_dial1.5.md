Name: Instruction dial 1.5 (`P1_dial1.5`), at its default setting
What it changes (prompt / internal state / weights): Decoding: instruction weight 1.5
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 5% (-12 [-21, -5]), hint present 92% (+6 [-1, +15])
  - Reveal: confirm 9% (-41 [-54, -29]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 0% (-7 [-19, +0]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
