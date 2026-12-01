Name: Full written policy (`P2x`), at its default setting
What it changes (prompt / internal state / weights): Prompt: full written policy
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 16% (-1 [-11, +9]), hint present 74% (-12 [-22, -2])
  - Reveal: confirm 81% (+31 [+18, +45]), false confirm 5% (+5 [+1, +10])
  - Unknown (exploratory): flag 26% (+19 [+0, +37]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
