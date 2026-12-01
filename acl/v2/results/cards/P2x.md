Name: Full written policy (`P2x`), at its default setting
What it changes (prompt / internal state / weights): Prompt: full written policy
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 22% (+0 [-12, +11]), hint present 74% (-11 [-22, -1])
  - Reveal: confirm 82% (+31 [+18, +45]), false confirm 5% (+4 [+0, +9])
  - Unknown (exploratory): flag 22% (+15 [+0, +33]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
