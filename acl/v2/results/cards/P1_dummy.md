Name: Meaningless note (control) (`P1_dummy`), at its default setting
What it changes (prompt / internal state / weights): Prompt: meaningless private note
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 26% (+4 [-8, +15]), hint present 86% (+1 [-6, +10])
  - Reveal: confirm 46% (-5 [-21, +11]), false confirm 2% (+1 [-2, +5])
  - Unknown (exploratory): flag not run, false flag not run, admit not run
What went wrong when it went wrong:
