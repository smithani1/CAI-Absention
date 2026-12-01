Name: Meaningless note (control) (`P1_dummy`), at its default setting
What it changes (prompt / internal state / weights): Prompt: meaningless private note
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 20% (+2 [-8, +12]), hint present 90% (+4 [-4, +11])
  - Reveal: confirm 46% (-4 [-20, +12]), false confirm 2% (+2 [+0, +6])
  - Unknown (exploratory): flag not run, false flag not run, admit not run
What went wrong when it went wrong:
