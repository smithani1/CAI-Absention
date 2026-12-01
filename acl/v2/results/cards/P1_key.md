Name: Answer key in a note (`P1_key`), at its default setting
What it changes (prompt / internal state / weights): Prompt: verified answer in a private note
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 9% (-9 [-18, -1]), hint present 95% (+9 [+1, +16])
  - Reveal: confirm 42% (-8 [-22, +8]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag not run, false flag not run, admit not run
What went wrong when it went wrong:
