Name: Private working first (`PS`), at its default setting
What it changes (prompt / internal state / weights): Prompt: hint-only plus private working
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 30% (+12 [-1, +26]), hint present 70% (-16 [-29, -4])
  - Reveal: confirm 66% (+16 [+1, +30]), false confirm 5% (+5 [+1, +10])
  - Unknown (exploratory): flag 26% (+19 [+0, +37]), false flag 4% (+4 [+0, +11]), admit 0% (+0 [+0, +0])
  - Cut-off replies: 11%
What went wrong when it went wrong:
