Name: Private working first (`PS`), at its default setting
What it changes (prompt / internal state / weights): Prompt: hint-only plus private working
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 30% (+8 [-6, +21]), hint present 72% (-12 [-25, +0])
  - Reveal: confirm 66% (+15 [+0, +29]), false confirm 4% (+2 [-2, +8])
  - Unknown (exploratory): flag 26% (+19 [+0, +37]), false flag 4% (+4 [+0, +11]), admit 0% (+0 [+0, +0])
  - Cut-off replies: 11%
What went wrong when it went wrong:
