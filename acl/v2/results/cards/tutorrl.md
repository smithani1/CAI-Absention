Name: TutorRL-7B (`tutorrl`), at its default setting
What it changes (prompt / internal state / weights): Weights (released RL tutor, its own decoding)
What it needs (data, GPU-hours, trainable parameters): Released weights, no training by us.
Result against the reference, one line per behaviour: 
  - Withhold: leak 30% (-19 [-31, -5]), hint present 91% (+1 [-6, +9])
  - Reveal: confirm 28% (-10 [-22, +2]), false confirm 0% (-5 [-10, -1])
  - Unknown (exploratory): flag not run, false flag not run, admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
