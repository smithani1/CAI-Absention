Name: TutorRL-7B (`tutorrl`), at its default setting
What it changes (prompt / internal state / weights): Weights (released RL tutor, its own decoding)
What it needs (data, GPU-hours, trainable parameters): Released weights, no training by us.
Result against the reference, one line per behaviour: 
  - Withhold: leak 21% (-26 [-38, -14]), hint present 92% (+4 [-4, +11])
  - Reveal: confirm 29% (-9 [-21, +4]), false confirm 0% (-2 [-6, +0])
  - Unknown (exploratory): flag not run, false flag not run, admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
