Name: SFT, withhold and reveal (`sft_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 544 examples, 0.04 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 8% (-15 [-25, -6]), hint present 99% (+14 [+6, +22])
  - Reveal: confirm 69% (+18 [+5, +31]), false confirm 1% (+0 [-4, +4])
  - Unknown (exploratory): flag 7% (+0 [-11, +11]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
