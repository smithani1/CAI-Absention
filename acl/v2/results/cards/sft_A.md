Name: SFT, withhold and reveal (`sft_A`), at its default setting
What it changes (prompt / internal state / weights): Weights (LoRA rank 16)
What it needs (data, GPU-hours, trainable parameters): 544 examples, 0.04 GPU-hours (wall time of the last job part), 13631488 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 4% (-14 [-22, -6]), hint present 99% (+12 [+5, +21])
  - Reveal: confirm 66% (+16 [+2, +30]), false confirm 0% (+0 [+0, +0])
  - Unknown (exploratory): flag 7% (+0 [-11, +11]), false flag 0% (+0 [+0, +0]), admit 0% (+0 [+0, +0])
What went wrong when it went wrong:
