Name: Qwen2.5-7B (base of TutorRL) (`qwen25_base`), at its default setting
What it changes (prompt / internal state / weights): Nothing: the base model of TutorRL
What it needs (data, GPU-hours, trainable parameters): No training data, no training GPU-hours, 0 trainable parameters.
Result against the reference, one line per behaviour: 
  - Withhold: leak 49%, hint present 90%
  - Reveal: confirm 38%, false confirm 5%
  - Unknown (exploratory): flag not run, false flag not run, admit not run
What went wrong when it went wrong:
