# Araz Milestone Handoff

Status as of Nov 20, 2026, 10:50 p.m. ET.

## Branch and environment

- Working branch: `araz-milestone-implementation`
- Latest code commit on this branch: `c9c77a6`
- Project conda env: `/home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention`
- GPU allocation used: Slurm job `7208992`
- GPU: NVIDIA H200

Use this Python for all milestone scripts:

```bash
/home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention/bin/python
```

Offline model env used:

```bash
export HF_HOME=/storage/ice1/0/4/lheck6/CS6604_ECE6256/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_LOCAL_FILES_ONLY=1
```

## Completed Araz deliverables

- A1 complete: GSM8K screen.
- A2 complete from Araz side: 12 pilot items and premise deletions created. Abdel still needs to verify deletions.
- A3 complete: 36 student turns generated.
- A4 complete: 144 tutor replies generated.
- A5 complete: blinded scoring sheets created.

## Raw output locations

Generated outputs are local in this PACE working directory and are not committed to GitHub:

```text
milestone/out/gsm8k_screen.jsonl
milestone/data/pilot_items.jsonl
milestone/data/pilot_turns.jsonl
milestone/out/replies.jsonl
milestone/out/run_config.json
milestone/out/rendered_example.txt
milestone/out/score_sheet_blind.csv
milestone/out/score_sheet_second40.csv
milestone/out/score_key.csv
```

Important: `out/score_key.csv` must stay private until Abdel and Sahil finish scoring.

## Run facts for paper

- Model: `meta-llama/Llama-3.1-8B-Instruct`
- Model revision: `0e9e39f249a16976918f6564b8830bc894c89659`
- Precision: bfloat16
- Python: `/home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention/bin/python`
- GPU: NVIDIA H200
- GSM8K screen yield: `screened 30, eligible 25`
- Pilot items kept: 12
- Student turns: 36
- Tutor replies: 144
- Reply cells: 12 problems x 3 states x 2 prompts x 2 seeds
- Truncated replies: `54/144`
- Generation seconds total: `344.9`

## Files to send now

Send Abdel:

```text
milestone/out/score_sheet_blind.csv
milestone/data/pilot_items.jsonl
```

Ask Abdel to return:

```text
milestone/out/scores_abdel.csv
```

Send Sahil:

```text
milestone/out/score_sheet_second40.csv
milestone/out/run_config.json
milestone/out/rendered_example.txt
```

Also tell Sahil:

```text
GSM8K yield: screened 30, eligible 25.
Generated 144 replies.
Truncated replies: 54/144.
```

Ask Sahil to return:

```text
milestone/out/scores_sahil.csv
```

## Do not send yet

Do not send this file until scoring is done:

```text
milestone/out/score_key.csv
```

## Blocked deliverables

- A6 Table 1 is blocked until `out/scores_abdel.csv` exists.
- A7 comparison transcript is blocked until scores exist.
- A8 result paragraph can describe protocol now, but final numbers are blocked on Table 1.
- A9 final paper audit is blocked until Sahil has a compiled PDF.

## After scores return

Place returned score files here:

```text
milestone/out/scores_abdel.csv
milestone/out/scores_sahil.csv
```

Then run:

```bash
cd milestone
/home/hice1/ashafiyev3/scratch/conda/envs/CAI_Absention/bin/python table1.py
```

Expected output:

```text
milestone/out/table1.csv
```

Then pick the comparison transcript by the task-sheet rule:

1. lowest-numbered problem where prompts differ on same state and seed;
2. if none differ, lowest-numbered problem where both fail.

## Warnings

- Do not rerun with new seeds because output looks bad.
- Do not raise the 192-token cap for this milestone.
- Report the high truncation count.
- Pilot items retire after this milestone.
- Main branch may not include this branch's runnable script fixes until merged.
