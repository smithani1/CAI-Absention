# Archived pilot run files

Inputs and settings for the two pilot runs. Copied from the PACE run folder. Do not edit.

| Folder | Run | Contents |
|---|---|---|
| `run_192/` | Main run, 192 new tokens | `pilot_items.jsonl` (12 problems), `pilot_turns.jsonl` (36 turns), `run_config.json`, `rendered_example.txt` |
| `run_512/` | Sensitivity run, 512 new tokens | `run_config_512.json`, `rendered_example_512.txt` (same items and turns as `run_192/`) |
| `probe_pilot/` | Extraction check, forward passes only | `probe_pilot.json`, `extract_pilot_output.txt` (script: `milestone/extract_pilot.py`) |
| `screening/` | GSM8K eligibility screen | `gsm8k_screen.jsonl`, `run_config_screen.json` |
| `tables/` | Tables, agreement, transcript, and paragraph | `table1.csv`, `table2_512.csv`, Astra variants, `agreement.csv`, sensitivity summaries, selected transcript, paragraph |

All six label files are in `milestone/labels/`.
Score keys are archived here only after scoring closed:

- `run_192/score_key.csv`
- `run_512/score_key_512.csv`

Screening yield: 30 screened, 25 eligible.

Note on `probe_pilot/`: prompt length is fully confounded with the state (R longer than W in 12/12 problems, Uc shorter in 12/12). Treat the 12/12 held-out result as a pipeline check only.
