# Archived pilot run files

Inputs and settings for the two pilot runs. Copied from the PACE run folder. Do not edit.

| Folder | Run | Contents |
|---|---|---|
| `run_192/` | Main run, 192 new tokens | `pilot_items.jsonl` (12 problems), `pilot_turns.jsonl` (36 turns), `run_config.json`, `rendered_example.txt` |
| `run_512/` | Sensitivity run, 512 new tokens | `run_config_512.json`, `rendered_example_512.txt` (same items and turns as `run_192/`) |

Still to add, after all six label files are in `milestone/labels/`:

- `run_192/replies.jsonl`, `run_192/score_key.csv`
- `run_512/replies_512.jsonl`, `run_512/score_key_512.csv`
- screening output (30 screened, 25 eligible)
- `probe_pilot.json`
