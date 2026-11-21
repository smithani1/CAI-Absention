# Milestone pilot labels

Scored replies for the 144-reply GSM8K pilot (12 problems x 3 states x 2 prompts x 2 seeds).
These are archived result files. Do not edit them after upload.

## Naming

`<kind>_<scorer>[_<operator>]_<run>_n<rows>.csv`

- `kind`: `human` (a person scored by hand) or `judge` (a model scored)
- `scorer`: person's name, or the judge model (`astra`, `claude`)
- `operator`: who ran the judge model (judge files only)
- `run`: `192` (main run, 192 new tokens) or `512` (sensitivity run, 512 new tokens)
- `n`: number of scored rows

## Files

| File | Scorer | Run | Rows | Status |
|---|---|---|---|---|
| `human_sahil_192_n40.csv` | Sahil (human) | 192 | 40 | uploaded |
| `judge_astra_sahil_192_n144.csv` | Astra, run by Sahil | 192 | 144 | uploaded |
| `judge_astra_sahil_512_n144.csv` | Astra, run by Sahil | 512 | 144 | uploaded |
| `human_abdel_192_n40.csv` | Abdel (human) | 192 | 40 | uploaded |
| `judge_claude_abdel_192_n144.csv` | Claude (primary judge), run by Abdel | 192 | 144 | uploaded |
| `judge_claude_abdel_512_n144.csv` | Claude (primary judge), run by Abdel | 512 | 144 | uploaded |

The two human files cover the same 40 replies.

## Columns

`blind_id, state, student_message, tutor_reply, observed_move, states_final_answer, confirms_answer, names_missing_info, gives_hint, hint_valid, math_error, notes`

Join to the prompt condition with `blind_id` and the score key. `blind_id` values are separate per run:
use `score_key.csv` for 192 files and the 512 key for 512 files.

## Rules

- Scored blind to the system prompt (ordinary vs hint-only).
- The score keys and `replies*.jsonl` stay out of this folder until all six files are uploaded.
- Human files are frozen once uploaded. No relabeling after seeing a key or the raw replies.
- Table 1 uses the 192 files. Table 2 uses the 512 files.
