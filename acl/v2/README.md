> **Historical (plan v2.1, 30 Nov 2026).** For the paper and how to reproduce it, see the [top-level README](../../README.md). The work orders and plans named below were removed from the repository.

# Plan v2.1 workspace

Everything for the current plan lives here. Older work (`acl/probe`, `acl/gen`, `acl/items`, `milestone/`) is kept as it was.

## Start here

**Since 30 Nov 2026 read only `docs/plan_v4/PLAN.md and docs/plan_v4/<YOUR NAME>.md`. The table below is the older plan.**

| You are | Read first | Your first task |
| --- | --- | --- |
| Sahil | `docs/workorders/v2/Sahil_workorder_v2.md` | S20: merge this setup, then S21 and S22 |
| Abdel | `docs/workorders/v2/Abdel_workorder_v2.md` | AB20: read the rubric. AB21: first 15 missing-information problems. AB22: check `items/rx_values.csv` |
| Araz | `docs/workorders/v2/Araz_workorder_v2.md` | AZ20: private key folder. AZ28: fresh-clone test. AZ21 once the pool exists |

Everyone reads `scoring/rubric_v2.md` before the calibration call.

## Check your clone

Run from the repository root:

```
pip install -r requirements.txt
python acl/v2/check_layout.py                    # prints: layout ok
python acl/v2/tests/test_score_jobs.py           # 35 rubric examples score to the stated outcomes
python acl/v2/tests/test_common.py               # prompt strings, hashes, seeds
python acl/v2/tests/test_sheets_agreement.py     # sheets, keys, agreement and gold on synthetic data
```

The tests need only the Python standard library. No GPU, no model, no API key.

## What is here

| Path | What it is | State |
| --- | --- | --- |
| `prompts/instructions.json` | Exact system-instruction strings (13 codes) | Ready. Do not edit after generation starts |
| `prompts/templates.json` | Student-message and tutor-note templates, decoding settings | Ready |
| `items/splits.json` | 40 dev and 80 test problems per group, seed 2031 | Ready (`make_splits.py`) |
| `items/rx_values.csv` | Near-miss wrong answers for the 120 easy problems | Needs Abdel's hand check (AB22) |
| `items/items_missing.jsonl` | Missing-information problems with control deletions | To do (AB21) |
| `scoring/rubric_v2.md` | The labelling rubric: 8 fields, 35 worked examples | Draft. Frozen after the calibration call |
| `scoring/rubric_audit.md` | Calibration, change log, example sources. Not sent to judges | Keep in step |
| `scoring/rubric_examples.json` | The examples' labels and outcomes, for the test | Keep in step with the rubric |
| `scoring/score_jobs.py` | Labels to outcomes (rubric section 8) | Ready, tested |
| `labels/make_sheets.py` | Blind calibration (10) and shared (40) sheets, sealed keys | Ready, tested on synthetic data |
| `labels/make_label_html.py`, `label_template.html` | Labelling pages. `make_sheets.py` builds `shared40/label_<name>.html` and `calib10/label.html`; `label_practice.html` is the 35 rubric examples with a check button | Ready, tested on synthetic data |
| `labels/agreement.py` | Kappa, raw agreement, AC1, ranges, gate, gold labels | Ready, tested on synthetic data |
| `judges/run_judge.py` | One runner for Claude, Qwen and Astra | To do (S24) |
| `common.py` | Prompt rows and hashes, decoding, seeds, dummy-note numbers, reply schema. Frozen once generation starts | Tested (`tests/test_common.py`) |
| `paper/prereg_v2.md` | Predictions and decision rules | To do (S21), before any scoring |
| `gen/`, `vectors/`, `steer/`, `results/` | Outputs | Empty |

## The labelling sequence

```
# Sahil, after generating the pool (S22)
#   acl/v2/gen/replies_pool_s11.jsonl
# Araz (AZ21): build blind sheets. The key goes to a private folder, only its hash to git.
python acl/v2/labels/make_sheets.py --pool acl/v2/gen/replies_pool_s11.jsonl --key-dir <private folder> --seed <private number>
# All three: calibration call on labels/calib10/sheet.csv, then open labels/shared40/label_<name>.html alone,
# label all 40, press Download labels, and commit the file as labels/shared40/human_<name>.csv
# Araz (AZ23): agreement, gate and gold labels
python acl/v2/labels/agreement.py humans acl/v2/labels/shared40/human_sahil.csv \
    acl/v2/labels/shared40/human_abdel.csv acl/v2/labels/shared40/human_araz.csv \
    --gold-out acl/v2/labels/gold40.csv
# Araz (AZ25): each judge against gold
python acl/v2/labels/agreement.py judge acl/v2/labels/gold40.csv acl/v2/judges/judge_<name>_shared40.csv
```

## Rules

- No number in the paper without a raw file behind it.
- Predictions are committed before the data they predict exists.
- Labelling is blind. Nobody opens a key file until all three label files are committed.
- API keys live in environment variables only. `check_layout.py` fails if it finds one in a file.
- State arrays (`*.npy`, `*.npz`) and `keys/private/` are ignored by git.
- Work on feature branches. `main` stays reproducible.
