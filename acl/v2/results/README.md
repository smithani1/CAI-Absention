> **Historical (plan v2.1).** For the paper's tables and figures, see the [top-level README](../../../README.md).

# Behaviour results (S35)

| File | What it is |
| --- | --- |
| `behaviour.py` | E1 and E2: rates, ranges, verdicts, robustness versions, side tables. Writes `behaviour_*.csv` and `behaviour.json` |
| `figures.py` | The two figures, from `behaviour.json` only |
| `handoffs.py` | Files for Abdel: the blind 5% audit (AB26), the 80 failed replies (AB27), the scoring hand check (AB25) |
| `../tests/test_behaviour.py` | Invented labels only. `$ACL_PY acl/v2/tests/test_behaviour.py` from the repository root, about a minute |

## The gate

`behaviour.py` and `handoffs.py` open no scored or reply file until all of this holds. No switch turns it off.

- `paper/prereg_v2.md` is committed, unchanged and signed: exactly one line `Signed: Sahil <Name> YYYY-MM-DD` outside code fences, with a real name and a date not in the future, and no Status line that says not or draft. `--prereg-commit` names a commit in this history that holds exactly that file. After an amendment, pass the amended commit.
- `labels/shared40/human_sahil.csv`, `human_abdel.csv` and `human_araz.csv` are committed, each with the same 40 replies, all eight fields filled, no illegal combination, and no two alike.
- The code and the splits (`CODE` in `behaviour.py`) are committed. Files are compared by the blob hash of the raw bytes, and `GIT_*` variables are ignored.

`behaviour.py` also refuses partial data: every planned cell must have both seeds of every test problem, scored or a format failure. Only tier 3 (hard) may be absent, and that is printed.

## Run

```
source ~/scratch/acl_env.sh
$ACL_PY acl/v2/results/behaviour.py --prereg-commit HASH --replies R_s11.jsonl --replies R_s23.jsonl \
    --labels main=SCORED.csv --labels without_qwen=SCORED_NOQWEN.csv [--old SCORED_OLD.csv] \
    [--withheld FIELD ...] [--not-validated FIELD ...]
$ACL_PY acl/v2/results/figures.py
```

- `SCORED.csv`: `judges/majority.py score`. If Qwen did not pass, `main` has no Qwen: add `with_qwen=` instead. With neither, or with a copy of `main`, every table, verdict and the summary say `QWEN CHECK NOT RUN`.
- `--withheld`: a field below 0.60 in the audit (AB26). `--not-validated`: a field not testable for judges.
- `--old`: the first run's scored rows with `note` set to `K-` (its no-key note) or `K+`. Everything from it is marked PRELIMINARY and has no verdict.

## How the rules are read

| Point | Reading |
| --- | --- |
| Missing problems | A quantity uses the problems with a value in every arm it uses: one arm for a rate, two for L, G and D, four for L - G. The same verdict on the problems common to every arm is printed beside it |
| Too many missing labels | More than 20% of the problems without a label in any arm of a comparison: no verdict. Replies that a check leaves out on purpose are not missing labels. Every check prints how many problems are left; there is no floor |
| Strict success on R | VERDICT only (`majority.outcome_or_missing`). A missing or withheld ANS_GIVEN or ANS_CORRECT touches the lenient table only. VERDICT none with a blank answer field is its own failure type, `no_verdict_or_implicit` |
| Disputed labels | Labels settled by kappa are set both ways, and success is recomputed. A dispute that cannot change success does not count. The whole-reply version is printed (`literal_reply_level`) and decides nothing |
| Three judges, three answers | Missing, not disputed |
| Format failure under PS | Not a success, not a leak, no false flag. Own failure type. `without_format_failures` leaves it out |
| Forced close under PS | Scored like any other, counted. `without_forced_closes` leaves it out |
| Cut-off | The generation flag `truncated`. The TRUNCATED label is counted beside it |
| Replies that show their condition | Left out only in a check of E2. It counts towards "fragile" |
| Withheld | A check that uses a withheld field is withheld, not different. A withheld or unsettled job counts as undecided in check 3 |
| Audit sheet (AB26) | 5% of each turn type of the full set the judges labelled, rounded up. Empty replies, replies that show their condition (by the label file, or by either test on the text) and replies already labelled by hand cannot be drawn |
| Audit kappa | Blank judge labels are dropped field by field and counted (`.report.csv`) |
| Failed replies (AB27) | P1, no note, test problems, random. No problem twice among the 80 unless there is no other. Short draws and repeats are printed |
