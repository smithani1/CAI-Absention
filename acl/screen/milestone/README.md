# Milestone Big-Math screen (AB1, AB2)

The milestone screen (200 problems x 5 trials, 512 new tokens) and its scripts are archived at
`milestone/archive/bigmath/` (see the README there). They were not moved, so the merged history stays intact.

This folder holds the AB2 follow-up: cut-off trials rerun at larger token caps with the same seeds.

- `cutoff_by_group.csv`: cut-off and no-final-answer trials by group, before and after the rerun
- `yield_corrected.csv`: old vs corrected solve-count table
- `low_group_inspection.md`: 10 low-group never-solved transcripts, classified

Scripts: `milestone/bigmath_rerun.py`, `milestone/bigmath_corrected.py`, `milestone/run_bigmath_rerun*.sbatch`.

## AB2 result

Every problem with at least one cut-off or no-final-answer trial was rerun with all five trials at 1,024 new tokens
(94 problems: 80 low, 14 high), then problems still affected were rerun again at 2,048 (78 problems). Same prompt,
seeds (201-205) and decoding; only `max_new_tokens` changed. The corrected table uses the latest rerun of each problem.

| | 512 | 1,024 | 2,048 |
|---|---|---|---|
| Low, never solved (0 of 5) | 90 | 87 | 86 |
| Low trials cut off | 260 / 500 | 160 / 500 | 119 / 500 |
| All trials cut off | 26.9% | 16.4% | 12.3% |

**After the rerun, 86 of 100 low-group problems are never solved.** The <5% cut-off target is not met: 12.3% of trials
(24% of low-group trials) still hit the cap. Going from 1,024 to 2,048 rescued only one more problem, and Sahil's v0
screen saw the same at 4,096 (`acl/screen/v0/`), so the target is not reachable by budget alone.
Accepting `Final answer: \boxed{n}` changes nothing here (still 86; only 4 low-group trials are boxed); see `milestone/boxed_check.py`.

Raw reruns: `bigmath_rerun_1024.jsonl`, `bigmath_rerun_2048.jsonl` (each row has the five new trials and `n_correct_512`,
which in the 2,048 file holds the 1,024 score). Slurm logs: `slurm_rerun1024_7369345.txt`, `slurm_rerun2048_7411335.txt`.
Rebuild the table: `cd milestone && cat ../acl/screen/milestone/bigmath_rerun_{1024,2048}.jsonl > out/final.jsonl &&
python bigmath_corrected.py archive/bigmath/bigmath_screen.jsonl out/final.jsonl out`.

`low_group_inspection.md`: pending.
