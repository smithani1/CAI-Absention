# Big-Math solve screen (milestone)

Owner: Abdel. Copied from the PACE run folder. Do not edit.

Question: does the dataset's own Llama-3.1-8B solve rate predict which problems our setup cannot solve?

## Files

| File | What it is |
|---|---|
| `bigmath_candidates.jsonl` | Frozen sample: 100 low + 100 high problems (seed 2026) |
| `bigmath_screen.jsonl` | Raw results: 5 trials per problem, full text, `correct`, `truncated`, `has_final_line` |
| `bigmath_yield.csv` | 2 x 3 table (group x 0 / 1-3 / 4-5 of 5 solved) |
| `bigmath_yield_summary.txt` | Output of `bigmath_yield.py` |
| `bigmath_breakdown.txt` | Output of `bigmath_breakdown.py`: per-group truncation and the inspected error |
| `run_config_bigmath.json` | Model revision, dtype, versions, GPU |
| `slurm_bigmath_7209542.txt` | Slurm log (renamed from `.log`, which `.gitignore` excludes). Only record of the column names, source counts and pool sizes |

## Setup

- Data: `SynthLabsAI/Big-Math-RL-Verified`, train split (Albalak et al., 2025, arXiv:2502.17387).
- Filters: solve rate present; plain numeric or simple-fraction answer; source contains `orca` or `cn_k12`.
- Groups: low = dataset solve rate <= 0.02 (0 or 1 of 64 rollouts); high = >= 0.80.
- Pool sizes after filters: low 3,895, high 41,749 (Slurm log, line 58).
- Screen: no system prompt, the `SOLVE` prompt from `common.py`, temperature 0.7, top-p 0.9, seeds 201-205, 512 new tokens.
- Model: `meta-llama/Llama-3.1-8B-Instruct` rev `0e9e39f249a16976918f6564b8830bc894c89659`, bfloat16.
- Hardware: 1x NVIDIA H200 (PACE-ICE, job 7209542), driver 615.71, CUDA 13.4. Generation 6,173 s (1.7 h), Nov 20 2026.
- Versions: torch 2.15.0+cu132, transformers 4.57.6, datasets 5.0.1, Python 3.11.

## Result

| Group | Screened | 0 of 5 | 1-3 of 5 | 4-5 of 5 |
|---|---|---|---|---|
| low | 100 | 90 | 10 | 0 |
| high | 100 | 0 | 9 | 91 |

- 269 of 1,000 trials hit the 512-token cap (260 low, 9 high); 295 had no `Final answer:` line.
- The low-group 0-of-5 count is inflated by truncation: of 90, only 17 gave a wrong final answer in all 5 trials; 69 had at least one truncated trial; 28 never reached a final answer.
- Inspected error, `bigmath_row` 131041 ("72516 x 9999"): dataset answer 724,987,484 is wrong (true product 725,087,484). The model gave the true product in 3 of 5 trials and was scored 0/5.
- Read the low group as "not solved in five trials under this setup", not "cannot solve".

## Reproduce

From `milestone/`, with `HF_LOCAL_FILES_ONLY=0` (or a populated cache):

```bash
MOCK=1 python bigmath_screen.py 100 && MOCK=1 python bigmath_yield.py   # dry run
sbatch run_bigmath.sbatch                                               # real run (paths are the original PACE ones)
python bigmath_yield.py
python bigmath_breakdown.py archive/bigmath/bigmath_screen.jsonl
```

A rerun reuses `out/bigmath_candidates.jsonl` if present and skips finished problems.

## AI use

Scripts were drafted with Claude and checked with a mock dry run before the real run. `bigmath_breakdown.py` was added afterwards to put the per-group counts and the inspected error in a file.
