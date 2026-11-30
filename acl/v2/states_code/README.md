# State extraction v2 (S27)

| File | What it is |
| --- | --- |
| `extract_states_v2.py` | Extraction, checks, and the loader (`load`, `Store`) |
| `check_states.py` | Reloads every file and checks hashes, counts, plan, replies, join. CPU |
| `run_states.sbatch` | The GPU job (paid: ask first) |
| `../tests/test_states.py` | CPU tests on a tiny random Llama and synthetic replies |

Files: `$ACL_STATES/v2/states_v2_{tier}_{code}.npz` (default `~/scratch/Abstention/states/v2`), each with a `.json` (sha256, settings), and one `report_*.json` per run. No reply or prompt text is stored.
Rows: tiers 1a (P0, P1, P2x: 1,080), 2 (nine codes: 3,240), 1c (P0, P1, P2x: 360), seed 11. 4,680 rows, 15 files, 3.80 GB. Not compressed: zlib saves 23% (measured on old states), and loading would be slower. Under 4 GB either way.

## What is saved

n = prompt tokens, m = reply tokens (`new_ids`, so no stop token). Positions count from 0. Layer L = `hidden_states[L]`, L = 0 to 32; L = 32 is **after** the final norm, as in the old files (`steer/hooks.py` captures 32 before it).

| Array `[rows, 33, 4096]` | Positions |
| --- | --- |
| `last` | n - 1, the last prompt token. This state **predicts** reply token 1 |
| `r16` | mean of n .. n + min(16, m) - 1: the states **at** reply tokens 1 to 16. `n_r16` = min(16, m) |
| `all` | mean of n .. n + m - 1 |

Means are float32, stored float16. `max_abs` (rows, 3) is the largest |value| before the cast. An empty reply has `empty` True and NaN in `r16` and `all`; `last` is valid. Replies under 4 tokens are kept: E4 leaves them out with `n_new < 4`.

## Loader

```
import sys; sys.path.insert(0, "acl/v2/states_code")
from extract_states_v2 import load, n_tokens, Store
ids, h = load("1a", "P1", "r16")           # item_ids, float32 [360, 33, 4096]; layers=[8, 16] keeps two layers; out= another folder
m = n_tokens("1a", "P1")                   # {item_id: sampled reply tokens, stop token not counted}
s = Store("1a", "P1"); s["n_new"]; s["turn"]; s.keys; s.by_id("last")
```

`keys` is item_id without the code (`BM0001-W-K0`). Within a tier it is the same list for every code. Join 1a and 2 on it.

## --mode (default split)

`single` is one call on prompt + reply. `split` is one call on the prompt, then one on the reply with the key-value cache. Every token goes through once in both, so the cost is the same.
In bf16 a call's rounding depends on its length. A small bf16 Llama on CPU (8 layers, width 256, 200 tokens alone and as the start of 300) gave `last` differences of 5e-4 to 2e-2, above the 1e-3 that S27 allows.
The old states came from prompt-only calls, so `split` is expected to reproduce them exactly and `single` is expected to fail the join. Neither has been measured on the GPU.
The preflight (26 rows x 3 passes) measures both modes against a prompt-only pass and the old states, before anything is stored, and stops if the chosen mode fails.

## Checks

1. Before: the reply file equals the plan of the whole tier (ids, prompt hashes, seeds, sampling, text = tokens, no stop token); prompt token counts; last token id 271; the 240 old no-note W prompts equal the v2 K0 prompts as text.
2. Preflight: every value finite and below 65504 in size (checked again before each file is written); causality on 20 rows (`last` equals a prompt-only pass), join on 6 rows.
3. After: one last-token id, no NaN or inf outside empty replies, float16 range, row count, 20 reruns (all three read-outs), join of all 240 W rows under P0 and P1.

Every 1e-3 is the largest absolute difference of float16 values read as float32, over all layers and dimensions, as in `extract_states_b4.py`. It is not relative.
Exit codes: 0 pass, 4 a check failed, 1 refusal or crash. Finished files are checked and skipped on resume; they are never replaced, and a file made with other settings, code or replies stops the run.
Disk: refuses under 8 GB. `statvfs` sees the whole file system, so give the free quota (limit minus usage in `pace-quota`) as `--free-gb`.
