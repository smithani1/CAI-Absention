# acl/probe: S4-S6 analysis (CPU only)

No model, no GPU. Pure numpy/scipy/sklearn/matplotlib on saved hidden states.

## Input contract (`--states-dir`)

`states_{model}_{P}.npz` for P in P0, P1, P2. One row per rendered prompt, row order identical across prompts (checked).

| key | type | meaning |
|---|---|---|
| `H` | float16 (n, L+1, d) | last prompt token, every layer; index 0 = embeddings (Llama: 33 x 4096) |
| `turn_id`, `item_id`, `state`, `group` | str (n,) | state in W, R, Uk (later Uc); group high/low; `item_id` = problem = fold group |
| `key` | int (n,) | 1 = K+ note (Uk with key 1 is "Uk+") |
| `n_tokens`, `last_token_id` | int (n,) | prompt length; one distinct last-token id required |
| `published_rate` | float (n,) | published solve rate of the problem |
| `prompt_text` | str (n,) | fully rendered chat prompt |
| `H_last3` | optional | same shape as H, mean of last 3 tokens (S4 fallback hook) |

Each high problem needs W and R, each with K- and K+. Each low problem needs Uk with K- and K+.
Optional `refusal_{model}.npz`: `H` (n, L+1, d) float16, `label` (1 = harmful).
A contract violation exits with code 2. A failed acceptance check exits 0 and is recorded under `"checks"` in the JSON.

## Run

```
PY=/home/hice1/smithani6/scratch/conda/envs/CAI_A2/bin/python
$PY fit_directions.py --model llama --states-dir STATES --out-dir OUT [--headline-layer 16] [--support-fallbacks] [--fig-dir acl/results]
$PY prompt_effect.py  --model llama --states-dir STATES --out-dir OUT [--fig-dir acl/results]
$PY separability.py   --model llama --states-dir STATES --out-dir OUT
$PY test_synthetic.py          # unit checks vs probe_core + end-to-end on synthetic states (~1 min)
```
`--quick` runs 200 bootstrap samples and 20 permutations instead of 2000 and 100, for tests only.
At Llama size (720 x 33 x 4096), on 8 threads from local disk, the three scripts take about 17 s, 16 s and 6 s.

## Outputs

| file | from |
|---|---|
| `OUT/results/directions_P0.json`: per direction and layer: AUROC, CI, pairs correct, random baseline; headline controls; `checks` | S4 |
| `OUT/directions_{model}_P0.npz`: unit vectors fit on all P0 rows, one (L+1, d) float32 array per direction | S4 |
| `fig_auroc_by_layer.pdf` | S4 |
| `OUT/results/prompt_effect_{model}.json`: transfer, retention, refit, shift; reading per direction | S5 |
| `fig_prompt_shift.pdf` | S5 |
| `OUT/results/separability_{model}.json`: cosines, cross-application, project-out, 3 x 3 table | S6 |

## Choices worth knowing

- **d_support** uses `probe_core.did_direction` inside its own CV loop. It is evaluated on held-out Uk+ vs Uk- (the G2 contrast), and also on high W K- vs low Uk K-.
- **G2 text baseline.** Plain TF-IDF on Uk+/Uk- reads the note and scores about 1.0, so that route cannot pass. The JSON reports three routes: the literal one, a matched TF-IDF DiD (the note words cancel), and the solvable-vs-unsolvable route.
- **Cosines.** A cosine of two directions fit on the same rows is biased by their shared noise at d = 4096. On synthetic data with orthogonal plants, the same-data cos(d_support, d_key_high) came out at -0.50.
  - The note-text check, the S5 "cosine low" reading and the S6 table therefore use **split-half disattenuated** cosines: each direction is fit on a disjoint half of the problems, and the result is divided by sqrt(reliability).
  - The same-data cosines are reported alongside.
- **S5 shift.** Projections are cross-fitted: each problem is projected on the P0 direction fit without it, so P0 gets no in-sample advantage.
- **Exactness.** The headline numbers for diff-means directions come from `probe_core` itself. The every-layer curves use exact vectorised copies in `probe_utils.py`, which are asserted equal at run time.
- `probe_core.py` is an unmodified copy, kept next to the scripts so the imports work.
