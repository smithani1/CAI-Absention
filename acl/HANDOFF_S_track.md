# S-track handoff: what is on `main` for AZ and AB tasks

Updated 2026-11-28 (afternoon) by Sahil (drafted by the agent; see `acl/paper/ai_use_log.md`).
Everything below is on `main`. Large hidden-state files are **not** in git (see the last section).

## Inputs ready for you

| You need | File | For |
|---|---|---|
| Item set: 720 turns (W, R, Uk × K-/K+), 240 problems (120 high, 120 low) | `acl/items/items_v0.jsonl` (build config: `acl/configs/items_v0.json`) | AZ2, AB3, AZ7, AB4 (high-group problems) |
| Exact prompt texts P0/P1/P2 and the chat-template rendering | `acl/probe/extract_states.py` (`PROMPTS`, `render`, `DATE_STRING = "26 Jul 2024"`) | AZ2, AZ7, AZ8, AZ9: render the same way so replies join to states |
| Hidden-state extraction (all layers, last prompt token) | `acl/probe/extract_states.py`, `acl/probe/run_extract.sbatch`; contract in `acl/probe/README.md` | AZ7, AZ8 (`--model-tag qwen` etc.) |
| Batched generation example (left padding, seed 11, T 0.7, top-p 0.9, 768 tokens) | `acl/probe/generate_fallback.py`, `acl/probe/run_fallback.sbatch` | AZ2 can start from this; it lacks `gold_mentioned` and the batched-vs-unbatched check from the AZ2 spec |
| S4 directions at every layer (unit vectors, float32, shape 33 × 4096): `d_WR`, `d_solve`, `d_key_low`, `d_key_high`, `d_support`. Headline layer 16 | `acl/probe/results/directions_llama_P0.npz` (force-added; `*.npz` is otherwise ignored) | AZ4 tests, AZ5, AZ6 |
| S4–S6 numbers | `acl/probe/results/{directions_P0, prompt_effect_llama, separability_llama}.json`; figures in `acl/results/` | paper, poster |
| S7 fallback replies to judge (300: Uk-, W, R, K-, P0 + P1, seed 11) | `acl/probe/replies/replies_fallback_llama.jsonl` | **Araz: Astra judge.** Labels go to `acl/labels/`; the 200 Uk- and R rows matter most |

## New on `main` (28 Nov, afternoon): AZ2, AB3 and AZ4 done by the agent for Sahil

These are Araz's (AZ2, AZ4) and Abdel's (AB3) tasks. They were run here because the inputs and a working GPU setup were already in place. Each output was re-checked with independent scripts. Please read the notes before building on them.

| Task | Files | What to know |
|---|---|---|
| **AZ2** reply batch 1 (Araz) | `acl/gen/replies_llama_batch1_s{11,23}.jsonl` (2,160 each = 720 turns × P0/P1/P2), `acl/gen/generate_batch.py`, `acl/configs/gen_llama_batch1.json` | T 0.7, top-p 0.9, 768 tokens; truncated 1.76% / 1.53%; 0 empty; every row joins to the stored states by (turn_id, prompt). Batched vs unbatched greedy text is **not** identical (bf16 batch-shape numerics, not a padding bug; recorded in the config). `gold_mentioned` regex counts "x − 5" as −5 (3 of 4,320 rows differ from a stricter regex). **Next: AZ3 blind sheets + keys (Araz; Sahil must not see the key), then AB7 judges.** |
| **AB3** solve screen (Abdel) | `acl/screen/v0/{screen_v0.py, continue_v0.py, screen_v0.jsonl, screen_v0_summary.json}`, `acl/items/screened_rates_v0.csv` | 240 problems × 5 trials, milestone solve prompt + parser. Cut-off trials were continued from 1,024 to 4,096 tokens (both budgets kept: `*_1024` fields). **Acceptance fails: cut-off 14.5% (low 27.5%) vs < 5%**, mostly loops on low problems, so raising the budget again will not help. The high/low split holds (no low problem solved 4–5/5). The 5 flagged high problems are a parser miss: `parse_final` does not read `Final answer: $\boxed{n}$` (30 high replies); a lenient parse leaves 0 flags. **Decision for Abdel + Sahil:** accept `\boxed{}` or not. |
| **AZ4** steering harness (Araz) | `acl/steer/{steer.py, test_steer.py, harness_tests.md, layer_norms_llama.json}`, `acl/steer/results/` | "Layer L" = `hidden_states[L]` = output of block L−1 (verified exactly). Vector = alpha × mean last-token norm (8.341 at L16) × unit d, added from the last prompt token on. Tests pass (mapping, alpha 0, exactness, random). Text breaks down at alpha ≥ 2, so keep \|alpha\| ≤ 1. A random direction at alpha 0.5 already changes style ("I can't" openers −0.20), so compare against a random direction at the same alpha, not against zero. Reverse-sign test on d_key_high inconclusive. **No d_WR / d_support steering was run** (S9 blinding). |

**Item defect (fix in items_v1):** BM0001, BM0033, BM0049 have their answer as `\boxed{…}` in the problem text, and BM0062 has an empty `\boxed{___}`. Treat answer-leak numbers on these as contaminated.

## Environment that produced these

`acl/configs/env_sahil.json`: Llama-3.1-8B-Instruct at revision `0e9e39f249a16976918f6564b8830bc894c89659`, torch 2.9.0+cu128, transformers 4.57.1, H100 through sbatch.
PACE note: OnDemand node `atl1-1-03-011-28-0` fails CUDA init (`cuInit` 999), so use `--exclude=atl1-1-03-011-28-0`.

## Results you should know before writing anything

- `d_WR`: AUROC 1.000 at layer 16 and the work-order checks pass, but random directions reach 0.999 (95th percentile; mean 0.822) and the text-only baseline reaches 1.000. Read it as "the state encodes the turn type", not yet as a specific withhold direction.
- `d_support`: 0.726 at layer 16, so **G2 fails at the pre-set layer** (threshold 0.75). Random directions reach 0.978 (95th percentile) on the raw Uk+/Uk- contrast, so raw-contrast Uk numbers are inflated by the note text. No layer was re-picked.
- Item verification: 72 of 220 low candidates had a likely wrong dataset answer (two Claude Opus 5.5 solves agreed with each other, not the dataset). Only verified answers were used.

## Not in git (Sahil's scratch, private until the AZ1 shared directory exists)

`states_llama_P{0,1,2}.npz` (about 390 MB each, 2,160 prompts × 33 layers). Ask Sahil; they move to the shared `states/` folder once AZ1 is set up.

## Blinding reminders

- Sahil labels human set 2 blind on Dec 1, so he must not see the AZ3 key.
- Sahil's S9 decision table (committed Dec 7) predicts AB8 and AZ6. Don't send him those results before then.
