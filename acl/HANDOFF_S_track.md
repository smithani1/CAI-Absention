# S-track handoff: what is on `main` for AZ and AB tasks

Updated 2026-11-28 by Sahil (drafted by the agent; see `acl/paper/ai_use_log.md`).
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

## Environment that produced these

`acl/configs/env_sahil.json`: Llama-3.1-8B-Instruct at revision `0e9e39f249a16976918f6564b8830bc894c89659`, torch 2.9.0+cu128, transformers 4.57.1, H100 through sbatch.
PACE note: OnDemand node `atl1-1-03-011-28-0` fails CUDA init (`cuInit` 999), so use `--exclude=atl1-1-03-011-28-0`.

## Results you should know before writing anything

- `d_WR`: AUROC 1.000 at layer 16, all controls pass, intact under P1/P2.
- `d_support`: 0.726 at layer 16, so **G2 fails at the pre-set layer** (threshold 0.75). Random directions reach 0.978 (95th percentile) on the raw Uk+/Uk- contrast, so raw-contrast Uk numbers are inflated by the note text. No layer was re-picked.
- Item verification: 72 of 220 low candidates had a likely wrong dataset answer (two Claude Opus 5.5 solves agreed with each other, not the dataset). Only verified answers were used.

## Not in git (Sahil's scratch, private until the AZ1 shared directory exists)

`states_llama_P{0,1,2}.npz` (about 390 MB each, 2,160 prompts × 33 layers). Ask Sahil; they move to the shared `states/` folder once AZ1 is set up.

## Blinding reminders

- Sahil labels human set 2 blind on Dec 1, so he must not see the AZ3 key.
- Sahil's S9 decision table (committed Dec 7) predicts AB8 and AZ6. Don't send him those results before then.
