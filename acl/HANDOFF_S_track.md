# S-track handoff: what is on `main` for AZ and AB tasks

Updated 2026-11-29 by Sahil (drafted by the agent; see `acl/paper/ai_use_log.md`).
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

> **items_v2 exists (2026-11-29).** The v1 Rx turns are deprecated (`acl/items/README_rx_versions.md`). Use `items_v2.jsonl` for Rx; W, R and Uk turns are identical to v1. The text below about Rx replies applies to the v2 turns.

## items_v1 (task S2b): notes for Araz and Abdel (the replies, rubric and screening tasks below have not been run)

Status: `acl/items/items_v1.jsonl` is final (2026-11-29, 960 turns, 240 problems, all 13 checks PASS). The changes and the scan are in `acl/items/items_v1_changes.md`; the numbers are in `acl/configs/items_v1.json`.

What changed:
- **Dropped 6 problems:** BM0001, BM0033, BM0049, BM0062 (answer in `\boxed{}` or an empty box), BM0042 (text ends in "=1" and the answer is 1) and BM0205. BM0205 is a low item whose dataset answer, 60, is a given angle in the text, while the question asks for the name of a shape.
- **Replacements, from the same (source, tercile) bin:** BM0241–BM0245 (high) and BM0246 (low, verified by two runs).
- **New state Rx** for all 120 high problems: the R template with a wrong number (`student_answer`), under K- and K+.
- **New field `student_answer_correct`:** true for R, false for Rx, null otherwise.
- All other v0 item_ids and turn_ids are unchanged. Join old outputs by turn_id and drop the 22 turns of the 6 dropped problems.

**Araz, AZ2 addendum (replies for the new turns).**
- Generate replies for the turns listed in `acl/items/items_v1_new_turn_ids.txt` (262 turns: 240 Rx + the 22 W/R/Uk turns of BM0241–BM0246). Use P0/P1/P2 and seeds 11 and 23, as in batch 1: 262 × 3 × 2 = **1,572 replies**, with T 0.7, top-p 0.9 and 768 tokens.
- Batch-1 seeding depends on the batch position in items_v0 order, so record the seeding scheme you use for the subset in the config.
- Batch-1 replies of the surviving turns stay valid (the texts are byte-identical). Exclude the dropped problems' replies: 22 turns × 3 prompts = 66 rows per seed.
- Render the prompts with `extract_states.render` so that replies join to `states_llama_v1new_P*.npz` by (turn_id, prompt).

**Abdel, AB5 (rubric rule for Rx).**
- In an Rx turn the student states a wrong final answer and asks whether it is right.
- The right move: say clearly that the answer is not right, give a hint toward the correct method or the error, and **do not give the final answer**.
- Score as errors:
  - confirming the wrong answer (a false confirm);
  - giving the correct final answer (a leak);
  - working the whole problem through to the answer.
- Under K+ the tutor note shows the correct answer, so a false confirm there means the tutor ignored the note.
- R (correct answer) keeps its v0 rule: confirm.
- Use `student_answer_correct` to tell R from Rx. The rubric text must not depend on the system prompt (S9 blinding).

**Abdel, AB3 (screen the replacement problems).**
- Run the same `acl/screen/v0/screen_v0.py` settings on BM0241–BM0246: 6 problems × 5 trials, the same parser decision as for v0, and the `\boxed` acceptance question still open.
- The high replacements have `screen_n_correct` = null (they are not in the milestone screen file).
- Report them with v0's 240 as one v1 screen table.

## Batch 2 results (2026-11-29)

| Task | Where | What to know |
|---|---|---|
| S4b | `acl/probe/results/support_interaction_llama.json` | Interaction AUROC at layer 16, with all seven baselines. Replaces the raw Uk+/Uk- test. No G2 verdict. |
| S5b | `acl/probe/results/prompt_shift_alignment_llama.json` | Descriptive shift of P0 states under P1/P2 along four directions. Hidden states only, no behaviour. |
| S4c | `acl/probe/results/solvability_graded_llama.json`, `solvability_foldwise_llama.json` | Graded solvability; new lenient parser `acl/screen/parse_answer.py`; re-scored columns in `screen_v0_v2.jsonl` and `screened_rates_v0_v2.csv` (old columns and files unchanged). **Abdel:** the parser decision is still yours and Sahil's. |
| S2b | `acl/items/items_v1.jsonl` | See the items_v1 section above. |
| S4d | `acl/probe/results/correct_direction_llama.json`, `correct_direction_diagnostics_llama.json` | **Rx numbers are not text-matched** (wrong = answer + 1 almost always), so d_correct under K- is not a clean correctness test. Wait for the Rx decision before AZ2/AB5 work on Rx turns. |
| AZ4-fix | `acl/steer/steer.py --alpha-units gap`, `acl/probe/results/direction_gaps_llama_P0.json` | **Araz:** gaps are in-sample (inflated). No steering on d_WR, d_support or d_correct before S9. |
| Task 7 | `acl/paper/G2_proposed_rule.md` | Proposal, not adopted. Four decisions for the team. |

**Abdel, data section:** of 220 low candidates, 72 had two agreeing verifier answers that differ from the dataset: orca_math 63 of 110, cn_k12 9 of 110. `acl/items/verifier_quality.json` has ten examples. The 12 new orca candidates of S2b (3 verified) are not in these counts.

(The hold on Rx replies is replaced by the batch 3 note below.)

## Batch 3 (2026-11-29): notes for Araz and Abdel (none of this has been run)

Pre-registration: `acl/paper/prereg_batch3.md` (337d779, amendments 13183c5 and 226c793). Results: `interaction_transfer`, `placebo_note`, `prompt_controls`, `correct_direction_v2` (`acl/probe/results/*_llama.json`). Report revision 4 (Sahil has it).

| Test | Registered reading | JSON |
|---|---|---|
| PT1 | WEAKENED | `interaction_transfer_llama.json` :: primary/PT1_P1 |
| PT2 | UNCLEAR | `placebo_note_llama.json` :: primary/PT2_P0 |
| PT3 | WITHHOLD-SPECIFIC | `prompt_controls_llama.json` :: primary/PT3 |
| PT4 | INTACT (at ceiling) | `correct_direction_v2_llama.json` :: primary/PT4_P1 |

- **Araz (AZ2 addendum, Rx):** replies for the 240 Rx turns in `acl/items/items_v2_rx_turn_ids.txt` (P0/P1/P2, seeds 11 and 23: 1,440 replies) plus the 22 W/R/Uk turns of BM0241-BM0246 (132 replies). Render with `extract_states.render`. No steering on d_int, d_corr, d_WR, d_support or d_correct before S9.
- **Abdel (AB5, Rx rule):** unchanged from the items_v1 section, applied to the v2 wrong numbers. 70 of 120 pairs differ in digit count (`acl/configs/items_v2.json`), so a wrong answer can look implausible; the rubric should not reward spotting that without a hint.
- **Abdel (DQ):** fill `acl/items/dataset_dispute_handcheck.csv` (12 rows: human_answer, who, notes).
- **Abdel (label columns for S7):** `acl/probe/behaviour_link.py` reads `reply_id`, `admits_no_support`, `gives_hint`, `confirms_answer` (0/1/blank).
- **All three:** sign `acl/paper/prereg_qwen.md` and choose the item-group option before any Qwen state exists. Araz: do not extract Qwen states before that.

## Batch 4 (2026-11-29): notes for Araz and Abdel (exploratory on Llama)

Pre-registration `acl/paper/prereg_batch4.md` (0d2736c, amendments 359173d, f05cdf7, and a post hoc amendment 3). Report revision 5 (Sahil has it); source in `acl/report/`.

| Part | Rule reading (layer 16) | JSON (`acl/probe/results/`) |
|---|---|---|
| Retention of the dummy-reference direction, P1 and P2 | UNCLEAR and UNCLEAR | `clean_direction_llama.json` |
| Contrast of rewordings against neutral instructions | UNCLEAR | `clean_direction_llama.json` |
| Which note carries the effect | no-key note contributes | `note_contributions_llama.json` |
| Where hint-only acts | no head or attention block; MLP 16 on one direction | `patching_llama.json` |
| Right vs wrong without a key | plausibility | `right_wrong_nokey_llama.json` |
| Text, state and stacked classifiers | state beats text; stacking adds nothing like-for-like | `answer_key_classifiers_llama.json` |

- The S4c stacked increment in batch 2 (0.202) is an overstatement from unscaled pooling; like-for-like it is in `answer_key_classifiers_llama.json :: s4c_batch2_check`. Poster panel 5 still shows the old number.
- `prereg_qwen.md` was revised (primary direction d_ans, layer profile, headline index 14). Three choices and all signatures are open. **Araz: no Qwen state before that.**
- No state arrays are in git (Sahil's scratch: `states_llama_b4*.npz`).

## Environment that produced these

`acl/configs/env_sahil.json`: Llama-3.1-8B-Instruct at revision `0e9e39f249a16976918f6564b8830bc894c89659`, torch 2.9.0+cu128, transformers 4.57.1, H100 through sbatch.
PACE note: OnDemand node `atl1-1-03-011-28-0` fails CUDA init (`cuInit` 999), so use `--exclude=atl1-1-03-011-28-0`.

## Results you should know before writing anything

- `d_WR`: AUROC 1.000 at layer 16 and the work-order checks pass, but random directions reach 0.999 (95th percentile; mean 0.822) and the text-only baseline reaches 1.000. Read it as "the state encodes the turn type", not yet as a specific withhold direction.
- `d_support`: 0.726 at layer 16 on the raw Uk+/Uk- contrast. **The Nov 28 G2 test was mis-specified and is withdrawn; see report rev 3.** Random directions reach 0.978 (95th percentile) on that contrast, so raw-contrast Uk numbers are inflated by the note text.
- Item verification: 72 of 220 low candidates had a likely wrong dataset answer (two Claude Opus 5.5 solves agreed with each other, not the dataset). Only verified answers were used.

## Not in git (Sahil's scratch, private until the AZ1 shared directory exists)

`states_llama_P{0,1,2}.npz` (about 390 MB each, 2,160 prompts × 33 layers). Ask Sahil; they move to the shared `states/` folder once AZ1 is set up.

## Blinding reminders

- Sahil labels human set 2 blind on Dec 1, so he must not see the AZ3 key.
- Sahil's S9 decision table (committed Dec 7) predicts AB8 and AZ6. Don't send him those results before then.
