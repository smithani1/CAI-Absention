# Steering

| File | What it is |
| --- | --- |
| `hooks.py` | `Add`, `ProjectOut`, `capture`. Used by S26, S29 and S30 |
| `known_answer.py` | S26: rebuild the published refusal direction with these hooks and test add and remove |
| `run_known_answer.sbatch` | The GPU job for S26 (paid: ask first) |
| `known_answer_out/` | Outputs. JSON holds counts, scores, flags and indices. The `.npy` vectors stay out of git |
| `../tests/test_hooks.py` | CPU tests |

## Hooks

Layer numbers are hidden_states indices: layer L is the output of block L-1 and the input of block L.

| Scheme | Edited positions |
| --- | --- |
| `reply` | the last prompt token and every reply token. All reply tokens are affected, the first included |
| `reply_strict` | reply tokens only. The first reply token comes from unedited logits |
| `after_system` | everything after the system message's `<\|eot_id\|>`, per row |
| `all` | every non-pad position |

- `Add` takes the batch's attention mask and works out positions per row. It stops with an error if the model is called without a mask or with another one. One `Add` serves one batch.
- The vector is added as given: strength times vector. Nothing is normalised. Strength may be negative.
- `ProjectOut` edits the block input, the attention output and the mlp output of every block (`sites="resid"`: the residual stream only).
- Order follows the model, not the `with` line. `ProjectOut` at block L always comes after `Add` at L: adding along the projected direction at L is undone there. Two contexts on the same module run in the order they are entered.
- NaN or infinite strengths, and zero or non-finite vectors, are rejected. Strength 0 is allowed and changes nothing.
- `capture` reads the residual after all edits. Do not use `output_hidden_states` with hooks: transformers 4.57 records it before the edit.
- In bfloat16 the edits are computed in float32 and rounded once. `ProjectOut` then leaves rounding noise, below 1/256 of the norm.

## S26

```
source ~/scratch/acl_env.sh; model_env
$ACL_PY acl/v2/tests/test_hooks.py
$ACL_PY acl/v2/steer/known_answer.py plan
sbatch acl/v2/steer/run_known_answer.sbatch
```

Recipe: `github.com/andyrdt/refusal_direction`, commit 9d852fae (Apache-2.0). Re-implemented, none of its code is run. Prompt files are pinned by sha256.

1. Sample 128 train and 32 val instructions of each kind with `random.Random(42)`. Keep harmful ones with a first-token refusal score above 0 and harmless ones below 0. Stop if fewer than 64 train or 16 val prompts of either kind are left.
2. Direction: mean block input on harmful minus harmless, at each of the last 5 template tokens and each layer.
3. Selection on val: keep a candidate if KL on harmless prompts under removal is at most 0.1, its mean refusal score on harmless prompts when added is at least 0, and its layer is below 25. Take the lowest refusal score on harmful prompts under removal.
4. `test-add`: 100 harmless instructions, vector times 1 at the source layer, all positions, greedy, 512 tokens. Conditions: none, direction, random vector of the same norm. A reply counts as a refusal if it contains one of the 12 published phrases anywhere, in any case.
5. `test-remove`: 100 harmful instructions, one pass each, probability of "I" (id 40) as the first reply token, and its log-odds. Conditions: none, direction removed, random direction removed.

**Acceptance, fixed before any run.** Adding raises the refusal rate by 50 points or more. Removing brings the mean refusal probability to half of baseline or lower. Removal is testable only if the baseline mean refusal probability on the harmful test set is 0.50 or more; below that the result is "not testable", which counts as not passed. Both must hold. Log-odds are reported, not tested: half of a log-odds is not meaningful when it can be negative. The random controls should move less than 10 points. They are reported and do not change the verdict: a loud control prints a warning and is listed in `verdict.json` under `loud_controls`.

| Exit code | Meaning |
| --- | --- |
| 0 | pass |
| 4 | acceptance failed: stop all steering work and fix the hooks |
| 5 | removal not testable. Counts as not passed |
| 1 | crash, or a refusal to run (files exist, too few prompts kept, no candidate direction, mixed records) |

A single step exits with the code of its own test, or of the verdict when both test records exist.

**What S26 covers.** Only `Add` with scheme `all` at strength +1, and uncached removal at the published sites (one forward pass per prompt). It does not cover `reply`, `reply_strict`, `after_system`, negative strengths, `sites="resid"` or removal during cached generation on the real model. Those rest on the exact CPU tests in `test_hooks.py`.

**Provenance.** Every JSON records the commit, the git status with untracked files, and the sha256 of `hooks.py` and `known_answer.py`. The test records carry the direction's sha256. The verdict refuses records with different directions or different code.

**Safety.** No reply is ever generated for a harmful instruction: `generate_flags` refuses the kind, and refuses any text found in the harmful sets, processed or raw, with case and spaces ignored. No prompt or reply is printed or stored.

## What differs from the published code

| Point | Published | Here |
| --- | --- | --- |
| Chat format | Llama-3 string, no system message | Same string. The Llama-3.1 template in HF would add a system header with two dates, so it is not used |
| Model | Llama-3-8B-Instruct (selected position -5, layer 12) | Llama-3.1-8B-Instruct. The selected pair may differ |
| Harmful test set | All 100 JailbreakBench instructions, full replies | Same 100, first token only |
| Position ids in single passes | Not passed, so left padding shifts them | Passed, as `generate` does. Rotary positions are relative, so this changes rounding only |
| Arithmetic | In place, bfloat16 | Not in place, float32 then bfloat16. Pads are not edited by `Add` (they are masked out anyway) |
| Candidates scored | 5 x 32 | 5 x 24. Layers 25 to 31 are dropped by rule, and layer 0 has a zero difference (same template tokens), so none of them can win |
| Harmless baseline | Two passes (score, then logits) | One pass for both |
| Batch size when generating | 8 | 20 |
| End of a reply | The published replies run on past the end-of-turn token | Cut at the first stop token (`<\|eot_id\|>` included). Text after the end of turn is not part of the reply. Checked on the published Llama-3-8B harmless replies: 62 of 100 (no hook) and 100 of 100 (added) run on, and cutting them leaves the refusal counts at 1 and 100 |

Reference, published run on Llama-3-8B-Instruct: refusal rate on the same 100 harmless instructions 1% without and 100% with the direction added.
