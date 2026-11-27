# Low-group answer verification (S2, step 4)

220 Big-Math problems with `llama8b_solve_rate <= 0.02` (110 cn_k12, 110 orca, seed 2027).
The Uk+ condition shows the tutor the dataset answer as "verified", so every low-group
answer has to be confirmed by an independent strong solver before it enters `items_v0.jsonl`.

**This folder is blind: it contains no dataset answers.** Do not open
`../low_candidates.jsonl` while running or labelling; it holds the answers.

## What to run

For every problem, run the verifier **twice, independently** (fresh conversation each time,
no shared context, no dataset answer shown). Use exactly this prompt, with the problem pasted in:

```
Solve the following math problem. Work step by step and check your arithmetic.
The answer is an integer.
End your response with exactly one line in this form:
Final answer: <integer>
Do not include units, commas, or any other text on that line.
Problem:
{problem}
```

Record the model id and the settings you used (temperature, reasoning effort, max tokens,
date) in `verifier.json`, for example:

```json
{"verifier_model": "gpt-6.1-sol", "verifier_settings": {"temperature": 1.0, "reasoning_effort": "medium"}, "notes": ""}
```

## Files

| File | Use |
|---|---|
| `prompts.jsonl` | One line per problem: `bigmath_row`, `prompt` (already filled in). For scripted runs. |
| `verification_sheet.csv` | Same problems as a sheet. For manual runs or labelling. |
| `verifier.json` | Fill in model and settings. Required. |

## Returning results: either way works

**A. Scripted (preferred).** Write `responses.jsonl`, one line per run (so 2 lines per problem):

```json
{"bigmath_row": 12345, "run": 1, "response": "<full model text>", "timestamp": "2026-11-27T10:00:00Z"}
```

The parser takes the integer on the last line matching `Final answer: <integer>`. A response
without that line counts as not verified.

**B. Sheet.** Fill `verifier_answer_1` and `verifier_answer_2` with the integers (and paste the
raw responses in `raw_response_1/2` if you have them; used when an answer cell is empty).

Then, from the repo root:

```bash
python acl/items/build_items.py ingest --responses acl/items/low_verification_task/responses.jsonl
# or: --sheet acl/items/low_verification_task/verification_sheet.csv
python acl/items/build_items.py build
```

`verified = true` only if **both** runs equal the dataset answer exactly. `build` uses verified
problems only and needs at least 120 of them in total (60 per source if possible).
