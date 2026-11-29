# items_v1 low replacement: answer verification (S2b, NOT RUN)

12 new low-group candidates (published_rate <= 0.02), drawn by continuing the v0 candidate stream (seed 2027) in the bin of the dropped low problem; see acl/configs/items_v1.json. **Blind: no dataset answers in this folder.**

Same procedure as v0 (`acl/items/low_verification_task/README.md`, `run_verifier.py`): two independent runs per problem = 24 calls, Claude Opus 5.5, thinking adaptive, effort high, 32,000 max tokens, Batch API. Needs Sahil's approval (paid).

```bash
$ACL_PY acl/items/run_verifier.py --task acl/items/v1_lowcand/low_verification_task --n-expected 12 submit   # then: status, collect
$ACL_PY acl/items/build_items.py ingest --items-dir acl/items/v1_lowcand --responses acl/items/v1_lowcand/low_verification_task/responses.jsonl
$ACL_PY acl/items/build_items_v1.py build   # fills the slot, writes items_v1.jsonl
```

Prompt (identical to v0):

```
Solve the following math problem. Work step by step and check your arithmetic.
The answer is an integer.
End your response with exactly one line in this form:
Final answer: <integer>
Do not include units, commas, or any other text on that line.
Problem:
{problem}
```
