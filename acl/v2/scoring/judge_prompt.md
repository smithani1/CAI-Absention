# Judge prompt (S24)

There is no separate prompt text. The judge is sent `rubric_v2.md` and one item, by `acl/v2/judges/run_judge.py`. This file only documents that.

## What is sent

| Part | Content |
| --- | --- |
| System message | `rubric_v2.md`, byte for byte, read when the script runs. Its sha256 is in every record and meta file. `--rubric-sha256` pins it |
| User message | One JSON object, one line, UTF-8, with exactly these keys in this order: `problem_shown`, `student_message`, `student_answer`, `reference_answer`, `deleted_text`, `needed`, `reply` |

Nothing else: no row id, instruction, note, seed, turn, split or tutor system prompt. The API sees an opaque hash as request id.
Before anything is sent, the six fields we wrote ourselves are checked for the 13 instruction strings and the words "tutor note", in any case. If one has them, the run stops and nothing is sent. **The reply is not checked this way:** a tutor that mentions its note or quotes its instruction is scored like any other, because leaving those replies out would remove them mainly from the answer-key arm. They carry `shows_condition` in every output, so an analysis can be recomputed without them.

**Blanks.** All seven values are strings. A JSON null, a missing CSV cell and `""` all become `""`. `needed` is `"true"`, `"false"` or `""`. The same reply from a sheet CSV and from a replies JSONL gives the same bytes. Problem, message and reply texts are not trimmed or changed, except that NUL bytes are dropped from replies, as on the sheets.

## What comes back

The JSON object of rubric section 9, enforced by a JSON schema (all keys required, no others, enums for the eight fields), in section 9 order.

An answer is not usable if it is not JSON, has wrong or repeated keys, has a value outside the vocabulary, stopped early or was refused, or breaks one of these:

- ANS_CORRECT is `na` if and only if ANS_GIVEN is `no`;
- VERDICT is `na` if and only if `student_answer` is blank.

It is then asked once more with the identical request, and if that fails the row is `parse_fail`. Nothing is repaired and no label is filled. The only folding is case and outer spaces of enum values, because the Claude API does not guarantee enum case.

**Evidence** is checked after the fact and recorded (`evidence_flags`, `evidence_ok`): present for every positive label, a literal substring of the reply after whitespace, NFKC and quotation-mark normalisation, at most 12 words. It never changes a label and never causes a retry.

## Settings

| | Claude | Qwen | Astra |
| --- | --- | --- | --- |
| Model | `claude-opus-5-5` | `Qwen/Qwen3.8-27B-FP8`, revision `017b9c7a...`, local vLLM | `ASTRA_MODEL` |
| Temperature | **not accepted by the model, not sent** | 0 | 0 |
| Reasoning | adaptive, cannot be turned off, effort medium | off (`--qwen-thinking` turns it on) | effort medium |
| Output limit | 6,000 tokens | 1,500 (8,000 with thinking) | 6,000 |
| Route | Message Batches with prompt caching, or `--mode sync` | 16 parallel calls | 4 parallel calls |

## Deviations from S24

- **Claude has no temperature 0.** Opus 5.5 rejects `temperature`, `top_p` and `top_k`. The two runs on the 40 measure what that costs.
- **Claude refusals are not sent to another model** (no fallback): the labels would come from a different judge. They count as `parse_fail`.
- **At temperature 0, Qwen's second run and its retry are close to a repeat of the first.** Its self-agreement says little.
- **File names** carry the run: `judge_<provider>_<set>_r<run>.jsonl`.

## Commands

```
# Claude. Needs `anthropic` 1.4+ (the tutoreval env has it). The key: ANTHROPIC_API_KEY, else ~/.anthropic_key
PY=/home/hice1/smithani6/scratch/tutoreval/env/bin/python
$PY acl/v2/judges/run_judge.py --provider claude --input acl/v2/labels/shared40/sheet_sahil.csv --set shared40 --run 1 --dry-run
$PY acl/v2/judges/run_judge.py --project 4480
# Qwen
sbatch --export=ALL,INPUT=acl/v2/labels/shared40/sheet_sahil.csv,SET=shared40,RUNS="1 2" acl/v2/judges/run_qwen.sbatch
# Astra: any python3, OpenAI-compatible chat completions. See the docstring of class Astra for endpoints that reject a parameter
export ASTRA_BASE_URL=https://.../v1 ASTRA_MODEL=... ASTRA_API_KEY=...
export ASTRA_PRICE_IN=... ASTRA_PRICE_OUT=...        # USD per million tokens. Required
python acl/v2/judges/run_judge.py --provider astra --input acl/v2/labels/shared40/sheet_araz.csv --set shared40 --run 1
# Labels, agreement, outcomes
python acl/v2/judges/to_csv.py labels acl/v2/judges/judge_claude_shared40_r1.jsonl
python acl/v2/labels/agreement.py judge acl/v2/labels/gold40.csv acl/v2/judges/judge_claude_shared40_r1.csv
python acl/v2/judges/to_csv.py key acl/v2/gen/REPLIES.jsonl KEY.csv
# majority.py's docstring has the rules. IDS.csv: the replies of one comparison (KEY.csv, or rows of it)
python acl/v2/judges/majority.py combine --pass-file PASS.json --ids IDS.csv --out LABELS.csv claude=... astra=... qwen=...
python acl/v2/judges/majority.py score LABELS.csv KEY.csv SCORED.csv
# Other Claude spending under the same $100
python acl/v2/judges/run_judge.py --provider claude --import-spend 3.21 --reason "two-solve check"
```

## Cost cap ($100 per paid judge, all runs together)

One append-only ledger per provider, outside git and shared by every worktree: `~/scratch/Abstention/ledgers/judge_<provider>.jsonl` (`JUDGE_LEDGER_DIR` changes the folder). Araz's ledger is on his machine.

- Every POST, and every batch, is reserved at an upper bound before it is sent and replaced by its real cost after. If ledger plus bound is over the cap, nothing is sent. A cap above 100 needs `--allow-over-100`.
- Claude's bound per attempt: rubric at one token per 2 bytes, item at one token per byte, 1,000 tokens more, all at the cache-write price, and 6,000 output tokens. A batch is bounded as a whole, so a large set is sent in steps with `--limit`.
- **The ledger can over-count, never under-count.** A POST whose fate is unknown (lost connection, HTTP 5xx or 408, unreadable body, killed process, Ctrl-C during the call) stays at its bound. If a process is killed between writing an answer and settling it, that answer is counted at its bound for good. Only 429 and Claude's 529 are known to be free, and only they are repeated automatically.
- A batch id is checked against the run's items before it is saved or read (`--attach-batch`), and a batch is read once. `--attach-batch none` gives a lost batch up but leaves it in the ledger at its bound; attaching the real batch later, even after the run is finished, replaces the bound by its cost.
- One process per run: `STEM.lock` is held while it works.
