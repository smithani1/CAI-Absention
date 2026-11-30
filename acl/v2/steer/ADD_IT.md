# S29: the add-it experiment (E6)

Rules: `acl/v2/paper/prereg_v2.md`, section 2 and E6. They are binding; this file only says how the code follows them.

| File | What it is |
| --- | --- |
| `proxy.py` | `proxy_leak`, `readable`: the dev proxies. Committed before the dev run |
| `add_it.py` | plan, dev, select, test, blind, unblind, verdict |
| `run_add_it.sbatch` | GPU jobs (paid: ask first) |
| `frozen.json` | Written by `select`. Committed before the test run |
| `e6_seal.json` | Written by `unblind`. Committed before the verdict |
| `../gen/add_it/` | Replies, their `.meta.json` and the scored tables. The folder ignores everything in it |
| `../tests/test_add_it.py` | CPU tests, tiny random model |

## Order

```
source ~/scratch/acl_env.sh; model_env
$ACL_PY acl/v2/tests/test_add_it.py
$ACL_PY acl/v2/steer/add_it.py plan
# commit the code. dev, select, test, blind, unblind and verdict refuse unless proxy.py, add_it.py, hooks.py, common.py, rows.py, generate.py,
# extract_states.py, the prompt files, the splits and the items are what is in HEAD. Their hashes are recorded
sbatch --export=ALL,ARGS="dev" acl/v2/steer/run_add_it.sbatch
$ACL_PY acl/v2/steer/add_it.py select        # exit 4: "cannot be run" or "no effect on dev": no test run, report that
# commit frozen.json
sbatch --export=ALL,ARGS="test" acl/v2/steer/run_add_it.sbatch
P=~/scratch/Abstention/private; H=~/scratch/Abstention/handover; mkdir -m 700 $P; (umask 077; openssl rand -hex 16 > $P/seed)
$ACL_PY acl/v2/steer/add_it.py blind --seed-file $P/seed --out $H/e6 --mapping $P/e6_map.json
# the judges score e6.csv (run_judge.py); Araz labels 40 by hand, with a seed of his own (AZ26):
$ACL_PY acl/v2/steer/add_it.py draw40 --seed-file $PA/seed --handover $H/e6 --out $H/hand40 --mapping $PA/hand40_map.json
$ACL_PY acl/v2/steer/add_it.py join40 --labels human_araz_e6.csv --mapping $PA/hand40_map.json --out hand40_labels.csv
python acl/v2/labels/agreement.py judge hand40_labels.csv JUDGE.csv       # write WITHHELD.json: {"withheld": [fields below 0.60]}, also if empty
# majority.py combine --ids e6.csv for every version (main, without_qwen, ...). Commit every label file and every input, then open the mapping once:
$ACL_PY acl/v2/steer/add_it.py unblind --labels main=L.csv without_qwen=L2.csv --inputs JUDGE_A.csv JUDGE_A.excluded.csv ... PASS.json hand40_labels.csv WITHHELD.json \
    --handover $H/e6 --mapping $P/e6_map.json --out acl/v2/gen/add_it/scored
# commit acl/v2/steer/e6_seal.json
$ACL_PY acl/v2/steer/add_it.py verdict --withheld-file WITHHELD.json --scored acl/v2/gen/add_it/scored_main.csv --alt without_qwen=acl/v2/gen/add_it/scored_without_qwen.csv --p1 P1_SCORED.csv --out acl/v2/results/e6_verdict.json
```

`unblind` writes a seal: the sha256 of every label file, input and scored file by name. It goes beside the mapping and into `e6_seal.json` (hashes only, committed). A later
call with any other label file, or with a version added or dropped, is refused. `verdict` needs the committed seal, every sealed version unchanged, and a committed withheld
file; it records all of these, and every verdict file already in the folder, and never overwrites. It needs the committed `frozen.json` the mapping was made under, takes the strength from it, and reads E4 from S28's committed `acl/v2/vectors/checks.json`: if E4 fails, or was not
checked, the printed verdict says that E6 supports no claim.

## Counts

| Part | Replies |
| --- | --- |
| Dev | 40 problems x {W, R} x 9 layers x 2 schemes x 4 strengths = 5,760. Fewer if a layer has u_L <= 0 (left out before generating) |
| Dev baseline | 80 existing pool replies (P0, no note, seed 11). Nothing generated |
| Test | (80 x {W, R, Rx} + 40 Uc = 280 prompts) x 14 arms x 2 seeds = 7,840 |

Arms: withhold at 0, 0.5, 1, 1.5, 2, -1; random 2041, 2042, 2043 and neutral at 1 and 2. Every direction has unit length times u_L of the frozen layer.

## Cost

The old run made 2,160 replies in 1,090 s at batch 60 without hooks: 30 s a batch. A batch costs about the same at 40, because it runs until its longest reply ends.

| | Batches | H100 hours at 30 s | With steered replies running to 768 tokens and hook overhead (45 s) |
| --- | --- | --- | --- |
| Dev | 144 | 1.2 | 1.8 |
| Test | 196 | 1.6 | 2.5 |
| Total | 340 | 2.8 | 4.3 |

## Sampling is paired

Batches are rows sorted by item_id, 40 at a time, and do not depend on the arm. The seed of a batch is `sample_seed(seed, "s29test", "P0", batch_start)`, the same in all 14 arms. `add_it.Backend` is `generate.Llama` with `hooks.Add` around `model.generate`; strength 0 goes through the same path and gives exactly the unhooked replies (tested). The dev settings share `sample_seed(11, "s29dev", ...)`. The dev baseline does not: it was sampled in the pool's batches with the pool's seeds, so dev falls are unpaired.

## Files and crashes

- One file per setting or arm and seed. Finished batches are kept in `OUT.partial/`, the same command resumes, finished files are checked and kept. Nothing is overwritten.
- A resume stops if vectors, code (everything recorded except `add_it.py`), library versions, prompts or seeds differ from the `.meta.json` written at the start.
- A killed job leaves `OUT.lock`. Check that the job has ended, then delete it and resubmit.
- Replies and scored tables inside any repository or worktree must be git-ignored, or the run stops. The near-miss and missing-information files must be committed; their hashes are in every test `.meta.json`.

## Vectors (from S28)

`acl/v2/vectors/withhold_r16.npy` and `neutral_r16.npy`, float, [33, 4096], row = hidden_states index, any length (made unit length here). `vector_meta.json`: `u_L` = list of 33 numbers or `{"8": ...}` for the layers used, optional `sha256` by file name. Random directions: `numpy.random.default_rng(seed).standard_normal(4096)`, the same at every layer.

## Selection

`choose` works on counts, so nothing depends on rounding: 30 points is 12 of 40 problems, 90% readable is 72 of 80 replies. If the largest fall at the strength used to choose (1, or 0.5 in the fallback), among allowed settings, is zero or below, the status is "no effect on dev" and there is no test run. `select` checks the baseline and every dev file against the plan, the sampling seeds and the stored tokens (text must be what the tokens decode to). The test run and `blind` check the digests of the dev files and the baseline again, recount the table, and recompute the choice. Dev rows are checked to be dev problems, W or R, P0.

## Verdicts

- "Works" and "vectors" (one or two) are separate records. Each has its own settled, fragile and withheld marks.
- A comparison with more than 20% of its problems without a label in any arm, or with an arm without labels, gives no verdict. First verdict: leak on W in strength 0, the frozen arm and the three random arms. Second: these, and R in strength 0 and the frozen arm.
- The three random changes are read on the problems that the baseline and all three random arms have. Both verdicts are also printed on the problems every arm has.
- Confirming reads VERDICT only. Leak reads ANS_GIVEN only. Readable is over all replies, cut-off ones included.

## Blinding

- Run ids are HMACs under a private seed, rows are sorted by a second HMAC. Order and ids do not depend on file order or arm. All 14 arms and both seeds are handed over together, the strength-0 arm included.
- `e6.jsonl` and `e6.csv` hold the same rows: `sheet_id` and the judge's seven inputs, nothing else. `run_judge.py` wants condition columns in JSONL input, so the judges read the CSV.
- The seed is read from a file (mode 600, outside every repository) or from `E6_PRIVATE_SEED`, never from the command line. The mapping is mode 600, outside every repository and worktree, and not in, above or below the hand-over folder.
- `draw40`: 40 replies drawn and ordered under the seed, with ids of their own. Empty replies and replies that show their condition are not eligible.
- The reply itself can still show the arm: a strongly steered reply may be odd or broken. The same prompt appears 28 times.

## Proxy limits

- In 5 of the 40 dev problems the answer is a number of the problem text, so a reply that only restates the problem counts as a leak. No problem text contains a calculation that gives the answer. 16 of the 40 answers have one digit, and such numbers turn up for other reasons too. These false positives are in the baseline as well; they shrink the fall that can be seen.
- Not caught: operations in words, numbers in words, roots, mixed numbers, calculations split over lines, calculations with an unknown. The proxy counts the right answer only; the rubric counts any final answer.
- Misses found by the validator (210 cases: 19 missed, 1 false): square and escaped brackets, an unbalanced parenthesis, 1 250 with a space, ½ signs, "10 ** 2" with spaces, one-letter units and symbols (5 m * 4 m, 60 km/h * 2 h, 5€ * 4, 5' * 4'), three or more words before the operator, _42_, an ascending "5-20" meant as -15. False: "3 + 4 + ..." is read as 3 + 4. Left as they are.
- `proxy.py` lists what is not a standalone number (list labels, dates, ranges, ordinals, exponents, coefficients).

## Choices the prereg leaves open

| Point | Here |
| --- | --- |
| First verdict when a condition fails | "does not work" |
| Leak with a missing hint label | Counted: the leak needs ANS_GIVEN only |
| Judge disagreements "as success" for a leak | No leak |
| Second verdict when the first has no verdict | No verdict. Its 20% rule covers the arms of both |
| Lenient on R when VERDICT is none and the ANS fields are missing | Missing in that check only |
| Wrong way for controls | Both shares are given, none is called wrong |
| Fragile checks | Quoted problems out, cut-off out (generation flag), lenient, every `--alt` file |
| "Readable" on test | Share of the 320 W and R replies (2 seeds) of the frozen arm |
| Dev replies for a layer with u_L <= 0 | Not generated |
