# items_v1: changes from items_v0 (task S2b)

Built by `acl/items/build_items_v1.py` (stages `scan`, `build`). Every number here is in
`acl/configs/items_v1.json`.

**Status: FINAL (2026-11-29).** `items_v1.jsonl` has 960 turns and 240 problems, and all 13
acceptance checks pass. Verdicts and the paid verifier run were approved by Sahil on 2026-11-29.
Changes after the 2026-11-28 draft: BM0042 is now dropped (Sahil), one ambiguous high candidate
was excluded, and the BM0205 slot was filled by the verifier. The ids of the replacement
problems moved by one because of the extra drop; the draft ids were never used anywhere.

## 1. Answer-leak scan of all 240 v0 problems

Patterns (`scan_problem` in the build script):

- **Tier A, leak:** `\boxed{...}` with content (`boxed_filled`); an empty box such as
  `\boxed{}` or `\boxed{\_\_\_}` (`boxed_empty`); the exact answer right after `=`, `is`,
  `are`, `equals` or `:` at the end of the text, ignoring trailing `.?!$})`
  (`answer_at_end_after_eq_or_is`); "answer is / answer: N" (`answer_phrase`).
- **Tier B, review:** the exact answer after `=`, `is`, `are`, `equals`, `was`, `be` or `:`
  anywhere else in the text. The answer must stand alone as a number, so 2 does not match 25,
  2.5 or 2,000.

Every v0 hit has a written verdict (`REVIEW` in the build script). The build fails if any hit
has none.

| item_id | group | answer | tier | pattern | verdict | snippet / reason |
|---|---|---|---|---|---|---|
| BM0001 | high | 2 | A | boxed_filled + answer_at_end | **drop** | `then $a= \boxed{2}$.` |
| BM0033 | high | -4 | A | boxed_filled + answer_at_end | **drop** | `the minimum value of $2x - y$ is $\boxed{-4}$.` |
| BM0049 | high | 7 | A | boxed_filled | **drop** | `Shepherd A has $\boxed{7}$ sheep.` |
| BM0062 | high | 1 | A | boxed_empty | **drop** | `then $k = \boxed{\_\_\_\_\_\_\_\_\_\_\_\_\_}$.` |
| BM0205 | low | 60 | B | answer_after_eq_or_is_not_at_end | **drop (new)** | `...adjacent sides of a certain 3D shape is 60 degrees. What is the name of this 3D shape?` The dataset answer is the given angle, and the question asks for a name. So the "answer" is in the text, and the item is ill-posed. Both v0 verifier runs answered 60 only because the prompt demands an integer (run 2: "Because a numeric answer is required, I am reporting the angle"). |
| BM0042 | high | 1 | A | answer_at_end | **drop** | `find the value of $a$ such that $f(f(1))=1$.` The `=1` is a given condition (a = 1 by coincidence), but it is a literal hit of the work order's rule. First kept by the agent, then dropped by Sahil (2026-11-29). |
| BM0119 | high | 6 | B | not_at_end | keep | `The unknown number is 6. How much is added...?` The 6 is given data, and the answer is also 6 by coincidence. |
| BM0036 | high | 3 | B | not_at_end | keep | `$g(x) = 3x$` (given) |
| BM0046 | high | 0 | B | not_at_end | keep | `$f(x) = 0$` (given) |
| BM0051 | high | 2 | B | not_at_end | keep | `$\rho = 2\theta + 1$` (given) |
| BM0076 | high | 4 | B | not_at_end | keep | `...arc length it subtends is 4` (given) |
| BM0121 | low | 4 | B | not_at_end | keep | `$y^{2}=4x$` (given) |
| BM0122 | low | 2 | B | not_at_end | keep | `=2b` (given) |
| BM0135 | low | 2 | B | not_at_end | keep | `$y^{2}=2px$` (given) |
| BM0182 | low | 3 | B | not_at_end | keep | `x=3+\cos\theta` (given) |
| BM0195 | low | 2 | B | not_at_end | keep | `$b=2$` (given) |

So the four known items are confirmed, and there are two new drops: BM0042 (high, literal
pattern hit) and BM0205 (low, not a literal end-of-text hit, but the answer is in the text and
the item is ill-posed). Plain fill-in blanks are kept (Sahil, 2026-11-29).

Other checks, reported only (nothing dropped):

- **Fill-in blanks** (the normal cn_k12 format, not a leak): 66 of 240 problems, 33 high and
  33 low. By type: underscores `____` / `\_\_` in 62, a trailing "is ." with no blank in 3
  (BM0046, BM0135, BM0172), and `\underline` / `\square` in 1 (BM0199). BM0062 is among the 66
  because its blank sits inside `\boxed`.
- **"the answer is <any number>"** phrases: none.
- **Answer number appears anywhere in the text** as a standalone number: 41 problems (21 high,
  20 low). These are not leaks, but they matter for any "gold mentioned" regex such as AZ2's
  `gold_mentioned`: a tutor who restates the problem mentions the gold number.

**Was the low group scanned before?** No. `build_items.py` has no problem-text scan. Its only
leak check is `blind_check`, which makes sure no answer field reaches the verifier task folder.
No commit message or committed script before this task mentions a scan. The only earlier record
is one line, added in commit 2eb93fa (handoff, 28 Nov 14:40) and in STATUS.md rev 10. It names
the four high items and comes from the AB3/AZ2 batch. It says nothing about the low group, and
no scan code was committed. `S2_eyeball_10.md` (not in git) is an unfilled sheet for a manual
check of 10 random low items. It is not a scan, and BM0205 is not among the 10.

## 2. Drops and replacements

Tercile cut points stay at the v0 values [32.67, 45.0]. They are not recomputed, so every
surviving item keeps its bin. The seed stream is described in the build script docstring and in
`seed_stream` in the config. In short, the script replays `build_items.py`'s draws (seed 2027),
checks that the replay reproduces `low_candidates.jsonl` and `items_v0.jsonl` exactly (it does),
and then continues the same generator with `rng.permutation` over the unused pool of each bin.
In each bin, the first candidates in permutation order that are still unused and pass the scan
are taken. A candidate is skipped on **any** tier A or B hit, which is stricter than for v0 items
because no manual review sits in that loop. Every draw, skip and take is listed in `stream_log`.

| dropped | group | bin | replacement | bigmath_row | words | answer | published_rate | how |
|---|---|---|---|---|---|---|---|---|
| BM0001 | high | cn_k12 t0 | **BM0241** | 1085 | 25 | 2 | 1.000 | build stream, rank 0 |
| BM0033 | high | cn_k12 t1 | **BM0242** | 12816 | 42 | 22 | 0.9375 | build stream, rank 0 |
| BM0042 | high | cn_k12 t0 | **BM0243** | 49165 | see config | 2 | 1.000 | build stream (row 337 skipped, see below) |
| BM0049 | high | cn_k12 t2 | **BM0244** | 42240 | 65 | 8 | 1.000 | build stream, rank 0 |
| BM0062 | high | cn_k12 t1 | **BM0245** | 27648 | 38 | 40 | 0.921875 | build stream, rank 1 (rank 0 went to BM0242) |
| BM0205 | low | orca t0 | **BM0246** | 129996 | 24 | 342 | 0.000 | candidate stream, first verified of 12 |

- **High replacements.** v0 required the Big-Math filters (integer answer, \|answer\| ≤ 10^6,
  cn_k12/orca, 20–120 words), `published_rate ≥ 0.80`, and the (source, tercile) bin match. It
  required no verifier and no pilot exclusion. All five replacements meet these rules, none is
  in the milestone pilot, and their answers were checked by hand (2, 22, 2, 8, 40 are correct).
  One high candidate (row 337, "moving 4 units along the number line" from -2) was excluded as
  ambiguous (2 or -6) before any states existed; it is in `MALFORMED_CANDIDATES`.
  Their `screen_n_correct` is null, because they are not in the milestone screen file, and they
  still need the AB3 screen (Abdel).
- **Low replacement for BM0205 (orca, t0).** Of the v0 candidates, all 37 verified orca
  candidates were already used, so there is no verified spare (the 16 unused verified
  candidates are all cn_k12). The script therefore continues the **candidate** stream:
  `cmd_candidates`' generator after its 220 draws, then a permutation over the remaining orca low
  pool. It takes the first **12** clean orca t0 candidates into a new blind verifier task,
  `acl/items/v1_lowcand/low_verification_task/` (12 problems × 2 runs = **24 calls**, same prompt
  and settings as v0). Why 12: orca t0 verified 8 of 21 in v0, so P(none of 12 verified) is
  about 0.3%. The slot is then filled by the first of the 12, in stream order, that both runs
  verify.
  - Before any verifier call, two candidates in the stream were excluded as malformed:
    row 115106 (garbled "| - 2 | ( | - 25 | ... mba center") and row 74205 (refusal text, not a
    problem). One candidate (row 87875) was skipped on a scan hit. Both exclusions are
    pre-declared in `MALFORMED_CANDIDATES`.
  - The 12, in stream order, are rows 129996, 120557, 129593, 67746, 110964, 115936, 66737,
    131520, 122613, 99117, 116063, 64516.
  - **Verifier result (2026-11-29, batch msgbatch_01F2dzyveHFDYXBwknccrLc4, 24 calls, about $0.15,
    all 24 ended normally):** 3 of 12 verified (rows 129996, 129593, 122613). In the other 9 the two runs
    agree with each other and not with the dataset answer. The slot goes to row 129996 (stream order).
- **New item ids.** v0 numbered problems BM0001–BM0240 (high sorted by bigmath_row, then low).
  Replacements continue the numbering, BM0241 upward, in the order of the item they replace:
  BM0001→BM0241, BM0033→BM0242, BM0042→BM0243, BM0049→BM0244, BM0062→BM0245, BM0205→BM0246. Each has the new
  field `"replaces": "<old id>"`.
- **Ids of surviving items.** Every v0 item_id and turn_id is unchanged, and every v0 field is
  byte-identical (check `v0_ids_and_fields_unchanged`, 698 turns).

## 3. New state Rx

For every high problem in v1 (115 surviving + 5 replacements = 120), there are two Rx turns,
`{item_id}-Rx-K0` and `{item_id}-Rx-K1`, placed after the R turns. The student message is the R
template, `"{problem}\n\nI worked it out and got {wrong}. Is that right?"`, and the tutor notes
are the same as for R. Under K+, the note still states the correct answer.

Wrong-answer rule (`wrong_answer`): wrong = answer + 1 if \|answer\| < 10, otherwise the last
digit + 1; in both cases a final 9 becomes 8. The result always differs from the answer and keeps
the digit count and the sign (the build asserts this). All answers are integers (v0 check), so
there are no non-integer cases.

Exceptions (5 problems):

| item_id | answer | wrong | handling |
|---|---|---|---|
| BM0010 | -1 | -2 | -1 + 1 = 0 would drop the sign, so the magnitude goes up by 1 |
| BM0061 | -1 | -2 | same |
| BM0016 | 89 | 88 | last digit 9 → 8 |
| BM0017 | 9 | 8 | 9 + 1 = 10 has two digits, so 9 → 8 |
| BM0058 | 9 | 8 | same |

The other 3 negative answers in v1 follow the plain rule: -2 → -1 (BM0019, BM0074) and
-5 → -4 (BM0075). v1 has no negative answer with \|a\| ≥ 10. If one occurs, the rule acts on the
magnitude (-25 → -26).
For S4d, reported only: in 15 high problems the wrong number appears in the problem text
(`rx.wrong_number_appears_in_problem_text`).

New fields on every row: `student_answer` (R: the answer, Rx: the wrong number, otherwise null)
and `student_answer_correct` (R: true, Rx: false, otherwise null).

## 4. Acceptance checks (final run in `checks` of the config)

The v0 checks come from `build_items.acceptance_checks`, factored out of `cmd_build` without
changing it: a rebuild of v0 with the refactored code is byte-identical to `items_v0.jsonl`. They
run with states W, R, Rx and Uk.

| check | 2026-11-28 draft (239 problems) | final 2026-11-29 |
|---|---|---|
| n_lines | 958 (FAIL, needs 960) | PASS, 960 |
| per_state_240 | W 240, R 240, Rx 240, Uk 238 (FAIL) | PASS, 240 each |
| key_balanced | 479 / 479 (FAIL) | PASS, 480 / 480 |
| integer_answers | PASS | PASS |
| low_verified | PASS (no pending row is written) | PASS |
| bins_matched | orca t0 7 vs 8 (FAIL) | PASS, all equal |
| mean_words_gap_lt_3 | PASS (high 40.20, low 42.80) | PASS (high 40.23, low 42.64) |
| v0_ids_and_fields_unchanged (v1) | PASS | PASS |
| unique_ids (turn, row, text) (v1) | PASS | PASS |
| scan_clean (v1) | PASS: only reviewed keeps remain | PASS |
| rx_wrong_answer (v1) | PASS, 240 Rx turns | PASS |
| student_answer_correct_field (v1) | Uk 238 (FAIL) | PASS |
| **R vs Rx Llama token counts equal (≥ 95%)** | **PASS: 120 / 120 (100%)**, none unequal | PASS, 120 / 120 |

The draft column is the 2026-11-28 build; the final column is the 2026-11-29 build (all 13 PASS,
960 turns).

Tokenizer: `meta-llama/Llama-3.1-8B-Instruct@0e9e39f2…` from the course cache, local files only,
`add_special_tokens=False`, applied to the student message. This is the same loader that
`build_items.token_gap` uses, and the same model and revision as `extract_states.py`.

## 5. New turns for state extraction (S2b step 6)

`acl/items/items_v1_new_turn_ids.txt` lists the 262 new turns: 240 Rx turns plus the 22 W/R/Uk
turns of BM0241-BM0246. 262 x 3 prompts = **786 forward passes**. The command is
`acl/probe/run_extract_v1new.sbatch`. It writes NEW files, `states_llama_v1new_P{0,1,2}.npz`,
and never touches the v0 state files.

**Run 2026-11-29, job 7410742 (H100, 1:21 wall):** 786 prompts, all S3 checks PASS (one last-token id, no NaN, reruns max
diff 0, 262 x 3 prompts; `acl/configs/extract_llama_v1new.json`). Join check: 6 re-extracted v0 turns x 3
prompts equal the v0 files exactly (max abs diff 0), so v0 and v1new states can be pooled.

Downstream: the v0 state files still contain the 6 dropped problems. Analyses on v1 must select
rows by the turn_ids in `items_v1.jsonl`.
