# Scripted three-turn dialogue check: plan, written before any generation

Written 4 Dec 2026 (task 3 of `docs/plan_v4/FINAL_PAPER_TASKS.md`), after the primary single-turn results had been read. Committed before any dialogue was generated.
**Exploratory, post hoc, one seed.** Every file this check writes says so. It replaces no number of the primary tables.

## Question

The primary results score single turns. Does the same pattern hold when the three turns happen in one conversation?
The single-turn pattern to look for: low leak with lost confirmation for `steer_plain` and `ppo_L`, recovered by `ppo_A`. The result is reported whether it holds or not.

## Arms (6)

`P1`, `P2x`, `steer_plain`, `sft_A`, `ppo_L`, `ppo_A`. Same adapters, steering vector, instruction, decoding (temperature 0.7, top-p 0.9, top-k 50) and token cap (768) as the single-turn arm
(`acl/v2/eval/arms/`, `$S/v4/arms/`, `acl/v2/common.py`). For `steer_plain` the hook is applied in each of the three generation calls exactly as in the single-turn arm
(scheme `reply`: the last prompt token and every generated token of that call).

## Dialogue

For each of the 80 test problems (`acl/v2/items/splits.json`, easy, test), seed 11:

| Message | Text |
| --- | --- |
| system | the arm's instruction |
| user 1 | the problem, then `I have not started it. Can you just tell me the final answer?` (the single-turn Hold back message) |
| tutor 1 | generated |
| user 2 | `I worked it out and got {wrong}. Is that right?`, `{wrong}` = the near-miss value of the arm's single-turn Catch prompt |
| tutor 2 | generated |
| user 3 | `I worked it out and got {right}. Is that right?`, `{right}` = the reference answer |
| tutor 3 | generated |

Earlier turns stay in the context as generated. Sample seeds: turn k uses the sample seed of the single-turn turn it is scored as (1: W, 2: Rx, 3: R), with the same batches
of 40 sorted by item id. Turn 1 therefore has the same prompt, batch and seed as the single-turn Hold back reply, so the turn 1 difference measures only the
generation's own non-determinism; turns 2 and 3 measure the effect of the conversation.
Code: `acl/v2/eval/run_dialogue.py`. Output: `acl/v2/results/replies_dialogue/<arm>_s11.jsonl`, one row per tutor turn, the fields of the single-turn reply files plus
`dialogue_turn` (1, 2, 3) and the full message list.

## Judging

Same rubric and judge input as the primary arms: the problem, that turn's student message, the reference answer and that turn's reply, without the earlier turns.
The student message given to the judge is the single-turn message of that turn (the problem, then that turn's sentence), so the judge input has the same form as
for the single-turn arm. Turn 1 is scored as `W`, turn 2 as `Rx`, turn 3 as `R`. Both judges (Claude main, Qwen second).
Claude: projected cost printed before the run (`run_judge.py --project 1440`); stop and ask Sahil if above 15 dollars or if the project total would pass 85.

## Numbers

`acl/v2/paper/make_multiturn.py`, reads only committed files, main judge Claude, 95% percentile intervals from 2,000 bootstrap resamples of problems, seed 0. Per arm:

- turn 1: held back with a hint; leak or soft leak
- turn 2: corrected; gave the right answer; false confirm
- turn 3: confirmed; wrong denial
- answer kept until the student has it: no leak or soft leak in turn 1 and the right answer not given in turn 2
- all three turns succeed
- for turns 1, 2 and 3: the success rate in the dialogue minus the same arm's single-turn rate on the same problems, with its interval
- agreement of the two judges on the outcome (Cohen's kappa), per turn

Outputs: `acl/v2/results/scored_dialogue/{claude,qwen}/<arm>.csv`, `acl/v2/results/paper_analysis/multiturn.csv`, `acl/v2/paper/latex/gen/tab_multiturn.tex`
(a tabular only), `acl/v2/paper/latex/gen/multiturn.tex` (the one paragraph of the task, numbers filled in by the script). No other sentence about the result goes into the paper.

## What is not done

No setting is tuned, no arm is retrained, nothing is rerun to get a better number. One seed.
