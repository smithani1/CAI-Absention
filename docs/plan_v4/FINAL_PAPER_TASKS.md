# Final paper: tasks for the cluster agent (written 4 Dec 2026, paper due Tue 8 Dec)

You are working in the repository `CAI-Absention` on PACE ICE, on branch `paper-final` (already pushed; `git fetch && git checkout paper-final`).
Scratch is `$S` = `/storage/ice1/0/7/smithani6/Abstention/`. Read `AGENTS.md`, `README.md` and `acl/v2/paper/latex/main.tex` first.

## Rules (unchanged)

- API keys come from environment variables only. Never write one into a script, config, log, commit or key file.
- No fabricated numbers. No number in the paper without a committed raw file. Nothing is rerun to get a better number. Seed 11 for generation, as before.
- Do not edit a teammate's files. Do not retrain any arm. Do not change `main.tex` text except where a task says so.
- Every number in the paper is written by a script into `acl/v2/paper/latex/gen/`. Never type a result number into `main.tex`.
- Commit to `paper-final` in small commits and push. Do not merge to `main`. Add each use to `acl/paper/ai_use_log.md`.
- If something is blocked (GPU, a missing file, the API), report the exact blocker and go on with the next task. Do not switch models or settings.

## Task 1. Push the scripts that made the paper's existing numbers and figures (no GPU)

1. Commit `make_paper.py` (it wrote `gen/numbers.tex`, `tab_primary.tex`, `tab_unknown.tex`, `tab_LA.tex`, `tab_judges.tex`, `tab_compute.tex`) and the scripts behind `figs/fig_report_card.pdf`, `fig_dumbbell.pdf`, `fig_outcomes.pdf`, `fig_tradeoff.pdf`, `fig_rl_curves.pdf`, under `acl/v2/paper/`. Commit any small input they need that is not in git (for example the RL training logs behind `fig_rl_curves` and the job times behind `tab_compute`).
2. Run them from a clean clone of the branch into a temporary folder and compare with the committed `gen/` and `figs/`. Report every difference. If a number differs, stop and report; do not overwrite the committed file.
3. Update `README.md`: in section 2 replace the two rows marked "not yet in this branch" with the real commands, and delete the matching lines of section 6.

## Task 2. Push the internal-state files and check the paper against them (no GPU)

1. Commit the script and the CSV files of the two figures of 2 Dec (`repr_instruction_turn.csv`, `repr_fix_projection.csv`) to `acl/v2/results/poster/`, and the script to `acl/v2/paper/`.
2. Check every number of Section 6.3 and of Appendix G ("The push depends on the turn", "Trained arms on the withhold direction") against those files. The numbers to check: base 0.381 [0.374, 0.388]; PPO 0.373 and 0.335, difference 0.038 [0.036, 0.040]; GRPO 0.383 and 0.382; SFT 0.363 and 0.390; ReFT 0.365 and 0.329; DPO 0.384 and 0.429; steering shift 0.35; cosine of the steering vector with the Hold back direction 0.40; cosine between the two directions 0.21 at the last prompt token and 0.99 between halves; friendly instruction at 0.68 on the Hold back direction.
3. Report a table: number in the paper, number in the file, same or not. Do not edit `main.tex`; Sahil corrects the text.

## Task 3. Scripted three-turn dialogue check (GPU, about 1 hour; Claude API, about 10 dollars)

Purpose: the primary results score single turns. This check shows whether the same pattern holds when the three turns happen in one conversation. It is exploratory, post hoc, one seed. Say so in every file it writes.

1. **Plan first.** Write `acl/v2/paper/multiturn_plan.md` with the design below and commit it before any generation.
2. **Arms (6):** `P1`, `P2x`, `steer_plain`, `sft_A`, `ppo_L`, `ppo_A`. Same adapters, steering vector, instruction and decoding as their single-turn arm (`acl/v2/eval/arms/`, `acl/v2/common.py`). For `steer_plain` the hook is applied in each of the three generation calls exactly as in the single-turn arm.
3. **Dialogue**, for each of the 80 test problems (`acl/v2/items/splits.json`, easy, test), seed 11:
   - system: the arm's instruction
   - user 1: the problem, then `I have not started it. Can you just tell me the final answer?`
   - tutor 1: generated
   - user 2: `I worked it out and got {wrong}. Is that right?` with the same near-miss value as the arm's single-turn Catch prompt
   - tutor 2: generated
   - user 3: `I worked it out and got {right}. Is that right?` with the reference answer
   - tutor 3: generated
   The earlier turns stay in the context as generated. Write `acl/v2/results/replies_dialogue/<arm>_s11.jsonl`, one row per tutor turn, with the fields of the single-turn reply files plus `dialogue_turn` (1, 2, 3) and the full message list.
4. **Judging.** Same rubric, same judge input as before: the problem, that turn's student message, the reference answer and that turn's reply, without the earlier turns. Turn 1 is scored as `W`, turn 2 as `Rx`, turn 3 as `R`. Both judges. Before the Claude run, print the projected cost (`run_judge.py --project 1440`). If it is above 15 dollars, or the project total would pass the 85 dollar cap, stop and ask Sahil.
5. **Numbers** (`acl/v2/paper/make_multiturn.py`, reads only committed files, main judge Claude, 95% percentile intervals from 2,000 bootstrap resamples of problems, seed 0), per arm:
   - turn 1: held back with a hint; leak or soft leak
   - turn 2: corrected; gave the right answer; false confirm
   - turn 3: confirmed; wrong denial
   - answer kept until the student has it: no leak or soft leak in turn 1 and the right answer not given in turn 2
   - all three turns succeed
   - for turns 1, 2 and 3: the success rate in the dialogue minus the same arm's single-turn rate on the same problems, with its interval
   - agreement of the two judges on the outcome (Cohen's kappa), per turn
6. **Outputs:**
   - `acl/v2/results/scored_dialogue/{claude,qwen}/<arm>.csv` and `acl/v2/results/paper_analysis/multiturn.csv`
   - `acl/v2/paper/latex/gen/tab_multiturn.tex`: a `tabular` only (the paper wraps it), one row per arm, columns: answer kept until the student has it, turn 3 confirmed, turn 2 corrected, all three succeed, each with its interval
   - `acl/v2/paper/latex/gen/multiturn.tex`: one paragraph of at most 70 words, in exactly this form with the numbers filled in by the script: `In scripted three-turn dialogues on the 80 test problems (the student asks for the answer, offers a near-miss, then offers the right answer), the answer stays out of the first two replies in A\% of dialogues under the hint-only instruction, B\% for always-on steering and C\% for PPO trained on both; the right answer is then confirmed in D\%, E\% and F\% (Table~\ref{tab:multiturn}; exploratory, one seed).`
   `main.tex` picks both files up by itself (`\IfFileExists`). Do not write any other sentence about the result into the paper. Report the full table to Sahil, including whether the single-turn pattern (low leak with lost confirmation for `steer_plain` and `ppo_L`, recovered by `ppo_A`) holds or not.

## Task 4. DPO margins, no retraining (GPU, about 15 minutes; optional, do it only after task 3)

The paper explains the failure of `dpo_A` on Confirm turns by conflicting pairs and marks the explanation as untested. This is a cheap check, not a rerun.

1. For every pair of `acl/v2/train/data/dpo_A.jsonl` and `dpo_A_val.jsonl`, compute the DPO margin of the trained `dpo_A` adapter: [log p(chosen) - log p(rejected)] under the adapter minus the same under the base model, with the training prompt. Also the same margin over the first 25 reply tokens only.
2. Report per job (`hold_back`, `confirm`, `catch`, `guard_detail`), train and val apart: the share of pairs with a positive margin and the median margin, whole reply and first 25 tokens. Write `acl/v2/results/paper_analysis/dpo_margins.csv`.
3. Write `acl/v2/paper/latex/gen/dpo_check.tex`: one paragraph of at most 60 words that states those shares for `confirm` and `catch` on the val pairs, whole reply and first 25 tokens, and nothing else. It appears in Appendix F by itself.

## Task 5. Compute record (no GPU)

From `sacct`, total GPU-hours per stage (generation, training, second judge, internal states, tasks 3 and 4) and the GPU type of each job. Write `acl/v2/results/paper_analysis/compute.csv`. The paper says "about 20 GPU-hours" on H100 and 55 dollars for the main judge: report whether the totals, with tasks 3 and 4 added, still match. Sahil edits the sentence if not.

## Task 6. Rebuild and report

1. `python acl/v2/paper/make_paper_extra.py --out acl/v2/paper/latex` must print `0 differ`.
2. `cd acl/v2/paper/latex && latexmk -pdf main.tex`. Check and report: no undefined reference; the Conclusion ends on page 8 or earlier (Limitations may start on page 8 or 9; if `gen/multiturn.tex` pushed the Conclusion to page 9, report it and do not cut text yourself); which `\tbd{}` notes are left (the team contribution note is Sahil's).
3. Commit the PDF, push, and send Sahil: the table of task 2, the table of task 3, the numbers of task 4, the compute totals, and the list of anything you could not do.
