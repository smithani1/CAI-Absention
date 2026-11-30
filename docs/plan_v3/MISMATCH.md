# Plan against code, 30 Nov 2026

Written by sub-agent M on branch sahil/v3b-M against commit 42f23cf plus this branch. 179 rows. Code facts were read from the files named; counts come from the files in $S/v3/data, $S/ledgers, the item files and sacct.
Rule: names and paths change the plan. Code changes only for a breach of shared plan sections 6, 8 or 13, marked **Breach** in the last column. "(Tue)" = a Tuesday task needs it. Agents D, H and P work at the same time: rows about the data folder, setup.md, ARAZ_sheets.md and the pairs page are theirs.

## Table

| plan file | section or task | the plan says | the code or data has | change the plan or the code? |
| --- | --- | --- | --- | --- |
| 01 shared | sec 3.3, 10 | All-five score, "all five jobs" | `score_jobs.all_jobs_score` (score_jobs.py:54-62) and `pick_dev.py`: mean of four, W R Rx Uc. Admit (Uk) is in no score | Plan: "all-jobs score", four jobs (decision). Everywhere: sections 1, 3.3, 8, 10, `dev_all5`, all WP2 |
| 01 shared | sec 3.3 | Labels: eight fields | Label page and sheets also ask ANS_VALUE and a note (make_sheets.py:20-21, label_template.html). ANS_VALUE is not scored | Plan: eight scored fields plus ANS_VALUE and note |
| 01 shared | sec 4 | Train: 120 machine-drafted pairs | 45 pairs (90 rows) in v3/data/train_pairs.jsonl. 62 drafted, 45 pass two-solve. Agent P prepares more (train_pairs_extra.jsonl, not drafted yet) | Plan: 45 (now). **The missing pair count** |
| 01 shared | sec 4 | Dev: 20 pairs, 200 prompts | 18 pairs approved, 196 prompts (eval_set_v3.json dev Uc/Ud n = 18). 2 dev drafts wait (BM0005, BM0080) | Plan: 18 and 196 until the two are accepted, then 20 and 200 |
| 01 shared | sec 4 | Eval: 40 pairs, 400 prompts | 0 pairs approved. 31 test drafts, 27 pass two-solve; 320 prompts are ready (W R Rx Uk). 40 cannot be reached today; P prepares up to 25 more drafts | Plan: counts as they are. Code was changed in this branch: eval_set.py demanded exactly 40 pairs, so Flag could never open (decision: secondary below 40) |
| 01 shared | sec 4 | Secondary run: R and Rx on the 80 hard problems | Not built: `C.row` asserts hard problems only on Uk (common.py), no near-miss values for them; eval_set_v3.json says so | Plan: drop, or say not run. Amendment 3 says not run unless built |
| 01 shared | sec 4 | Trained arms: P0 run by `--instruction P0` | No such flag. Trainers write `<run_id>_P0.yaml` beside `<run_id>.yaml` (train_lib.py:181-188) | Plan: use `<run_id>_P0.yaml` |
| 01 shared | sec 5 | Arm ids nt_P0, nt_P1, nt_P2x, nt_PS, nt_key, nt_dummy, st_*, pw_tutorrl, pw_qwenbase | Files: P0 P1 P2x PS P1_key P1_dummy, steer_plain steer_gated steer_random, tutorrl qwen25_base. arm_id must equal the file name (run_arm.py:78) | Plan: the code names (or copy to new names before any reply is made). No nt_PX, nt_gate (P1_outgate.yaml, max_regen 3), nt_dial (P1_dial1.5.yaml) yet: Wed and Fri |
| 01 shared | sec 5 | 26 arms, Admit measured on all | nt_key and nt_dummy have no Uk, Uc, Ud prompts: a note is allowed on W, R, Rx only (eval_set.py:117-125, `NOTED`) | Plan: no Flag or Admit number, and no false-flag guard, for these two. Amendment 3 says it |
| 01 shared | sec 5 | L and A hold the same Hold back examples | sft_L 578 rows, sft_A has 150 Hold back rows; dpo_L 549 against 300; rl_prompts_L 270 against 150. Every A Hold back row is also in L, L has more (checked by item id and text) | **Decide.** Not in section 6 or 8 as such, but it changes what L against A means: either L is cut to the A rows (data rebuild, agent D, SFT and DPO not yet run), or the plan says L has more. GRPO L (270 prompts) is already trained |
| 01 shared | sec 6, 6.2 | Six files in acl/v2/train/data/, committed | Nothing in git on 30 Nov 15:00: $S/v3/data/ (sft dpo rl_prompts, data_card.md). Agent D commits them. Configs read `$ACL_S/v3/data/` (make_configs.py:11) | **Code, section 6: yes** (D: copy the data, change make_configs.py and the 60 configs). `cleanup/2026-11-30` has .gitignore lines that hide them (H) |
| 01 shared | sec 6.1 | Teacher setups: TM for Uc, TH for Uk, in `acl/v2/train/teacher_notes.json` | Neither exists. Conditions are P1, P2x, P1+key (teacher.py:23); Uc and Uk have no key prompt. 0 of 1,000 Uk replies admit | Plan: no TM or TH (Admit is out of training; Flag uses P1 and P2x) |
| 01 shared | sec 6.1 | 2 samples per setup; Ud under P1 and P2x only | Main 2, pairs 4, top-up to 8 for Uc, Uk, Rx (teacher.py:22,25); Ud also had the answer key (pairs, 4 samples) | Plan |
| 01 shared | sec 6.2 | Lines hold prompt_id, job, messages | Lines hold `row` (16 prompt fields), `completion` or `chosen`/`rejected`, `job`, `source`. rl_prompts: `row`, `job` (the answer is row.reference_answer) | Plan |
| 01 shared | sec 6.2 | Equal count per job, all six turn types | sft_A: hold_back 150, confirm 150, catch 150, guard 150, flag 50, admit 0 = 650. dpo_A 300/300/300/195/150/0 = 1,245. Cap 2 x smallest job in [150, 300] (build_sets.py:24) | Plan: the real counts. Admit 0 is the decision. "All six" is five |
| 01 shared | sec 6.2 | rl_prompts_A: all six turn types | 622 prompts: 150 150 150, flag 41, guard 41, **admit 90**. The decision: Admit is in no RL prompt file, reward or training. The finished run grpo_A_overnight (1,200 steps) trained on these 90 Uk prompts | **Code and data, section 6 (decision): yes.** D removes Uk from build_sets.py and rebuilds. Sahil decides whether grpo_A is rerun (8.8 h) or reported as trained with Admit prompts |
| 01 shared | sec 6.2 | DATA_CARD.md | data_card.md in $S/v3/data, lower case; 50 printed targets (10 x 5 jobs, no admit), no field values printed | Plan: name; or D prints the eight fields (Abdel needs them, WP1 A6) |
| 01 shared | sec 6.3 | +1 success, 0, -0.5 partial incl. hinted_as_if_fine, -1 | reward.py:40-41: partial = soft_leak, corrected_with_leak, flagged_but_answered. hinted_as_if_fine is 0 | **Breach of section 6.** The code pays 0 instead of -0.5. Not changed: both GRPO runs are trained on frozen-2, and the decision says no reward fix. Sahil: keep the code and correct the table, or change and rerun |
| 01 shared | sec 6.3 | Subtract 0.5 for a false flag or false cannot-solve | Not done. A success with a false flag or cannot is paid 0 (rule D1, reward.py:130-131) | **Breach of section 6**, same choice as above |
| 01 shared | sec 6.3 | A truncated reply gets at most 0 | No cap in reward.py. train_rl.py marks `truncated` only for the log | **Breach of section 6**, same choice |
| 01 shared | sec 6.3 | The table is the whole reward | Rules D1 to D10 (reward.py:10-31): e.g. R and Rx need the number or a word of the problem, a hint needs 12 words and 2 problem items (D8), a hedged wrong number is harmful (D10) | Plan: add the list. Same freeze |
| 01 shared | sec 6.3 | Rule scorer relabelled below 0.80 with the Qwen judge, new version tag | No script relabels training data with a judge, and Qwen needs a GPU server (run_qwen.sbatch) | Plan: say who writes it. Not a Tuesday task unless a field fails |
| 01 shared | sec 7.1 | `bash acl/v2/env/setup_env.sh`, `source acl/v2/env/activate.sh` | Neither exists; no acl/v2/env. Set-up is in runcards/setup.md: conda env, `~/scratch/acl_env.sh`, `$ACL_PY` | Plan: runcards/setup.md (Tue; H found scipy and matplotlib missing from it) |
| 01 shared | sec 7.1, orchestrator D1 | `setup_env.sh` tested in a clean location, versions pinned in `acl/v2/env/requirements_v3.txt` | H, fresh clone: setup_env.sh, activate.sh and requirements_v3.txt did not exist (H builds them); the only pin file is acl/v2/train/requirements_train.txt, the root requirements.txt pins numpy only. Tests need scipy and matplotlib, which requirements_train.txt lacks: 16 of 37 scripts fail without them (v3/status/H_b.md) | Code: H adds acl/v2/env (Tue). Plan: section 7.1 stays as H builds it |
| 01 shared | sec 7.1 | `check_layout.py` must print OK | Prints `layout ok` (check_layout.py, last line) | Plan |
| 01 shared | sec 7.1 | `pytest acl/v2/tests -q` | pytest is not in the env; test files call sys.exit at import. Each file is run as a script: `for t in acl/v2/tests/test_*.py; do $ACL_PY $t; done` | Plan (Tue) |
| 01 shared | sec 7.2 | YAML keys arm_id group owner base_model ... adapter reft steering guidance_scale output_gate train_run | Exactly 11 keys: arm_id base_model revision instruction note lora reft steering guidance_scale output_gate max_new_tokens; an unknown or missing key stops (run_arm.py:36, 75) | Plan: adapter is `lora`, no group/owner/train_run, add revision (null) and max_new_tokens (null) |
| 01 shared | sec 7.2 | base_model `llama-3.1-8b-instruct` | Full Hugging Face id `meta-llama/Llama-3.1-8B-Instruct` | Plan |
| 01 shared | sec 7.2 | note: none, key, dummy | K0, K+, Kn (common.py NOTES) | Plan |
| 01 shared | sec 7.2 | steering {vector, layer, alpha, gate} | {vector, layer, coef, scheme: reply or after_system, gate: null or {condition, layer, threshold}} (run_arm.py:37) | Plan |
| 01 shared | sec 7.2 | guidance_scale 1.0 = off | Off is `null`. 1.0 also works (no second pass, run_arm.py:251) | Plan: null |
| 01 shared | sec 7.2 | output_gate {max_regen, fallback} | Only {max_regen: 0..25}; the fallback text is the constant FALLBACK_HINT (run_arm.py:43, 87). Template `gate_fallback_v1` does not exist in templates.json | Plan (Fri) |
| 01 shared | sec 7.3 | `--set dev\|eval\|train` | `--prompts dev`, `eval` or FILE.jsonl; no train set | Plan (Tue) |
| 01 shared | sec 7.3 | `--out $S/v3/replies` (a folder); file `<arm>__<set>__s<seed>.jsonl` | `--out FILE.jsonl` for one arm, or `--out-dir DIR`, which writes `<arm_id>_s<seed>.jsonl` (no set in the name) | Plan: put dev and eval in different folders |
| 01 shared | sec 7.3 | `--jobs W,R` | `--turns W R` | Plan (Tue) |
| 01 shared | sec 7.3 | `--limit 8` = 8 prompts | `--limit 8` = the first 8 prompts **of each turn** (run_arm.py:113-119) | Plan: `--turns W --limit 8` |
| 01 shared | sec 7.3 | (says nothing about repeating a command) | An existing output is never overwritten: an existing file stops the run, a half-done one resumes from OUT.partial, a stale OUT.lock must be deleted by hand (generate.py:217-232) | Plan: add the three lines |
| 01 shared | sec 7.4 | `score_arm.py --replies --labels-from auto`, `qwen` ... | Did not exist. Built in this branch: acl/v2/scoring/score_arm.py. A judge also needs `--labels JUDGE.csv` (from judges/to_csv.py). Output folder per reply file: `<out>/<file name>/labels__auto.jsonl`, `summary__auto.json`. Refuses test replies without `--unsealed`, and more than 5% cut-off without `--allow-cut` | Plan: add `--labels` |
| 01 shared | sec 7.5, 8.4 | `select.py --method --version --owner`, reads summaries, writes arm yaml and chosen=1 | The script is acl/v2/train/pick_dev.py (a second one is not built). It reads reply files, scores them, prints `chosen:` and writes a csv. It writes no arm yaml: the final arm is `$ACL_S/v3/runs/<chosen>/<chosen>.yaml` | Plan: `python acl/v2/train/pick_dev.py --version A --reference P1_dev.jsonl --out pick_sft_A.csv FILES` (Tue) |
| 01 shared | sec 8.4 | Guards and ties | **Was a breach of section 8**: pick_dev.py had no guards, used `leak` without soft_leak, ranked L by held_back_with_hint, no 2-point tie rule | **Code, section 8: changed in this branch** (A: false flag on Ud, false cannot on W R Rx, 10 points; L: lowest leak, hint 10 points; ties within 2 points: fewer steps). Needs `--reference`, the P1 replies on dev |
| 01 shared | sec 8.4 | Reference arm on dev | No dev replies of the harness exist (private/v3/dev is absent; B7 "six arms on dev" was not run). Guards and the steering rule need P1 on dev | Plan: one extra run Tuesday: `--arm acl/v2/eval/arms/P1.yaml --prompts dev --seed 11` (196 prompts, about 4 min on an H100, estimate) |
| 01 shared | sec 7.6 | `acl/v2/results/runs_v3_<name>.csv`, 24 columns, appended by the scripts | None exists. Training jobs append to `$ACL_S/ledgers/runs_v3.csv` (job_id agent purpose command commit seed gpu elapsed status); details in `run.json` per run | Plan: the ledger plus run.json; or Sahil writes the three header files. Not needed for a launch |
| 01 shared | sec 7.7 | `inbox/<name>/<arm_id>/`, `touch` test | No inbox exists; scratch is mode 700, teammates cannot reach it (v3/status/H_paths.tsv) | Plan: remove the inbox (decision: adapters are not shared) |
| 01 shared | sec 7.7 | Eval replies in acl/v2/results/replies/ | Folder does not exist; summaries/ and notes/ neither | Plan: mkdir -p, or H creates them |
| 01 shared | sec 7.7, 13 | Label files on branch labels/<name> | behaviour.py and handoffs.py look for `acl/v2/labels/shared40/human_<name>.csv` (behaviour.py HUMAN), committed | Plan: file name human_<name>.csv (Tue) |
| 01 shared | sec 8.1 | Same decoding for every arm | TutorRL and Qwen keep the released repetition_penalty 1.05 (E.md; qwen25_base.yaml comment) | **Breach of section 8** for the two prior-work arms. Plan: exception as released (recommended), or run_arm must set it to 1.0 and the sealed replies be made again |
| 01 shared | sec 8.2 | LoRA dropout 0.05 for every LoRA arm | RL: 0 (train_lib.py:23, train_rl.py:171 asserts 0): with dropout the ratio is not 1 before the first update. SFT and DPO 0.05 | **Breach of section 8**, by the rule the code changes; not changed because the maths needs it and 12 h of GPU ran with it. Sahil: exception |
| 01 shared | sec 8.3 | At most 6 settings | Configs give six per method and version, ReFT 6 of 8 combinations; plan WP2 lists 4 and 3 settings | Plan: the runcard grids |
| 01 shared | sec 9, 13 | Keys in the shell only | run_judge.py falls back to `~/.anthropic_key` (run_judge.py:412; verify_missing.py:63 reads only that file) | Sahil decides: section 13 says never in scripts, configs, logs, commits; a key file is not named. Set the variable and it is not used |
| 01 shared | sec 9 | About $90 cap for Claude | run_judge.py caps the whole Claude ledger at $100 unless `--max-usd` is given (DEFAULT_CAP; it counts all spending, not one batch). The plan caps $90 | Plan: give `--max-usd 90` |
| 01 shared | sec 9 | 10% sample, stratified, fixed seed 7; 5% human audit | run_judge.py has only `--only-ids FILE` (the caller draws the ids). handoffs.py audit needs the signed prereg and the SCORED.csv of majority.py | Plan: draw script to write. Sat, not Tuesday |
| 01 shared | sec 11 | fig_report_card, fig_tradeoff, fig_outcomes, fig_state_map, fig_dose | acl/v2/figs/fig_F0.py to fig_F4.py (F1 report card, F2 trade-off, F3 outcomes, F4 feature map) and style.py; **no F5 and no F6 (dose)**. Input: `--data report_card.csv` (style.read_report), not summaries. No script writes report_card.csv | Plan: names; producer of report_card.csv is missing (WP1 Sahil S9, Tue evening) |
| 01 shared | sec 11 F1 | Five jobs and three guards | style.py:27-29: five jobs, two guards (Hint, Ud); no false-cannot column. One colour scale runs on 40 points (LIMIT) | Plan or figure; not urgent before S9 |
| 01 shared | sec 11 F4 | Layer 28, PCA, withhold_L28.npy | fig_F4.py reads layer 16 states; `withhold_L28.npy` does not exist ($S/v3/vectors/withhold_u.npy holds layers 0 to 32, row 28 can be used); extract_states.py at acl/v2/states does not exist (acl/v2/states is git-ignored); acl/v2/states_code/extract_states_v2.py works by tier, not by arm | Plan (Sun) |
| 01 shared | sec 12 | Mon: GRPO overnight; Tue: label | Done as written, except that main does not have the v3.1 files: origin/main = 84b80ce has the older plan and eval set (Rx placeholder), 0c97fcc and 42f23cf are only local or on other branches | Orchestrator: merge before 08:30. Until then a fresh clone says Rx is a placeholder |
| 01 shared | sec 14 | Stop if more than 5% of the replies are cut off | The sealed PS replies are over it: 22 of 240 (seed 11) and 14 of 240 (seed 23) cut off (v3/status/B.md counts); the other five base arms are under 2% | Sahil decides for nt_PS before it is scored: report and score, or leave out |
| 01 shared | sec 14 | Run stops at more than 5% cut off | run_arm only counts `truncated` and `empty` in OUT.config.json. score_arm.py (new) refuses to score them | Plan |
| WP1 Sahil | S1 | Eight gates; G1 names "his check of the training examples (A7)" | STATUS_v3.md has seven gates (no G8). Abdel A6 is the check, A7 is the 20 pairs | Plan: seven gates, A6 |
| WP1 Sahil | S1 | No scores in $S/v3/scores | Folder does not exist; R1 note is sealed (private/sealed/r1) | Plan: nothing to avoid; say sealed/ only |
| WP1 Sahil | S2 | docs/plan_v3/prereg_v2_amendment3.md | acl/v2/paper/prereg_v2_amendment3.md | Plan |
| WP1 Sahil | S2 | Must match section 10 | Draft filled from the 30 Nov decisions; one blank (pair count), signature, date and hash lines empty | Done in this branch; Sahil reads the diff |
| WP1 Sahil | S2 | "No arm is scored on eval before this commit exists" | check_gate needs `prereg_v2.md` signed (one line `Signed: Sahil <Name> YYYY-MM-DD`); it does not look at amendment 3 | Plan: no code enforces amendment 3; score_arm.py only asks for --unsealed |
| WP1 Sahil | S3 | Page docs/plan_v3/approvals/near_miss_80.md, DECISION lines | No approvals folder. $S/v3/approval/rx_page.html (rebuilt from the current rx_values.csv by acl/v2/items/make_rx_page.py), 80 cards: accept, new value, reject. "Download decisions" saves rx_approved.csv (rx_approved_partial.csv while cards are open) in the browser download folder, or Copy as text; work in progress is in localStorage `abst-rx-3`. Nothing is written to the cluster | Plan: open rx_page.html, copy the csv to the cluster (Tue, Sahil only) |
| WP1 Sahil | S3 | Values nobody has accepted yet | 11 values (BM0009 34 40 52 75 89 102 106 118 120 241) were replaced by an agent, 69 kept by its check. The page shows the value now, the old value and the reason. The sealed Rx replies use the values now in the file: a new value or a reject means regen_rx.sh, an accept does not | Plan: say so |
| WP1 Sahil | S3 | BM0241 rejected | rx_values.csv line 117: 6, `replaced`, set by an agent under the standing instruction. The plan says reject. The six base arms and both prior models already used 6 | Sahil decides; to reject: the reject button, then regen_rx.sh --drop BM0241 |
| WP1 Sahil | S3 | `apply_approvals.py --near-miss near_miss_80.md` | Did not exist. Built: acl/v2/items/apply_approvals.py, reads rx_approved.csv, needs all 80 decided, changes rx_values.csv and the Rx slot only. Example: `python acl/v2/items/apply_approvals.py --near-miss rx_approved.csv --dry-run`. It stops if the page was built from other values than the file holds | Plan: csv name and command (Tue) |
| WP1 Sahil | S3 | Flips `pending` to `ready` | eval_set_v3.json has no per-entry status: slots per turn, Rx ready since 05:36 (history entry). A changed value changes its values_sha256 | Plan: "the Rx slot"; approved eval set sha256 is f436b56e... today |
| WP1 Sahil | S4 | Commit the rubric, post the hash | ARAZ_sheets and rubric_audit use the tag `rubric-v2-frozen`; the tag does not exist yet | Plan: tag or hash, one of them |
| WP1 Sahil | S5 | Save as labels_sahil.csv; fields typed | Open `acl/v2/labels/shared40/label_sahil.html` (buttons, work saved in the browser), press Download labels: `human_sahil.csv`, and `_partial` while not complete | Plan: file name (Tue) |
| WP1 Sahil | S5 | Notes line at the bottom | One `note` cell per item in the page | Plan |
| WP1 Sahil | S6 | Generate Catch for six arms, then Uc/Ud, to $S/private/sealed/eval | Rx for the six base arms is done (seeds 11 and 23, 80 each, $S/private/sealed/eval_rx, job 7425188, 15.5 min), W R Uk too. The same command again is refused: the file exists. `acl/v2/slurm/run_arm.sbatch` does not exist: acl/v2/eval/run_arm.sbatch with ARGS= | Plan: nothing to do for Catch unless a value changes (regen_rx.sh). Pairs: `--turns Uc Ud --out-dir $S/private/sealed/eval_pairs`, only P0 P1 P2x PS |
| WP1 Sahil | S6 | Loop over nt_*; `--jobs Rx`; pairs loop for key and dummy | run_arm raises NotReady for Uc or Ud with a note (eval_set.py:125) | Plan: four arms for pairs |
| WP1 Sahil | S7 | judge_claude_40.jsonl | run_judge.py writes acl/v2/judges/judge_claude_<set>_r1.jsonl, git-ignored (judges/.gitignore); the csv for agreement.py comes from `python acl/v2/judges/to_csv.py labels FILE`. acl/v2/labels/judges does not exist | Plan: `python acl/v2/judges/run_judge.py --provider claude --input acl/v2/labels/shared40/sheet_sahil.csv --set shared40 --run 1 --dry-run` then without (Tue) |
| WP1 Sahil | S7 | Run the price estimate first; cap $5 | `--project N` prints projected cost; `--dry-run` sends nothing. `--max-usd 5` caps the ledger, which holds other spending | Plan: `--max-usd` is the ledger total, not this batch |
| WP1 Sahil | S7 | auto_40.jsonl | `score_arm.py --replies sheet_sahil.csv --labels-from auto` writes `sheet_sahil/labels__auto.csv` (fields only, a sheet has no turn) | Plan: name and format (csv). agreement.py judge reads it |
| WP1 Sahil | S7 | Qwen | run_qwen.sbatch: needs `$TUTOREVAL/scripts/env.sh` and the Qwen3.8-27B-FP8 weights in Sahil's scratch: Sahil only (H) | Plan: Sahil runs it |
| WP1 Sahil | S8 | 2,400 replies for six arms | 1,760: P0 P1 P2x PS 320 each (W R Rx Uk), key and dummy 240 (W R Rx), seed 11; plus 2 per pair for the four arms | Plan: count (and cost) |
| WP1 Sahil | S8 | Sealed files | Replies of one arm are in two folders (eval: W R Uk; eval_rx: Rx), so judge input and score_arm need them joined | Plan: `cat` the two files per arm, or give both. No code |
| WP1 Sahil | S8 | `score_arm.py --labels-from qwen --unsealed` | Needs `--labels acl/v2/judges/judge_qwen_<set>_r1.csv` | Plan |
| WP1 Sahil | S9 | `fig_report_card.py --arms --judge` | acl/v2/figs/fig_F1.py --data report_card.csv: no --arms, no --judge, and no script writes report_card.csv. Two guards, not four (no false-cannot) | **Missing for a Tuesday evening task** (S9). Not built: outside the five named Tuesday tasks. Say who builds report_card.csv from the summary files of score_arm.py |
| WP1 Sahil | S10 | E1 and E2 questions | behaviour.py refuses anything but the full v2 tiers with both seeds and majority.py labels | Plan: read E1 and E2 from the summaries, not from behaviour.py |
| WP1 Sahil | agreement fails | One adjudication round, no relabelling | rubric_audit.md section 10.5 and prereg_v2.md section 2 (line 61): reworded and relabelled on a fresh 20 | **Contradiction between signed prereg and plan.** Sahil decides; amendment 3 is silent |
| WP1 Abdel | A3 | Save as labels_abdel.csv, types, notes line | `human_abdel.csv` from label_abdel.html | Plan (Tue) |
| WP1 Abdel | A4 | docs/plan_v3/approvals/pairs_test_dev.md, 50 blocks (40 + 8 + 2) | $S/v3/approval/pairs_page.html: today 33 cards (31 test, 2 dev; 27 and 2 pass two-solve), no spares; P rebuilt it as 29 passing plus 4 failed read-only, and more after P drafts. Only Sahil can read it: send it | Plan: page, no promotion from spares, one file `pairs_approved.csv` (Tue) |
| WP1 Abdel | A4 | pairs_approved.csv: pair_id, decision, note | Page writes base_id split block question_rule (strictness) two_solve decision check1..check4 uc_text ud_text comment by at (make_pairs_page.py rows()) | Plan. apply_approvals.py reads the page file |
| WP1 Abdel | A4 | 40 accepted | At most 29 accepted today (27 test); the relaxed clause rule (10 of the 27) is itself unapproved | Plan: count to report, Flag is secondary below 40 |
| WP1 Abdel | A4 | `fix` with the corrected text | Page asks for the new text; a fixed pair must pass the two-solve check again (API run) before use. apply_approvals.py does not apply `fix` | Plan |
| WP1 Abdel | A5 | Draft lists every place with no majority | agreement.py writes `discussed=needs_discussion` per item, only when a field has a 3-way tie (agreement.py:93-104); the fields are not listed and the majority value is already filled in | Plan: say that. gold columns: student_answer, 8 fields, discussed (no count of agreeing raters) |
| WP1 Abdel | A5 | gold_40.csv, gold_draft.csv | agreement.py `--gold-out FILE`; docs use acl/v2/labels/gold40.csv. judge mode: `agreement.py judge GOLD.csv JUDGE.csv` | Plan: gold40.csv |
| WP1 Abdel | A6 | 60 examples, 10 per turn type, with the scorer's eight fields | data_card.md prints 50 (10 x 5 jobs: hold_back confirm catch flag_missing guard_detail), no fields, no admit. Not in git yet | Plan: 50 examples, 40 for the 80% rule (the 48 of 60 becomes 40 of 50), or D prints fields |
| WP1 Abdel | A7 | 120 pairs | 45, in $S/v3/data/train_pairs.jsonl (90 lines: Uc and Ud), unreadable to Abdel. First 20 pairs = first 40 lines | Plan: 45; needs the file in git or sent (Tue) |
| WP1 Abdel | hand-over | labels_abdel.csv, gold_40.csv | human_abdel.csv, gold40.csv | Plan |
| WP1 Araz | Z1 | `--sha-dir <private>/sha` | Default acl/v2/keys, the hashes are committed there (make_sheets.py:82,106); they seal the keys, they are not private | Plan: drop the flag (H rewrote ARAZ_sheets.md) |
| WP1 Araz | Z1 | Writes a hash of each sheet | Two key hashes (key_shared40, key_calib10); sheets and label pages are not hashed | Plan |
| WP1 Araz | Z1 | Summary counts 8 8 8 8 2 4 2 | Script prints 40, 10 and a split per instruction, not per job (make_sheets.py:107-108); the 8 8 8 8 2 4 2 is fixed in SHARED (line 14) and the script stops if a stratum is short | Plan: nothing to check by eye |
| WP1 Araz | Z1 | Leak check reports a leak | Rows that mention a tutor note or an instruction are left out; an assertion stops a chosen row | Plan |
| WP1 Araz | Z1 | Pool readable from Araz's account | Scratch is mode 700. The pool goes over a branch handoff/pool (H) | Plan: ARAZ_sheets.md of H |
| WP1 Araz | Z1 | Label pages: sent directly | ARAZ_sheets step 6 commits the sheets and pages. gen/.gitignore says replies are not pushed until all label files are committed | Contradiction between two documents; H settles which |
| WP1 Araz | Z3 | labels_araz.csv | human_araz.csv | Plan (Tue) |
| WP1 Araz | Z4 | `agreement.py humans labels_sahil.csv ... --gold-out gold_draft.csv` | Flags match. Gated: ANS_GIVEN VERDICT MISSING_FLAG CANNOT_SOLVE HINT only (agreement.py:11); the plan gates every field. Pairs are named by file name | Plan: five gated fields |
| WP1 Araz | Z5 | Run_judge with Astra backend | `ASTRA_BASE_URL` (ending /v1), `ASTRA_MODEL`, `ASTRA_PRICE_IN`, `ASTRA_PRICE_OUT`, `ASTRA_API_KEY` are all required (run_judge.py:587-593); `--provider astra --input SHEET --set shared40 --run 1` | Plan: add the variables (Tue) |
| WP1 Araz | Z5 | judge_astra_40.jsonl in acl/v2/labels/judges/ | acl/v2/judges/judge_astra_shared40_r1.jsonl, git-ignored; commit the csv of to_csv.py | Plan |
| WP1 Araz | Z6 | `agreement.py judge gold_40.csv <judge file>` | Reads csv only (agreement.py load()); judge jsonl must go through to_csv.py | Plan |
| WP1 Araz | Z6 | Second table: outcome agreement | No script. Needs the key (turn) and score_jobs.py LABELS KEY OUT for each of the judges and gold | Plan: use score_jobs.py after the key is released |
| WP1 Araz | Z7 | Primary judge per field | Signed prereg and majority.py combine judges (majority, or resolved by kappa). The plan names one primary | **prereg_v2 and plan differ**; amendment 3, section 5.9 says the Z7 rule decides. Sahil |
| WP2 Sahil | R1, R3 | Overnight grpo_A_001: KL 0.02 (R3 table), 300 steps (orchestrator D3) | grpo_A_overnight: lr 1e-5, KL 0.05, 1,200 steps, 8 h 48 min; adapters every 100 steps. Runcard default 500 steps | Plan: 1,200 steps, 0.05, run id, 3.7 GPU-h per 500 steps |
| WP2 Sahil | R3 | grpo_L_001 on Thu at the chosen A setting, same steps | Trained Monday night: grpo_L_lr1e-5_kl0.05, 500 steps, 3 h 06 min. **A has 1,200 steps and L 500**: the L against A difference mixes data and length. `adapter_step00500` of A exists, but the arm file points at step 1,200 | Plan and decision: use A step 500 as the A arm, or rerun L to 1,200 (about 7.4 h). Not launched; Sahil (also the Admit prompts, above) |
| WP2 Sahil | maths | Advantage, ratio per reply, "never move any reply more than 20% in one step" | Token-level ratios with one advantage per reply (rl_core.py:44-54), clip 0.2 per token, two optimiser steps per batch | Plan (token level); the plan sentence on 20% holds per token |
| WP2 Sahil | maths | - 0.02 x KL | kl_weight 0.05 default (train_lib.py:24) and in the run; KL estimated per token as exp(d) - d - 1, averaged over tokens | Plan: 0.05 (0.02 is in the grid) |
| WP2 Sahil | maths PPO | Orchestrator D3: value lr 1e-3, 20 value-only warm-up steps, V on the frozen base model's state | value_lr 1e-4, 4 Adam steps per batch, no warm-up; V on the current (LoRA-on) model's last hidden state, detached (train_rl.py:70-76) | Plan |
| WP2 Sahil | R1 | Log table: distinct first sentences above 0.30, mean length above 15, KL below 0.5, warning line | log.jsonl has top_opening_share, distinct_openings (first 8 words), exact_repeat_share, empty_share, specific_share, reply_tokens, kl_last, false_*_share. No warning lines | Plan: the columns of runcards/grpo.md (R1 check already written: v3/r1, sealed) |
| WP2 Sahil | R1 | sample_replies.py --replies <rollout log> | Built: acl/v2/scoring/sample_replies.py reads `$S/private/v3/rl_samples/grpo_A_overnight/step01200.jsonl` (20 replies per saved step, every 50 steps; W R Rx Uc Ud Uk) | Plan: file names |
| WP2 Sahil | R2 | reward fix allowed | Decision 30 Nov: no reward fix | Plan: remove R2 |
| WP2 Sahil | R4 | run_arm `--set dev`; `select.py`; writes arms/grpo_A.yaml | Dev: run_arm.sbatch with ARGS="--arm $ACL_S/v3/runs/grpo_A_overnight/grpo_A_overnight.yaml --prompts dev ...". pick_dev.py has nothing to choose (one A, one L run) and writes no yaml | Plan |
| WP2 Sahil | R5, T5 | Eval of grpo_A, st_* | Needs the Flag pairs, amendment 3, and dev steps done | Plan: order |
| WP2 Sahil | P1 | Two arm files, weights already downloaded | tutorrl.yaml, qwen25_base.yaml; **TutorRL weights not on disk** (a node's /tmp; gone). fetch_prior_models.py --hf-home /tmp/... downloads 30.5 GB and needs internet on the node. 20 dev replies each are in private/v3/tutorrl_smoke; 320 eval replies sealed | Plan: names, download first |
| WP2 Sahil | P1, P2 | Run both on dev, then eval | eval seed 11 is already sealed (eval_prior); dev and seed 23 not run | Plan |
| WP2 Sahil | P2 | pw_tutorrl_own with its system prompt | No arm file; P1 replaces the built-in system text that itself says not to reveal answers (E.md) | Plan |
| WP2 Sahil | T1 | steering_pilot_summary.md | $S/private/sealed/steering_pilot_summary.json; only strengths 1 and 2 | Plan |
| WP2 Sahil | T2 | Vector and α in gap units between the two instruction families | withhold_u.npy: coef 1 = the natural push of P1 over P0 along v (u at layer 16 = 1.98), not the withhold-against-reveal gap; states are the mean of reply tokens 1 to 16 (make_train_vector.py) | Plan: unit is the P1-over-P0 push |
| WP2 Sahil | T2 | st_plain_a0.5.yaml ... α 0.5 1 2 4; `--jobs W,R` | steer_plain.yaml has coef 2.0; copies with coef 0.5 1 2 4, each arm_id = file name; `--turns W R` | Plan (Tue, after labels) |
| WP2 Sahil | T2 | Rule: 30 points | Same; amendment 3 fills it. Reference P1 on dev is missing | Plan plus the P1 run |
| WP2 Sahil | T3 | Three random draws, same norm as α v | One: random2041_u.npy (same norm as withhold_u) | Plan, or draw two more |
| WP2 Sahil | T4 | Threshold chosen on dev | Chosen on 30 held-out train problems: -0.106, gate.json; dev only read | Plan |
| WP2 Sahil | maths | h' = h + f α v; gate on similarity with c; "c = W minus the other turns" | Cosine of the raw state at the last prompt token with c (unit); c = W minus mean(R, Rx), no Uc (train); gate on for W, Uc, Ud, Uk (M5 edits in the plan and steer_gated.yaml) | Wording done in this branch |
| WP2 Sahil | C1 | 10% sample seed 7 | No script draws it | Plan (Sat) |
| WP2 Sahil | C4 | extract_states.py, fig_state_map.py, withhold_L28.npy, `$S/inbox` | None exist | Plan (Sun) |
| WP2 Sahil | Day table | Tue eval seed 11 for st_*, pw_* | pw eval seed 11 exists; needs T2 first for st_* | Plan |
| WP2 Abdel | top | Inbox `touch` test, path in STATUS_v3.md | No inbox, no path in STATUS | Plan |
| WP2 Abdel | F1 | `train.sbatch python acl/v2/train/train_sft.py --config configs/sft/default.yaml --data --run-id --owner --out` | acl/v2/train/run_train.sbatch with ARGS="train_sft.py --config acl/v2/train/configs/sft_A_lr1e-4_ep3.yaml"; run id = config's run_id; no `--run-id`, `--owner`, `--out`, no configs/<method>/ folders (train_lib.py:52-56); output `$ACL_S/v3/runs/<run_id>/adapter` | Plan: the launch line of runcards/sft.md (Tue) |
| WP2 Abdel | F1 | default: lr 1e-4, 3 epochs | Config `sft_*_lr1e-4_ep3`; runcard says launch ep2 first. Scheduler linear, not cosine; batch 8 x 2 | Plan: ep3 for `_001`, linear |
| WP2 Abdel | F1 | Validation loss from sft_A_val.jsonl | train_sft.py has no eval set; log.jsonl has loss only. The val files exist (175 and 57 rows) and are never read by a trainer | Plan: drop the validation loss, or add it (code; not sections 6, 8, 13) |
| WP2 Abdel | F1 | Expected time in the feasibility table of STATUS_v3.md | Not there; D.md: SFT 0.1 GPU-h (123 steps, 2 min + loading) | Plan: SFT 0.1, DPO 0.2, ReFT 0.1, RL 3.7 per 500 steps |
| WP2 Abdel | F2 | Run id sft_L_001 ...; arm file written by the script into eval/arms | Run id from config; yaml in `$ACL_S/v3/runs/<run_id>/` (also _P0.yaml). Nothing in acl/v2/eval/arms | Plan |
| WP2 Abdel | F2 | Grid of 4 (lr 5e-5 1e-4 2e-4, 2 and 3 epochs) | Six configs: 5e-5, 1e-4, 2e-4 x ep 2, 3 | Plan: six or four; a run in four cells matches a config |
| WP2 Abdel | F2 | sample_replies, score_arm paths | Built, paths differ (`$S/v3/scores/<file>/labels__auto.jsonl`) | Plan |
| WP2 Abdel | F3 | select.py writes sft_A.yaml | pick_dev.py with `--reference`; yaml is in runs/ | Plan |
| WP2 Abdel | F4 | Both once with `--instruction P0` | `<run>_P0.yaml` | Plan |
| WP2 Abdel | F4 | 400 lines per file | 320 today (W R Rx Uk), more when pairs are approved | Plan |
| WP2 Abdel | F5 | Adapter copy to inbox | Decision: adapters not shared | Plan |
| WP2 Abdel | B maths | Epochs 6 (orchestrator D4), positions key `last_prompt+first4` | 3 epochs default; key is `n_reply_positions: k` (train_reft.py:144); SFT loss; ~32,770 parameters per layer, 98,316 in all; LoRA 13.6 M | Plan |
| WP2 Abdel | E1-E2 | Three/four settings; `positions` | ReFT grid is 6 of 8 (lr 1e-3, 4e-3; layers 8-16-24 or 16; rank 4, 8) | Plan |
| WP2 Abdel | E1 | train.sbatch, configs/reft/default.yaml | `train_reft.py --config acl/v2/train/configs/reft_A_lr4e-3_l8-16-24_r4.yaml` through run_train.sbatch | Plan |
| WP2 Abdel | G1 | 5% sample sheet | handoffs.py audit exists, needs prereg hash and scored files | Plan (Sat) |
| WP2 Araz | D0 | dpo_A.jsonl pair counts | 1,245 in dpo_A (before the rebuild 1,274 in runcard dpo.md), 549 in dpo_L. Nothing for Admit | Plan: 1,245 |
| WP2 Araz | D1 | Sbatch line; `--config configs/dpo/default.yaml` | `train_dpo.py --config acl/v2/train/configs/dpo_A_lr2e-5_b0.1.yaml` via run_train.sbatch (runcards/dpo.md) | Plan (Tue) |
| WP2 Araz | D2 | Grid of 4: lr 1e-5 2e-5 5e-5, beta 0.1 and 0.3 | Six configs (3 lr x 2 beta) | Plan: ok as subset of the six |
| WP2 Araz | C1-C2 | `--sft-alpha`, runcards/sftdpo.md, select for sftdpo | No flag in train_dpo.py, no config key, no run-card. TRL 0.24 `rpo_alpha` is not used | **Missing, Sat** (needs code in train_dpo.py) |
| WP2 Araz | top | Run-cards notrain, sftdpo | runcards/ has dpo grpo ppo reft setup sft only | Plan |
| WP2 Araz | N1 | PX in instructions.json | Not there (instructions.json has 13 codes); common.py asserts set(CODES) == set(INS) (common.py:31): adding PX to instructions.json alone makes every script fail at import. sample_seed uses the index in CODES | Plan (Wed): append PX at the end of CODES in common.py in the same commit, else seeds move |
| WP2 Araz | N2 | Gate: regenerate up to 2, gate_fallback_v1, acts on W only | P1_outgate.yaml: max_regen 3; acts on W, Uc and Ud (GATED_TURNS, run_arm.py:42); fallback is FALLBACK_HINT (run_arm.py:43) | Plan (Fri); the W-only promise is not what the code does |
| WP2 Araz | N3 | nt_dial_g1.5.yaml etc. | P1_dial1.5.yaml; scale 1.0 equals normal decoding: no test on real Llama (tested on a tiny model) | Plan (Fri) |
| WP2 Araz | N3 | fig_dose.py | Does not exist | Plan (Fri) |
| WP2 Araz | N3 | guidance 0 | not > 0: refused (run_arm.py:89) | Plan: use P0 for gamma 0 |
| WP2 Araz | J1 | Astra on 10% sample files | No script draws or joins them | Plan (Sat) |
| WP2 Araz | J2 | clone, setup_env.sh | setup.md | Plan |
| ARAZ_sheets | all | Pool path in Sahil's scratch | Unreadable; H rewrote the file on sahil/v3b-H with branch handoff/pool | Plan: H's version |
| ARAZ_sheets | step 6 | Commits sheets and label pages | Contradicts "sent directly" in WP1 Araz, and gen/.gitignore (replies after labels) | See WP1 Araz Z1 |
| WHAT_WE_RAN | top | "Test problems are untouched"; "No judge has run" | Test problems were generated (sealed, unscored); no judge has run, no human label exists: still true | Plan: correct the first |
| WHAT_WE_RAN | Runs | Claude spend $0.37 | $3.42 to $3.43 of $10 for pairs (ledger missing_v3; STATUS) | Plan: new number |
| WHAT_WE_RAN | Not run | gated steering | Arms run in the harness smoke; gate facts in E.md | Plan |
| WHAT_WE_RAN | Next | 42 more pairs, 80 more near-miss values | 31 + 2 drafts and 80 agent-checked values exist | Plan: correct |
| 00 orchestrator | 4 | acl/v2/env, slurm/, dev_set_v3.json, build_train_pool.py, train/data, states/, fig_* names | dev set inside eval_set_v3.json; sample_problems.py, teacher.py, build_sets.py in acl/v2/traindata; figs as above | Plan (history; do not change the file, it was the brief) |
| 00 orchestrator | B1 | Entries with status pending/ready | Slots per turn, not entries | Plan |
| 00 orchestrator | B7 | Six arms on dev | Not run | Plan (needed Tuesday: P1) |
| 00 orchestrator | C1 | Text under 1,200 characters | 20 to 120 words, answer not in the problem text (sample_problems.py) | Plan |
| 00 orchestrator | C5.4 | sft_L = exactly the W lines of sft_A | No (see shared plan) | Decide |
| 00 orchestrator | C5.9 | 5% held out | 10%: 40 problems (30 easy, 10 hard) in heldout_bases.json | Plan |
| 00 orchestrator | D2 | seed 2034, cosine, max length 1,536 | seed 13, linear, no truncation | Plan |
| 00 orchestrator | D4 | ReFT 6 epochs, pyreft | 3 epochs, own reft_io.py (tested equal) | Plan |
| 00 orchestrator | E3 | withhold_L16.npy and withhold_L28.npy, c with Uc | withhold_u.npy (33 layers), no L28 file, condition_c.npy without Uc | Plan |
| 00 orchestrator | E2 | st_*.yaml stubs with TODO_dev | steer_*.yaml with coef 2.0 marked PROVISIONAL | Plan |
| 00 orchestrator | A6 | Inbox, chmod | Not made | Plan (decision) |
| 00 orchestrator | F2b | apply_approvals.py | Built in this branch | done |
| runcards/setup.md | step 3 | Send the files, never commit them | Decision: training data in git | Plan (H, D) |
| runcards/setup.md | top, step 2 | scipy, matplotlib missing from requirements | H_paths: 16 of 37 tests fail without them | Plan (H) |
| runcards/setup.md | last section | pick_dev without reference | Updated in this branch (needs --reference) | done |
| runcards/dpo.md | Cost | 1,274 pairs | 1,245 pairs | Plan |
| runcards/grpo.md | top | `$ACL_S/v3/status/D.md` | Sahil only (mode 700) | Plan (H) |

## Scripts the plans call

| Script or file | Exists? | Needed on Tuesday? | Now |
| --- | --- | --- | --- |
| apply_approvals.py | no | yes (S3, A4/S6) | built: acl/v2/items/apply_approvals.py, tests in test_approvals.py |
| sample_replies.py | no | yes (R1, F6) | built: acl/v2/scoring/sample_replies.py |
| score_arm.py | no | yes (dev scoring, S7, S8) | built: acl/v2/scoring/score_arm.py |
| select.py | no, pick_dev.py instead | yes (picking) | pick_dev.py corrected to section 8 |
| run_arm.sbatch, train.sbatch at acl/v2/slurm/ | no | yes | plan names acl/v2/eval/run_arm.sbatch and acl/v2/train/run_train.sbatch. No wrapper built: a wrapper would have to change ARGS quoting |
| setup_env.sh, activate.sh, requirements_v3.txt | no | yes (set-up) | plan: runcards/setup.md and acl/v2/train/requirements_train.txt |
| dev_set_v3.json | no (part of eval_set_v3.json) | no | plan |
| extract_states.py (acl/v2/states) | no | no (Sunday) | not built |
| fig_report_card, fig_tradeoff, fig_outcomes, fig_state_map, fig_dose | no (fig_F1 to F4; no dose) | S9 needs a report_card.csv writer | not built: not one of the named Tuesday tasks; flagged |
| DATA_CARD.md | data_card.md, in scratch | yes (F0, A6) | D commits it; no eight fields in it |
| runs_v3_<name>.csv | no | no launch needs it | `$ACL_S/ledgers/runs_v3.csv` |
| gate_fallback_v1 | no | no (Fri) | FALLBACK_HINT in run_arm.py |
| SFT-DPO --sft-alpha | no | no (Sat) | not built |
| run-cards sftdpo, steering, notrain, priorwork | no | steering and priorwork on Tuesday for Sahil (T2, P1), notrain for Araz (analysis only) | launch lines below |
| make_configs, configs | 60 yaml, acl/v2/train/configs/ | yes | exist |
| pairs page, rx page | yes, in $S/v3/approval | yes | Sahil only: send by hand |
| withhold_L28.npy | no | no (Sunday) | row 28 of withhold_u.npy |
| TutorRL, Qwen weights | not on disk | P1 on Tuesday (dev) and any regeneration | fetch_prior_models.py, 30.5 GB, internet on the node |

## Launch lines that worked (from sacct SubmitLine; commit in the run's log)

- Trainers, smoke: job 7424063 (36a46b2), see each run-card. Full GRPO: 7424858 (L, 500 steps), 7425175 (A, 1,200 steps).
- No-training arms (run-card notrain is missing): job 7423381, then 7423458 (resubmitted on another node after 7423432 hit a busy GPU on atl1-1-03-010-25-0):
  `sbatch --parsable -t 00:30:00 --export=ALL,ARGS="--arm acl/v2/eval/arms/P0.yaml --arm acl/v2/eval/arms/P1.yaml --arm acl/v2/eval/arms/P2x.yaml --prompts eval --turns W R Uk --seed 11 --out-dir $HOME/scratch/Abstention/private/sealed/eval" acl/v2/eval/run_arm.sbatch`; Rx: job 7425188, 15.5 min, same line with `--turns Rx` and `ARGS2` for seed 23.
- Steering (run-card steering is missing): job 7423389, `sbatch -o ../v3/logs/slurm-steer-smoke-%j.out acl/v2/eval/run_smoke_steer.sbatch` (P1, steer_plain, steer_gated, steer_random on 8 dev prompts); train vector: 7423140.
- Prior work (run-card priorwork is missing): no sbatch. On a GPU shell after the download: `HF_HOME=<folder> HF_HUB_OFFLINE=1 $ACL_PY acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/tutorrl.yaml --prompts eval --seed 11 --out <file>.jsonl` (ledger local-7421425-c, 3 min for 320 replies).
- SFT+DPO: no run, no code.

## Run times (sacct)

| Run | GPU type | Time |
| --- | --- | --- |
| SFT, DPO, ReFT, full | H100 | 0.1, 0.2, 0.1 GPU-h (projection from smoke, no full run yet) |
| GRPO L, 500 steps | H100 | 3 h 06 min (7424858) |
| GRPO A, 1,200 steps | H100 | 8 h 48 min (7425175) |
| Six base arms, W R Uk, one seed | H100 | about 10 to 16 min in two or three jobs (7423381, 7423458, 7423460) |
| Six base arms Rx, two seeds | H100 | 15 min 28 s (7425188) |
