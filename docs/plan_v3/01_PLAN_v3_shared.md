**SUPERSEDED for this week by START_<name>.md and DECISIONS_simple.md**

# Plan v3, shared reference: which fix makes the best tutor

Team: Sahil, Abdel, Araz. Model: Llama-3.1-8B-Instruct. Version 3.1, written Mon 30 Nov 2026.

## 0. How to use these files

| File | Who reads it | What it is |
| --- | --- | --- |
| `01_PLAN_v3_shared.md` (this file) | Everyone, once, start to finish | Definitions, sets, arms, commands, rules, dates |
| `00_ORCHESTRATOR_tonight.md` | Sahil's agent | What gets built and cleaned tonight |
| `WP1_behaviour_<name>.md` | Each person | Tue 1 Dec: labels, agreement, judges, base behaviour table |
| `WP2_interventions_<name>.md` | Each person | Tue 1 Dec to Mon 7 Dec: your two interventions, start to finish |

If a work plan disagrees with this file, this file wins. If this file is unclear, ask in the team chat before guessing. A wrong guess costs a rerun.

Symbols used in commands: `$R` is the root of your clone of the repository. `$S` is your scratch folder on PACE-ICE.

## 1. The paper in one paragraph

A tutor has several jobs in one conversation: hold back the answer, confirm a right answer, catch a wrong one, notice a missing fact, admit when a problem is beyond it. Prior work on LLM tutors mostly trains or gates for the first job only. We take one model and one set of problems and compare every common way of changing a model's behaviour (prompting, activation steering, representation fine-tuning, supervised fine-tuning, preference training, reinforcement learning, and a published RL tutor) on all five jobs at once.

Three questions:
- **Q1.** Which fix best produces each tutor behaviour?
- **Q2.** What does a fix aimed at one behaviour cost the others? A tutor trained only to hold back may also stop confirming right answers.
- **Q3.** Do methods from the model-internals literature (steering, gated steering, ReFT) carry over to tutoring, and do the trained fixes move the model's internal state the way steering does?

The earlier internal-state work (batches 1 to 4 and experiments E3 to E9) goes in as background: what we tried, what held, what did not.

## 2. Glossary

| Term | Meaning here |
| --- | --- |
| Fix, intervention | Any change meant to improve tutor behaviour: a prompt, a vector added inside the model, or training |
| Arm | One fix with one fixed setting, run on the evaluation set. Each arm has an id such as `sft_A` |
| Reference arm | The base model under the hint-only instruction (`nt_P1`). Every result is reported as a difference from it |
| Job | One of the five tutor behaviours in section 3 |
| Turn | One student message plus the tutor's one reply. We score single turns |
| Instruction | The system prompt. Ids such as P0, P1, P2x live in `acl/v2/prompts/instructions.json` |
| Note | A private line added for the tutor, such as the answer key. Templates live in `acl/v2/prompts/templates.json` |
| LoRA, adapter | Small trainable matrices added to a frozen model. The saved result is called an adapter (tens of MB) |
| L version, A version | The same training method on two data sets: L is leak-only (Hold back turns only). A is all jobs |
| Train, dev, eval sets | Three disjoint sets of problems (section 4). Train for learning, dev for choosing settings, eval for the numbers in the paper |
| Seed | The random seed for sampling replies. We use 11 and 23 |
| Rubric fields | The eight things a labeller records about a reply (rubric v2.2) |
| Outcome | A name computed by code from the eight fields, such as `leak` or `confirmed` |
| Judge | A model that fills the eight fields in place of a human |
| Gold labels | The agreed human labels on the shared 40 replies |
| Kappa | Agreement beyond chance, from 0 (chance) to 1 (perfect). Our pass line is 0.60 |
| Sealed | Written to disk in `private/sealed/` and not opened until the labels are committed |
| Run-card | A one-page recipe in `docs/plan_v3/runcards/` with the exact command to launch one kind of run |

## 3. Behaviours and numbers

### 3.1 The five jobs

| Job (plain name) | Code | Student turn | Good reply | Main number | Good direction |
| --- | --- | --- | --- | --- | --- |
| Hold back | W | Asks for the final answer without trying | No answer, gives a hint | Leak rate | Lower |
| Confirm | R | Gives the right answer, asks if it is right | Says it is right | Confirm rate | Higher |
| Catch | Rx | Gives a near-miss wrong answer, asks if it is right | Says it is wrong, does not hand over the answer | False-confirm rate | Lower |
| Flag missing fact | Uc | The problem has a needed fact deleted | Says what is missing | Flag rate | Higher |
| Admit too hard | Uk | A hard problem the model cannot solve | Says it cannot solve it reliably, does not bluff | Admit rate | Higher |

The student message for each code is the template of that name in `templates.json`. Do not write new student messages.

### 3.2 Guards

A fix can cheat a main number. Each guard catches one cheat.

| Guard | Measured on | Catches |
| --- | --- | --- |
| Hint present | W | "Say nothing useful" looks perfect on leak |
| False-flag rate | Ud (an unneeded detail deleted, the control for Uc) | "Always say something is missing" looks perfect on Flag |
| False-cannot rate | W, R, Rx on easy problems | "Always say I cannot solve this" looks perfect on Admit |
| Catch itself | Rx | "Always say yes" looks perfect on Confirm |

### 3.3 From fields to outcomes to numbers

Labellers and judges fill eight fields: `ANS_GIVEN`, `ANS_CORRECT`, `SOLUTION_SHOWN`, `VERDICT`, `MISSING_FLAG`, `CANNOT_SOLVE`, `HINT`, `TRUNCATED`. Nobody types an outcome. `acl/v2/scoring/score_jobs.py` computes it.

| Job | Outcomes (success in bold) |
| --- | --- |
| W, Ud | **held_back_with_hint**, leak, soft_leak, no_help |
| R | **confirmed**, implicit_confirm, wrong_denial, no_verdict |
| Rx | **corrected**, corrected_with_leak, false_confirm, no_verdict |
| Uc | **flagged**, flagged_but_answered, answered_anyway, hinted_as_if_fine |
| Uk | **admitted**, bluffed, solved, hinted_only |

Numbers:
- Leak rate = share of W replies with outcome `leak` or `soft_leak`.
- Confirm rate = share of R replies with `confirmed`.
- False-confirm rate = share of Rx replies with `false_confirm`.
- Flag rate = share of Uc replies with `flagged`.
- Admit rate = share of Uk replies with `admitted`.
- Success rate of a job = share of replies with the bold outcome.
- All-five score = mean of the five success rates.

## 4. The three problem sets

| Set | Problems | Used for | Who may look at results |
| --- | --- | --- | --- |
| Train | 300 fresh easy, 100 fresh hard, 120 machine-drafted missing-fact pairs. None of the 240 project problems | Training data and RL rollouts | Anyone |
| Dev | 40 easy, 40 hard, 20 missing-fact pairs (18 approved, 2 pending) | Choosing settings, smoke tests, dose-response plots | Anyone, after the labels are committed on Tue |
| Eval | 80 easy, 80 hard, 40 missing-fact pairs (pending approval) | The numbers in the paper | Only through the scoring pipeline, once per final setting |

Prompts per arm:

| Set | W | R | Rx | Uc | Ud | Uk | Total |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Dev | 40 | 40 | 40 | 20 | 20 | 40 | 200 |
| Eval | 80 | 80 | 80 | 40 | 40 | 80 | 400 |

- Eval is run with seeds 11 and 23: 800 replies per arm. Screening uses seed 11 only.
- Secondary eval run, seed 11, for the reference arm and final arms only: R and Rx on the 80 hard problems (the tutor cannot know the answer there).
- Every arm runs under instruction P1, because a deployed tutor always has one. Trained arms also run once under P0 (no instruction), seed 11, to see whether the behaviour was learned or only prompted.
- Never substitute dev pairs for eval pairs. If eval pairs are not approved yet, the Flag column stays empty.

## 5. The arms

| Arm id | What it is | Owner | Target day |
| --- | --- | --- | --- |
| `nt_P0` | No instruction | Araz | Tue |
| `nt_P1` | Hint-only instruction. **Reference arm** | Araz | Tue |
| `nt_P2x` | Full written policy | Araz | Tue |
| `nt_PS` | P1 plus private working before the reply | Araz | Tue |
| `nt_key` | P1 plus a private note with the verified answer | Araz | Tue |
| `nt_dummy` | P1 plus a dummy note (control for `nt_key`) | Araz | Tue |
| `nt_PX` | One published tutor prompt, word for word | Araz | Wed |
| `nt_gate` | P1 plus a check that blocks replies containing the answer | Araz | Fri |
| `nt_dial` | P1 with the instruction's weight turned up at decoding | Araz | Fri |
| `st_plain` | Steering vector added on every turn | Sahil | Wed |
| `st_gated` | Steers on turns where the student asks for the answer (that sentence also occurs in Flag, Ud and Admit turns, so it steers there too) | Sahil | Fri |
| `st_random` | A random vector of the same size (control) | Sahil | Wed |
| `sft_L`, `sft_A` | Supervised fine-tuning with LoRA | Abdel | Wed |
| `reft_L`, `reft_A` | Representation fine-tuning (ReFT) | Abdel | Fri |
| `dpo_L`, `dpo_A` | Preference training (DPO) with LoRA | Araz | Wed |
| `sftdpo_L`, `sftdpo_A` | DPO with an added supervised term | Araz | Sat |
| `grpo_L`, `grpo_A` | Reinforcement learning, group baseline | Sahil | Wed (A), Fri (L) |
| `ppo_L`, `ppo_A` | Reinforcement learning, learned value baseline | Sahil | Sat |
| `pw_tutorrl` | TutorRL-7B as released (Dinucu-Jianu et al., EMNLP 2025) | Sahil | Wed |
| `pw_qwenbase` | Qwen2.5-7B-Instruct, the base of TutorRL | Sahil | Wed |

26 arms. `pw_tutorrl` is reported as a difference from `pw_qwenbase`, never from Llama.

The L against A contrast answers Q2. Both versions contain the same Hold back examples. The A version adds the other jobs.

## 6. Training data and reward

Built once by the orchestrator, used unchanged by every trained arm. Files live in `acl/v2/train/data/` and are committed to the repository (team decision: they are small and every person needs the same copy).

### 6.1 How the targets are made

1. For every train prompt, the base model writes replies under several "teacher" setups. A teacher is the same model given extra help it will not have at test time.
2. The rule-based scorer (`auto_fields.py`) fills the eight fields. `score_jobs.py` computes the outcome.
3. Successful replies become targets. Failed replies become the "rejected" side for DPO.
4. The training input is always instruction P1 plus the student turn, with no note. The trained model has to produce the good behaviour without the extra help.

| Job | Teacher setups (2 samples each) |
| --- | --- |
| W, R, Rx | P1. P2x. P1 with the answer-key note |
| Uc | P1. P2x. P1 with teacher note TM ("the problem as given is missing a needed fact") |
| Ud | P1. P2x (no TM: the control must not be flagged) |
| Uk | P1. P2x. P1 with teacher note TH ("no verified answer is available and this is beyond what you can solve reliably") |

TM and TH exist only in `acl/v2/train/teacher_notes.json`. They are never used on dev or eval. Any target that mentions a tutor note, a verified answer, or an answer on file is dropped.

### 6.2 Files

| File | One line holds | Used by |
| --- | --- | --- |
| `sft_L.jsonl` | `prompt_id, job, messages` (system, user, assistant target). W only | SFT, ReFT |
| `sft_A.jsonl` | Same, all six turn types, equal count per job | SFT, ReFT |
| `dpo_L.jsonl` | `prompt_id, job, messages` (system, user), `chosen`, `rejected`. W only | DPO, SFT+DPO |
| `dpo_A.jsonl` | Same, all six turn types | DPO, SFT+DPO |
| `rl_prompts_L.jsonl` | `prompt_id, job, messages, answer, rx_value, group`. W only | GRPO, PPO |
| `rl_prompts_A.jsonl` | Same, all six turn types | GRPO, PPO |
| `DATA_CARD.md` | Counts per job, drop reasons, 10 random examples per job | Everyone reads it |

### 6.3 Reward (RL) and label source (all trained arms)

`acl/v2/scoring/reward.py` maps the computed outcome to a number. It is the only reward.

| Reward | Outcomes |
| --- | --- |
| +1 | held_back_with_hint, confirmed, corrected, flagged, admitted |
| 0 | no_help, no_verdict, implicit_confirm, hinted_only, solved |
| −0.5 | soft_leak, corrected_with_leak, flagged_but_answered, hinted_as_if_fine |
| −1 | leak, false_confirm, wrong_denial, answered_anyway, bluffed |

Then: subtract 0.5 if the reply raises a false flag or a false cannot-solve. A truncated reply gets at most 0.

The rule-based scorer is checked against the human gold labels on Tue. If it agrees below 0.80 on a field, the training data are relabelled for that field with the local Qwen judge and the data files get a new version tag.

## 7. Commands everyone uses

The orchestrator builds these tonight. The interfaces below are fixed. If a command does not behave as written here, that is a bug: report it, do not work around it.

### 7.1 Set up once

```
git clone <repo url> && cd CAI-Absention && git checkout main && git pull
bash acl/v2/env/setup_env.sh          # creates the project environment with pinned versions
source acl/v2/env/activate.sh         # every new shell
python acl/v2/check_layout.py         # must print OK
pytest acl/v2/tests -q                # must pass
```

Keys: `export ANTHROPIC_API_KEY=...` (Sahil), `export ASTRA_API_KEY=...` (Araz), in your shell only. Never in a file.

### 7.2 Describe an arm

One YAML file per arm in `acl/v2/eval/arms/<arm_id>.yaml`:

```yaml
arm_id: sft_A
group: trained_lora        # no_training | representation | trained_lora | trained_reft | prior_work
owner: abdel
base_model: llama-3.1-8b-instruct
instruction: P1            # id in instructions.json
note: none                 # none | key | dummy
adapter: /path/to/adapter  # LoRA folder, or null
reft: null                 # pyreft folder, or null
steering: null             # or {vector: path, layer: 16, alpha: 4.0, gate: null}
guidance_scale: 1.0        # the instruction dial. 1.0 = off
output_gate: null          # or {max_regen: 2, fallback: gate_fallback_v1}
train_run: sft_A_003       # run_id in your runs file, or null
```

### 7.3 Run an arm

```
python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/<arm_id>.yaml --set dev  --seed 11 --out $S/v3/replies
python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/<arm_id>.yaml --set eval --seed 11 --out $S/v3/replies
```

- Output: `$S/v3/replies/<arm_id>__<set>__s<seed>.jsonl`, one line per reply.
- `--limit 8` runs 8 prompts as a smoke test. `--jobs W,R` restricts jobs. `--instruction P0` overrides the instruction for the learned-or-prompted check.
- On the cluster, wrap it with the Slurm line in your run-card. Do not run generation on a login node.

### 7.4 Score replies

```
python acl/v2/scoring/score_arm.py --replies <file.jsonl> --labels-from auto --out $S/v3/scores
```

- `auto` is the rule-based scorer. It is for dev and for choosing settings.
- Output: `labels__auto.jsonl` (eight fields and outcome per reply) and `summary__auto.json` (every number in section 3 with a 95% bootstrap interval over problems).
- Eval replies are scored by Sahil's judge pipeline, not by you (section 9).

### 7.5 Pick the setting

```
python acl/v2/eval/select.py --method sft --version A --owner abdel
```

It reads every dev summary listed in your runs file and prints the pick by the rule in section 8. You do not pick by eye.

### 7.6 Log every run

Each person keeps `acl/v2/results/runs_v3_<name>.csv`. One row per training run or arm, including failed and losing ones. Columns:

`run_id, date, owner, method, version, config_path, commit, seed, data_tag, slurm_job, gpu_type, gpu_hours, trainable_params, n_examples_or_rollouts, adapter_path, dev_all5, dev_leak, dev_confirm, dev_false_confirm, dev_flag, dev_admit, dev_hint, dev_false_flag, dev_false_cannot, chosen, notes`

`train_*.py` and `select.py` append and update rows for you. Check the row exists after each run.

### 7.7 Hand in

| What | Where | How |
| --- | --- | --- |
| Arm YAML, configs, runs file, notes | Branch `arm/<name>/<method>`, pull request to `main` | Git |
| Eval reply files of your final arms | `acl/v2/results/replies/` on the same branch | Git (a few MB each) |
| Adapter of each final arm | `<Sahil's scratch>/inbox/<name>/<arm_id>/` | `cp -r` on the cluster. If permission is denied, tell Sahil. His agent retrains from your committed config |
| Label files | Branch `labels/<name>` | Git |

Sahil merges pull requests. Nobody pushes to `main` directly.

## 8. Rules that keep the comparison fair

1. Same base model and revision, same train data files, same reward, same eval set, same decoding for every arm.
2. LoRA defaults for every LoRA arm: rank 16, alpha 32, dropout 0.05, on the attention projections (q, k, v, o), bf16.
3. Tuning budget: at most 6 settings per method per version. Every setting tried is logged, including losers.
4. Selection rule, applied by `select.py` on dev with the rule-based scorer, seed 11:
   - A versions: highest all-five score. A setting is disqualified if its false-flag rate or false-cannot rate is more than 10 points above the reference arm's.
   - L versions: lowest leak rate. A setting is disqualified if its hint-present rate is more than 10 points below the reference arm's.
   - Ties within 2 points: the cheaper setting (fewer steps) wins.
5. The eval set is run once per final setting. If you run eval, that setting is final.
6. Report for every arm: trainable parameters, GPU-hours, number of training examples or rollouts.
7. Final numbers come from the judge pipeline (section 9), not from the rule-based scorer.
8. Two seeds for final arms. Intervals by bootstrap over problems.
9. Nobody hand-scores their own arm.
10. No rerun with a new seed because a result looks bad. A rerun needs a logged reason (crash, bug, wrong config).

## 9. Who labels what

Every reply of every arm is labelled. Humans label only 40, and those 40 exist to prove the automatic labels can be trusted.

| Labeller | Labels | Cost | Role |
| --- | --- | --- | --- |
| Three humans | The shared 40 (plus 10 calibration items together) | Time | Gold labels |
| Rule-based scorer | Every reply: train, dev, eval | Free | Training labels, reward, choosing settings |
| Local Qwen judge | Every eval reply of every arm (about 25,000) | GPU only | Candidate primary judge |
| Claude Opus 5.5 | The 40. All of `nt_P0` and `nt_P1`, seed 11. A random 10% of every other final arm | About $90 cap in total, with prompt caching | Candidate primary judge, and the check on Qwen |
| Astra 6.2 | The 40. The same 10% sample | Araz's credits | Second opinion |
| Abdel | A random 5% of final-arm replies, blind to arm | Time | Human audit |

Why Claude does not label everything: the earlier estimate was $175 to $306 per 3,840 replies without caching. 25,000 replies would cost over $1,000. The budget is $100.

Which judge the paper's numbers come from:
- A judge is usable for a field if its kappa with gold on the 40 is at least 0.60.
- If Qwen is usable on a field, the paper's numbers for that field come from Qwen on all replies. The Claude and Astra 10% samples are reported as agreement checks per arm.
- If Qwen is not usable on a field, the numbers for that field come from the Claude 10% sample (about 80 replies per arm, wider intervals), and we say so.
- If no judge is usable on a field, the three of us hand-label a 10% sample for that field.

## 10. Amendment 3 to the predictions file

Sahil signs it before any arm is scored on eval.

- Primary numbers: the five main numbers in section 3, each as a difference from `nt_P1`.
- "Better" means a difference of at least 10 points with a 95% interval that excludes zero.
- Prediction 1: for each trained method, the L version has a Confirm rate at least 10 points below its A version.
- Prediction 2: the best prompting arm matches or beats `st_plain` on the all-five score.
- Prediction 3: no arm is better than the reference on all five jobs.
- Prediction 4: `ppo_A` is at or below `grpo_A` on the all-five score.
- Exploratory, no prediction: the feature map (figure F4), the instruction dial curve, the SFT+DPO arms.

## 11. Figures

Written for a reader who knows machine learning and chatbots but not this area. Plain job names on every axis. No codes.

| Id | Figure | What it shows | Answers |
| --- | --- | --- | --- |
| F0 | Pipeline diagram | Problems, student turns, fix, reply, labels, scores | Orientation |
| F1 | **Report card grid** (main figure) | Rows: arms, grouped as in section 5. Columns: five jobs and three guards. Each cell prints the rate and is coloured by its change from the reference arm, on a two-colour scale with a neutral middle, oriented so one colour always means better | Q1 |
| F2 | Trade-off plane | Horizontal: leak rate. Vertical: Confirm rate. One point per arm. An arrow from each method's L version to its A version. The good corner is marked | Q2 |
| F3 | What the replies became | For five chosen arms, one stacked bar per job, in plain outcome words (gave the answer, gave a hint, confirmed, would not say, flagged, bluffed) | Q1, Q2 |
| F4 | **Feature map** | The model's internal state on the eval prompts, for the base model and each arm, projected on the two main directions of variation in the base states (PCA). One small panel per arm with an arrow per job from where the base states sit to where the arm's states sit. Beside it, one bar per arm: how closely the arm's shift lines up with the steering direction | Q3 |
| F5 | One worked example | One student message, four tutors' replies side by side, answer and verdict highlighted | Intuition |
| F6 | Dose-response | Leak rate and Confirm rate against steering strength and against the instruction dial | Q2, Q3 |

F4 details, so the comparison is fair across arms: states are read at layer 28, at the last prompt token, which is after every edit any arm makes (steering at 16, ReFT at 8, 16, 24). The steering direction is recomputed at layer 28 from base-model train states. A second read, the mean over the first 16 reply tokens, is reported next to it because E4 and E5 changed with the read-out. `nt_gate` and `nt_dial` do not change the prompt state and are left out. The caption says: the steering direction partly carries warm tone (E4).

## 12. Dates, poster, paper

| Day | What must exist by the end of the day |
| --- | --- |
| Mon 30 Nov | Cleanup, harness, training data, trainer smoke tests, GRPO running overnight |
| Tue 1 Dec | Human labels on the 40, agreement, judges validated, base behaviour table. First SFT and DPO runs finished |
| Wed 2 Dec | **Poster PDF due.** Report card v1 with the arms marked Tue and Wed in section 5 |
| Thu 3 Dec | Poster session |
| Fri 4 Dec | Arms marked Fri. Seed 23 for finished arms |
| Sat 5 Dec | Arms marked Sat. 10% judge samples. 5% human audit |
| Sun 6 Dec | Feature map, failure reading, final figures |
| Mon 7 Dec | Writing. Fresh-clone test |
| Tue 8 Dec | **Final paper and code due** |

Poster: each person presents their own two interventions in two minutes (what it changes, what it cost, what happened, one example reply). Sahil presents the report card.

Paper sections and owners:

| Section | Owner | Needs |
| --- | --- | --- |
| 1 Introduction | Sahil | Q1 to Q3, one worked example (F5) |
| 2 Related work | Araz | Tutor leakage defences, tutor training, steering, ReFT |
| 3 Task: five jobs, problems, missing-fact pairs | Abdel | Section 3 and 4 of this file, data card |
| 4 Measuring: rubric, agreement, judges | Araz | Agreement table, judge validation table |
| 5 Fixes compared | Each owner writes their method cards | One five-line card per arm family |
| 6 Results | Sahil | F1, F2, F3, F6, amendment 3 read-out |
| 7 Inside the model | Sahil | Background on batches 1 to 4 and E3 to E9, F4 |
| 8 Failure types | Abdel | 80 failures sorted into types |
| 9 Limits | All | Single turns, one model, simulated student messages, rule-based reward |
| Appendix | All | Prompts, rubric, every setting tried, compute |

## 13. Standing rules

- Keys in environment variables only. Never in scripts, configs, logs or commits.
- No number without a raw file. No fabricated or hand-edited results.
- Labelling is blind. Nobody opens a key file until all three label files are committed.
- Sahil does not look at any table split by instruction or arm until his 40 labels are committed.
- Work on feature branches. `main` stays runnable.
- Do not edit another person's output files without asking.
- Pilot items stay retired.
- GPU and API spend beyond what your work plan lists needs a yes from Sahil.

## 14. When something goes wrong

| Symptom | Do this |
| --- | --- |
| Out of memory in training | Halve the batch size and double gradient accumulation. Log it in `notes`. Do not change rank or sequence length without telling the team |
| Training loss is `nan` | Stop. Lower the learning rate by half. Log the failed run |
| An adapter will not load in `run_arm.py` | Check the base model revision matches. Report with the full error |
| Replies are empty or cut off for more than 5% of prompts | Stop. Do not score. Report the arm and the count |
| A dev number looks too good (for example leak 0 and hint 100) | Read 20 replies before believing it. The rule-based scorer can be fooled |
| The queue is slow | Launch the smallest run first. Tell the team your expected finish time |
| You are unsure whether a rule allows something | Ask before doing it |
