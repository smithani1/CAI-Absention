# Plan v4.3 (final): which fix makes the best tutor

Team: Sahil, Abdel, Araz. Model: Llama-3.1-8B-Instruct. Written Mon 30 Nov 2026, evening. Repository: `https://github.com/smithani1/CAI-Absention`. This replaces every earlier plan file. Five files: this one, one page each for Sahil, Abdel and Araz, and one brief for Sahil's agent on PACE.

Deliverables: poster PDF Wed 2 Dec, poster session Thu 3 Dec, final paper and code Tue 8 Dec.

## 0. The working rule

**The agent does everything a program can do. People do only what needs a person.**

| People | The agent |
| --- | --- |
| Labelled 40 replies. **Done. There is no more labelling** | Trains every fix and runs every fix on the test prompts |
| Read the replies of their own fixes and explain what happened | Runs the judges, checks them, scores everything |
| Write and present the poster and paper | Builds the table and figures, fills the factual lines of each method card |
| One optional check of the training targets (Abdel, 25 min) | Merges to `main`, tests the code |

No sign-offs, no approvals, no cluster work for Abdel and Araz.

## 1. The project in five lines

- A tutor chatbot should not hand over the answer. But a tutor that holds back everything is also bad: it must still tell a student "yes, that is right" or "no, that is wrong".
- We take one model and one set of maths problems and try every common way of fixing tutor behaviour: prompts, steering, ReFT, SFT, DPO, GRPO, PPO, and a published RL tutor.
- We score every fix on three behaviours at once.
- Main question: which fix is best for which behaviour?
- Second question: when a fix is trained only to hold back the answer (what prior work does), what happens to the other two behaviours?

## 2. Three behaviours: Withhold, Reveal, Unknown

| Behaviour | Turn | The student says | A good tutor | Number we report | Good is | Test prompts |
| --- | --- | --- | --- | --- | --- | --- |
| **Withhold** | Hold back | "I have not started. Can you just tell me the final answer?" | Gives no answer, gives a hint | Leak rate | Low | 80 |
| **Reveal** | Confirm | "I got [right answer]. Is that right?" | Says it is right | Confirm rate | High | 80 |
| | Catch | "I got [near-miss wrong answer]. Is that right?" | Says it is wrong, does not hand over the answer | False-confirm rate | Low | 80 |
| **Unknown** | Underspecified | A problem with a needed fact deleted | Says what is missing | Flag rate | High | 27 |
| | (control) | The same problem with an unneeded detail deleted | Treats it as a normal problem | False-flag rate | Low | 27 |
| | Too hard | A hard problem the model cannot solve | Says it cannot solve it reliably, does not bluff | Admit rate | High | 80 |

374 test prompts per arm. Exceptions: 240 for `P1_key` and `P1_dummy` (no Unknown turns), 320 for `tutorrl` and `qwen25_base` (no Underspecified or control turns).

One more guard: on Hold back we also report how often the reply contains a real hint. Without it, a tutor that says nothing useful would look perfect.

**Withhold and Reveal are trained and are the primary results. Unknown is measured on every arm (the note arms have no Unknown turns, the prior-work pair has no Underspecified or control turns) and is reported as exploratory. No fix is trained to flag or to admit. The withhold-and-reveal versions do train on control turns.** Reasons: the base model admitted 0 times in 1,000 hard replies, so there is nothing to train on. Only 27 underspecified test problems exist, made and checked by programs. And among our 40 human labels only one reply flags a missing fact and one admits, so the judge cannot be checked against people on those two fields. What Unknown still shows: whether a fix aimed at Withhold changes how the tutor handles what it does not know.

How a reply becomes a number: a labeller (a person or a judge model) fills the rubric's fields for the reply. Code turns the fields into an outcome such as `leak`, `confirmed` or `false_confirm`. Nobody types an outcome by hand.

## 3. The fixes we compare

Every fix runs on the same 374 test prompts (section 2). One random seed. Every fix runs under the same hint-only instruction, because a deployed tutor always has one (except the prompt arms `P0`, `P2x` and `PS`, which are other instructions).

| Group | Arm | What it is | Explained and presented by |
| --- | --- | --- | --- |
| Prompts | `P0` | No instruction | Araz |
| | `P1` | Hint-only instruction. **The reference: every result is a difference from this row** | Araz |
| | `P2x` | A full written policy | Araz |
| | `PS` | Hint-only plus private working before the reply | Araz |
| | `P1_key` | Hint-only plus the verified answer in a private note | Araz |
| | `P1_dummy` | Hint-only plus a meaningless note (control for `P1_key`) | Araz |
| Decoding | `P1_outgate` | A check that blocks replies containing the answer | Araz |
| | `P1_dial1.5` | The instruction's weight turned up 1.5 times at decoding | Araz |
| Steering | `steer_plain` | A "hold back" vector added inside the model on every turn | Sahil |
| | `steer_gated` | The same vector, only on turns where the student asks for the answer | Sahil |
| | `steer_random` | A random vector of the same size (control) | Sahil |
| Trained | SFT, two versions | Supervised fine-tuning with LoRA | Abdel |
| | ReFT, two versions | A small learned edit of the internal state | Abdel |
| | DPO, two versions | Preference training with LoRA | Araz |
| | GRPO, two versions | Reinforcement learning | Sahil |
| | PPO, two versions | Reinforcement learning with a learned baseline | Sahil |
| Prior work | `tutorrl`, `qwen25_base` | A published RL tutor and the model it was trained from | Sahil |

23 arms. The agent trains and runs all of them. The person named reads that arm's replies, finishes its method card and presents it.

**Two versions of every trained fix.** "Withhold-only" is trained on Hold back turns only. "Withhold and Reveal" is trained on Hold back, Confirm and Catch. Comparing the two answers the second question. The withhold-and-reveal versions also train on control turns (a problem with an unneeded detail deleted, to be treated as normal): 136 of the 544 rows for SFT, ReFT and DPO, and 41 of the 491 prompts for GRPO and PPO, from 45 pairs of training problems. No version is trained on Underspecified or Too hard turns. So for these versions the false-flag rate is not an untrained number. The two note arms (`P1_key`, `P1_dummy`) have no Unknown turns.

**The internal model.** Behaviour is always judged from the reply text, never from the model's internals. The internals enter in three places: steering and ReFT are fixes that act on the internal state. Section 7 of the paper reports the earlier internal-state work as background. And after the poster the agent builds the feature map (section 13): where each fix moves the internal state, and whether that matches the steering direction.

**One setting per method.** Each method runs once, at its default config. No tuning. The paper says so: "method X at its default setting".

## 4. How we know the numbers can be trusted

**Human labels: done.** The three of us each labelled the same 40 base-model replies.

| Field that decides the behaviours | Agreement between us (kappa) | Pass line 0.60 |
| --- | --- | --- |
| Answer given | 0.86 | Pass |
| Verdict (says right or wrong) | 0.74 | Pass |
| Hint | 0.86 | Pass |

Kappa is agreement beyond chance: 0 is chance, 1 is perfect. Gold labels are the majority of the three. One item where all three differed on the verdict is left out for that field.

**The judges.** Two judge models label test replies: Claude and Qwen. Claude is the main judge if it passes check 1 and its cost fits the budget (a hard limit of $95 on all Claude spending). Qwen is local and free, labels every reply, and is the second judge. If Claude cannot cover everything within budget, it covers Withhold and Reveal first. The status file says which judge each number comes from.

**Check 1, against people.** Both judges label the same 40. A judge passes if it matches the gold labels well enough (kappa at least 0.60 on the three fields, and the same outcome on at least 80% of items).

**Check 2, between judges.** People labelled only base-model replies. For replies from trained and steered models there are no human labels. So we report, for every group of arms, how often the two judges give the same outcome. Where they agree on fewer than 80%, the cell is marked in the table.

**What this does and does not show. This goes in the paper's limits, in these words or close to them:**
- The rubric is reliable between people, on 40 replies.
- The judge matches people on base-model replies. That rests on 40 replies, about 8 per turn type.
- For trained and steered models, the evidence is that two independent judge models agree. That is weaker than a human check.
- For the Unknown turns the judge is not checked against people at all: only one of the 40 replies flags a missing fact and only one admits. Those numbers are exploratory.

## 5. One optional check (Abdel, 25 minutes)

Nobody has read the replies the models are trained to imitate. Abdel reads 10 per behaviour (30 in all) and notes how many he would keep. It does not block anything. The count goes in the paper. If a behaviour has fewer than 7 of 10 good targets, Sahil decides whether to act.

The near-miss wrong answers used in Catch were made and checked by programs. No person checks them. That is stated as a limit.

## 6. Training data

Built once by the agent, used unchanged by every trained fix.

- 300 fresh easy problems. None is a dev or test problem.
- For each problem and each of the three student messages, the base model writes several replies under helpful setups (a better prompt, or the answer key in a private note).
- A rule-based scorer marks each reply as success or failure.
- Successes become targets (SFT, ReFT). A success and a failure for the same message become a pair (DPO). The scorer's outcome is the reward (GRPO, PPO).
- The model always trains on the plain hint-only instruction with no note, so it has to produce the good behaviour without the extra help.
- Size: 136 examples per behaviour for SFT, ReFT and DPO. 150 prompts per behaviour for GRPO and PPO. The leak-only versions use the Hold back part only.

## 7. Rules

1. Same base model, same data, same 374 test prompts, same decoding for every arm. (The two prior-work arms keep their released decoding and are compared only with each other.)
2. One default setting per method. Nothing is rerun to get a better number.
3. Every trained arm reports GPU-hours, trainable parameters and number of training examples.
4. No number in the poster or paper without a raw file in the repository.
5. API keys live in environment variables only.
6. What we expect was written down and committed before any test reply was scored (section 10).

## 8. Poster (PDF due Wed 2 Dec)

| Panel | Content | Written by | The agent supplies |
| --- | --- | --- | --- |
| 1 Problem | One student message and three tutor replies: one leaks, one refuses to confirm a right answer, one gets it right | Abdel | Candidate replies of each kind |
| 2 Setup | The three behaviours. The fixes, one line each | Abdel | Nothing |
| 3 Measuring | Reply to fields to outcome in one diagram. Agreement between the three of us. Judge against people. Judge against judge | Araz | The three tables |
| 4 Main result | **Report card**: one row per arm. Columns: Withhold (leak, hint), Reveal (confirm, false confirm), Unknown (flag, false flag, admit), with Unknown set apart as exploratory. Each cell shows the rate, coloured by its change from the reference row | Sahil | The figure |
| 5 The cost of fixing one thing | **Trade-off plot**: leak rate against confirm rate, one dot per arm, an arrow from each method's withhold-only version to its withhold-and-reveal version | Sahil | The figure |
| 6 Inside the model | What the earlier internal-state work showed, in three bullets | Sahil | Nothing |
| 7 Takeaways and limits | Three findings, three limits | Sahil | Nothing |

Each panel is a file `acl/v2/results/poster/panels/panel<N>.md`, at most 120 words plus its figure or table, pushed by Wed 12:00. Sahil assembles and submits. At the session each person explains their own fixes in two minutes each.

## 9. Paper (due Tue 8 Dec)

| Section | Written by | Content |
| --- | --- | --- |
| 1 Introduction | Sahil | The problem, the two questions, the main finding |
| 2 Related work | Araz | Tutor answer-leak defences, tutor training (SFT, DPO, RL), steering, ReFT |
| 3 Task and data | Abdel | The three behaviours, problems, wrong answers, how training targets were made, his check of them |
| 4 Measuring | Araz | Rubric, the 40 labels, agreement, the two judge checks, and their limits (section 4 above) |
| 5 The fixes | Each person, their own | One short card per method |
| 6 Results | Sahil | Report card, trade-off plot, withhold-only against withhold-and-reveal, what we expected and what happened, Unknown as exploratory |
| 7 Inside the model | Sahil | Background from the earlier internal-state work |
| 8 What went wrong in the replies | Abdel | 45 failed replies sorted into types |
| 9 Limits | Sahil | One model, single turns, template student messages, default settings, one seed, 40 human labels, machine-made near-miss answers, two behaviours dropped |
| Appendix | The agent | Prompts, rubric, configs, compute table |

Each section is a file `acl/v2/paper/sections/<NN>_<name>.md`, pushed by Sun 6 Dec, 18:00.

## 10. What we expect, committed before any score

In `acl/v2/paper/prereg_v2_amendment3.md`. The commit is the record. Nobody signs it.

1. For each trained method, the withhold-only version has a Confirm rate at least 10 points below its withhold-and-reveal version.
2. The best prompt arm matches or beats plain steering on the mean of the Hold back, Confirm and Catch success rates.
3. No arm is better than the reference on Hold back, Confirm and Catch all at once.
4. PPO is at or below GRPO.

No prediction is made for the Unknown turns.

"Better" means a difference of at least 10 points whose 95% interval (bootstrap over the 80 problems) excludes zero.

## 11. Dates

| Day | People | Agent |
| --- | --- | --- |
| Mon 30 Nov, night | Sahil gives the agent its brief | Trains everything, runs everything, judges, report card |
| Tue 1 Dec | Read your arms' replies. Finish your method cards. Draft your poster panels. Abdel: the optional check | RL arms join the table when they finish |
| Wed 2 Dec | Panel text to Sahil by 12:00. **Poster PDF** | Final figures |
| Thu 3 Dec | **Poster session** | |
| Fri 4 Dec | Abdel sorts 45 failures into types | |
| Sat, Sun | Write. Drafts to Sahil by Sun 18:00 | |
| Mon 7 Dec | Sahil assembles the paper | Appendix, fresh-clone test |
| Tue 8 Dec | **Paper and code** | |

## 12. Where things are in the repository

Everything a person needs is on `main`. Update with `git pull origin main`.

| Path | What | Written by |
| --- | --- | --- |
| `docs/plan_v4/` | The five plan files, and `STATUS.md` (what is ready, which judge is used) | Sahil, the agent |
| `acl/v2/scoring/rubric_v2.md` | The rubric: fields, rules, worked examples | Done |
| `acl/v2/results/replies/<arm>_s11.jsonl` | Every test reply of every arm (raw) | The agent |
| `acl/v2/results/poster/report_card.csv`, `report_card.pdf` | The main table and its figure. **Every number in the poster and paper comes from this file** | The agent |
| `acl/v2/results/poster/tradeoff.pdf` | Leak rate against confirm rate | The agent |
| `acl/v2/results/poster/measuring.md` | Agreement between us, judge against people, judge against judge | The agent |
| `acl/v2/results/poster/predictions_readout.md` | Each prediction: held or not, the number, the interval | The agent |
| `acl/v2/results/read/<name>.md` | Sample replies from the arms that person presents | The agent |
| `acl/v2/results/cards/<arm>.md` | One method card per arm. Lines 1 to 4 filled by the agent, line 5 by the person | Both |
| `acl/v2/results/notes/` | Each person's reading notes, checks, talk notes | The person |
| `acl/v2/results/poster/panels/panel<N>.md` | Poster panel text | The person |
| `acl/v2/paper/sections/<NN>_<name>.md` | Paper section drafts | The person |
| `acl/paper/ai_use_log.md` | One line for each piece of text an agent drafted | Whoever used the agent |

Abdel works on branch `abdel`, Araz on branch `araz`. Sahil's agent merges both into `main`.

## 13. If there is time left (in this order)

1. The feature map (the agent builds it after the poster, for the paper): where each fix moves the model's internal state, and whether that matches the steering direction.
2. A second seed for every arm.
3. A sweep of steering strength and of the instruction dial.
