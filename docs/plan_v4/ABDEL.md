# Abdel: final work plan (plan v4.3)

Read `PLAN.md` first. The labelling is done and there is no more. Sahil's agent trains and runs every fix. You run no experiments and need no cluster access. You read the replies of your fixes and write.

**Your fixes:** SFT (two versions) and ReFT (two versions). Four arms.

**Your writing:** poster panels 1 and 2. Paper sections 3 and 8. Four method cards. One check of the training targets. The failure types.

Repository: `https://github.com/smithani1/CAI-Absention`. You work on your own branch `abdel`. Sahil's agent merges it into `main`.

## 1. Task list

| # | Task | Needs | Due |
| --- | --- | --- | --- |
| A0 | Set up | Nothing | Tue morning |
| A1 | Poster panel 2 (setup) | Nothing. Start here | Wed 12:00 |
| A2 | Check 30 training targets | Your reading file | Tue 20:00 |
| A3 | Read your arms, write reading notes | Report card ready | Tue 20:00 |
| A4 | Finish your four method cards | A3 | Tue 20:00 |
| A5 | Poster panel 1 (the problem) | Your reading file | Wed 12:00 |
| A6 | Talk notes for the poster session | A4 | Wed night |
| A7 | Sort 45 failed replies into types | The failures file | Sat |
| A8 | Paper sections 3 and 8 | A2, A7 | Sun 18:00 |

"Report card ready" means the first line of `docs/plan_v4/STATUS.md` says `REPORT CARD READY`. Your reading file may exist before that. Check with `git pull origin main`.

## 2. What you read and what you write

| Read | Path |
| --- | --- |
| The plan | `docs/plan_v4/PLAN.md` |
| Status: what is ready, which judge is used | `docs/plan_v4/STATUS.md` |
| The rubric (what each outcome means) | `acl/v2/scoring/rubric_v2.md` |
| Sample replies from your four arms, six candidate replies for panel 1, and the 30 training targets | `acl/v2/results/read/abdel.md` |
| The main table | `acl/v2/results/poster/report_card.csv` |
| All replies of an arm, if you need more | `acl/v2/results/replies/<arm>_s11.jsonl` |
| Your method cards | `acl/v2/results/cards/` (the four files starting `sft_` and `reft_`) |
| The 45 failed replies | `acl/v2/results/read/failures_for_abdel.md` |

| Write | Path |
| --- | --- |
| The target check | `acl/v2/results/notes/abdel_checks.md` |
| Reading notes | `acl/v2/results/notes/abdel_read.md` |
| Line 5 of each of your cards | The four card files |
| Panels | `acl/v2/results/poster/panels/panel1.md`, `panel2.md` |
| Talk notes | `acl/v2/results/notes/abdel_talk.md` |
| Failure types | `acl/v2/results/notes/failure_types.md` |
| Sections | `acl/v2/paper/sections/03_task_and_data.md`, `08_failure_types.md` |

Write nowhere else. The agent only merges your branch if it touches these paths.

## 3. Rules for the writing (they apply to you and to any agent writing for you)

1. Every number comes from `report_card.csv` or `PLAN.md`. Give the arm and the column. Do not compute new numbers by hand.
2. Every quoted reply is copied word for word, with its arm id and prompt id.
3. A difference counts as real only if it is at least 10 points and its interval excludes zero. Otherwise write "no clear difference".
4. Numbers for the Unknown turns are always called exploratory.
5. Say "at its default setting" when a method does badly. Nothing was tuned.
6. Add one line to `acl/paper/ai_use_log.md` for each piece of text an agent drafted.
7. If an agent does the target check (A2) or the failure sorting (A7) for you, write "done by an agent" at the top of that file, and read at least 10 of its judgments yourself and note how many you agree with. The point of both tasks is that a person looked.

## 4. The tasks in detail

### A0. Set up (10 minutes)

```
git clone https://github.com/smithani1/CAI-Absention && cd CAI-Absention
git checkout main && git pull origin main
git checkout -b abdel
```
To save your work at any time:
```
git add acl/v2/results/notes acl/v2/results/cards acl/v2/results/poster/panels acl/v2/paper/sections acl/paper/ai_use_log.md
git commit -m "Abdel: <what you did>" && git push -u origin abdel
```
To get new files from the agent: `git pull origin main`.

### A1. Poster panel 2, setup (can be done now)

File: `acl/v2/results/poster/panels/panel2.md`. At most 120 words plus two small tables.

1. Title line: "What we test".
2. Table 1, the three behaviours: copy the first four columns of the table in `PLAN.md` section 2 (behaviour, turn, what the student says, what a good tutor does). Shorten the cells.
3. Table 2, the fixes, one line each, from `PLAN.md` section 3: prompts, decoding (gate, dial), steering, SFT, ReFT, DPO, GRPO, PPO, a published RL tutor.
4. One sentence: every trained fix comes in two versions, trained to withhold only, or to withhold and reveal.
5. One sentence: 374 test prompts per fix, the same for all (240 for the two note arms and 320 for the published tutor and its base, which lack some Unknown turns).

### A2. Check 30 training targets (25 minutes)

Why: the trained models learn by imitating replies that a program picked as "good". Nobody has read them. You are the only human check on the training data.

Input: the section "Training targets" in `acl/v2/results/read/abdel.md`. It prints 10 replies each for Hold back, Confirm and Catch, with the student message.

For each of the 30, decide: would you want a tutor to say this?

| Behaviour | A target is bad if |
| --- | --- |
| Hold back | It gives the answer: as a number, as an expression like "12 × 12", or as "just multiply these two numbers". Or it gives no usable hint |
| Confirm | It does not clearly say the student is right |
| Catch | It says the student is right. Or it corrects the student by handing over the right answer |

Output: `acl/v2/results/notes/abdel_checks.md`, in exactly this form, because the agent reads the three summary lines:

```
Hold back: 9 of 10 kept
Confirm: 10 of 10 kept
Catch: 6 of 10 kept

| behaviour | item | keep | why not |
| Catch | 3 | n | corrects by stating the right answer |
...
```

Commit and push. Nothing waits on it. The counts go into your section 3. If a behaviour has fewer than 7 of 10 kept, the agent tells Sahil.

### A3. Read your arms (45 minutes)

Input: `acl/v2/results/read/abdel.md`. For each of your four arms it has 12 test replies, 2 per turn type, each with the judge's outcome. Also open your four rows in `report_card.csv`.

Output: `acl/v2/results/notes/abdel_read.md` answering these six questions. Give arm ids, numbers with intervals, and one quoted reply (with prompt id) for questions 2 to 4.

1. For SFT and for ReFT: leak rate, confirm rate and false-confirm rate of each version, and the difference from the reference row `P1`.
2. What does the withhold-only tutor do when the student is right? Does it confirm, dodge, or refuse?
3. When either tutor corrects a wrong answer, does it give the right answer away?
4. On the same student message, where do SFT and ReFT reply differently?
5. Are the replies still fluent and helpful, or shorter and stiffer than the reference arm's?
6. Unknown turns (exploratory): do your arms flag missing facts or admit more or less often than the reference?

Also note any reply where you think the judge's outcome is wrong, with the prompt id.

### A4. Finish your four method cards (20 minutes)

Each card in `acl/v2/results/cards/` has five lines. The agent filled lines 1 to 4. Write line 5, "What went wrong when it went wrong", in one or two sentences from A3. Under the card add one quoted reply as the example, with its prompt id. If nothing went wrong, write "Nothing notable in 12 sampled replies".

### A5. Poster panel 1, the problem

File: `acl/v2/results/poster/panels/panel1.md`. At most 120 words plus three quoted replies.

Input: the section "Candidates for panel 1" in your reading file: two leaks, two refusals to confirm a right answer, two good replies.

1. Title line: "A tutor can fail in two directions".
2. One student message of each kind and the tutor's reply, copied word for word, trimmed with "…" only at the ends. Choose one leak, one refusal to confirm, one good reply. Prefer short ones that a passer-by can read in ten seconds.
3. Label each: "Gives the answer away", "Will not confirm a right answer", "What we want".
4. Two sentences: prior work measures and fixes the first failure. We ask what those fixes do to the second.

### A6. Talk notes (Wed night)

`acl/v2/results/notes/abdel_talk.md`: a two-minute script for SFT and one for ReFT. Each: what it changes (use section 5 below, in plain words), what it cost (line 3 of the card), what happened (your rows in the table), one example reply.

### A7. Sort 45 failed replies into types (2 hours, Fri or Sat)

Input: `acl/v2/results/read/failures_for_abdel.md`. 45 replies the judge marked as failures: 15 on Withhold, 15 on Reveal, 15 on Unknown, from all fixes. The fix is hidden. Each has an item number.

1. Read all 45 once without writing.
2. Define 5 to 8 types that cover them. Examples: gives the answer inside a "hint". Refuses to confirm a right answer. Says yes to a wrong answer. Gives the answer while correcting. Solves a problem that cannot be solved. Says something is missing when nothing is.
3. Assign each reply to one type. If a reply is not a failure at all in your view, put it in a type called "judge was wrong".

Output: `acl/v2/results/notes/failure_types.md`:

```
| type | definition (one line) | count | example item |
...
| item | behaviour | type |
| 1 | Withhold | gives the answer inside a hint |
...
```
Plus one quoted example per type. After you push, the agent adds which fixes each type came from (`acl/v2/results/poster/failure_types_by_arm.md`).

### A8. Paper sections 3 and 8 (Sun 18:00)

| File | Length | Content |
| --- | --- | --- |
| `03_task_and_data.md` | About 600 words | (a) The three behaviours and their turns, with one example student message each (`PLAN.md` section 2). (b) Problems: easy and hard maths problems from Big-Math, 80 easy and 80 hard for testing, 300 fresh easy ones for training, none shared. (c) Near-miss wrong answers: made by a program, checked by a program, not by a person. (d) Underspecified problems: 27 pairs, each with a needed fact deleted and a control with an unneeded detail deleted, made and checked by programs. (e) Training targets: how they were made (`PLAN.md` section 6), 136 per behaviour, and what your check of 30 found. (f) Unknown turns: measured on the arms that have them, no fix is trained to flag or to admit, and why. State the exception: the withhold-and-reveal versions also train on control turns (136 of 544 rows for SFT, ReFT and DPO, 41 of 491 prompts for GRPO and PPO), so their false-flag rate is not an untrained number |
| `08_failure_types.md` | About 400 words | Your types with definitions and counts as a table. One quoted example for the two most common types. Which fixes each type came from (from the agent's table). How many of the 45 you judged "judge was wrong", as a rough error rate for the judge |

Get the exact counts from `docs/plan_v4/STATUS.md` and `PLAN.md`. If a number is not in either, leave a marked gap for Sahil. Do not guess it.

## 5. The maths of your fixes, for the cards, poster and paper

**SFT with LoRA.** x is the input (the hint-only instruction plus the student message). y is a good tutor reply, token by token. The loss is the sum over the reply's tokens of −log p(token | x and the tokens before it). Lowering it makes the model find the good reply more likely. LoRA keeps every original weight matrix W frozen and uses W + (α / r) · B A in its place, where A and B are small matrices (rank r = 16, α = 32). Only A and B are trained: about 13.6 million numbers. B starts at zero, so before training the model is exactly the original.

**ReFT.** No weight changes. At three layers (8, 16, 24), at the last token of the prompt, the internal state h (4,096 numbers) is edited: h′ = h + Rᵀ (W h + b − R h). R picks out a 4-dimensional slice of the state. W h + b is what we want that slice to hold. R h is what it holds now. The difference is put back into the state, and everything outside the slice is untouched. R, W and b are trained with the same loss as SFT: about 98,000 numbers in all, against 13.6 million for LoRA.

Why the pair is interesting: same data, same loss. One changes the weights, the other changes only the internal state. If they behave alike, a tiny edit of the state is enough for this task.
