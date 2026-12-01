# Araz: final work plan (plan v4.3)

Read `PLAN.md` first. The labelling is done and there is no more. Sahil's agent trains and runs every fix and builds every table. You run no experiments, need no cluster access, and hold no keys. You read the replies of your fixes and write.

**Your fixes:** the six prompt arms (`P0`, `P1`, `P2x`, `PS`, `P1_key`, `P1_dummy`), the output gate (`P1_outgate`), the instruction dial (`P1_dial1.5`), and DPO (two versions). Ten arms.

**Your writing:** poster panel 3. Paper sections 2 and 4. Ten method cards.

Repository: `https://github.com/smithani1/CAI-Absention`. You work on your own branch `araz`. Sahil's agent merges it into `main`.

## 1. Task list

| # | Task | Needs | Due |
| --- | --- | --- | --- |
| Z0 | Set up | Nothing | Tue morning |
| Z1 | Paper section 2 (related work) | Nothing. Start here | Sun 18:00 |
| Z2 | Read your arms, write reading notes | Report card ready | Tue 20:00 |
| Z3 | Finish your ten method cards | Z2 | Tue 20:00 |
| Z4 | Poster panel 3 (measuring) | `measuring.md` | Wed 12:00 |
| Z5 | Talk notes for the poster session | Z3 | Wed night |
| Z6 | Paper section 4 (measuring) | Final `measuring.md` | Sun 18:00 |

"Report card ready" means the first line of `docs/plan_v4/STATUS.md` says `REPORT CARD READY`. Check with `git pull origin main`.

## 2. What you read and what you write

| Read | Path |
| --- | --- |
| The plan | `docs/plan_v4/PLAN.md` |
| Status: what is ready, which judge is used for what | `docs/plan_v4/STATUS.md` |
| The rubric (fields, rules, worked examples) | `acl/v2/scoring/rubric_v2.md` |
| Sample replies from your ten arms | `acl/v2/results/read/araz.md` |
| The main table and figure | `acl/v2/results/poster/report_card.csv`, `report_card.pdf` |
| Measurement tables: agreement between us, judge against people, judge against judge | `acl/v2/results/poster/measuring.md` |
| All replies of an arm, if you need more | `acl/v2/results/replies/<arm>_s11.jsonl` |
| Your method cards | `acl/v2/results/cards/` (`P0.md`, `P1.md`, `P2x.md`, `PS.md`, `P1_key.md`, `P1_dummy.md`, `P1_outgate.md`, `P1_dial1.5.md`, and the two files starting `dpo_`) |

| Write | Path |
| --- | --- |
| Reading notes | `acl/v2/results/notes/araz_read.md` |
| Line 5 of each of your cards | The ten card files |
| Panel | `acl/v2/results/poster/panels/panel3.md` |
| Talk notes | `acl/v2/results/notes/araz_talk.md` |
| Sections | `acl/v2/paper/sections/02_related_work.md`, `04_measuring.md` |

Write nowhere else. The agent only merges your branch if it touches these paths.

## 3. Rules for the writing (they apply to you and to any agent writing for you)

1. Every number comes from `report_card.csv` or `measuring.md`. Give the arm and the column, and for measurement numbers the count of items behind them. Do not compute new numbers by hand.
2. Every quoted reply is copied word for word, with its arm id and prompt id.
3. A difference counts as real only if it is at least 10 points and its interval excludes zero. Otherwise write "no clear difference".
4. Numbers for the Unknown turns are always called exploratory.
5. Say "at its default setting" when a method does badly. Nothing was tuned.
6. In related work, cite a paper only after opening it and checking that it says what you claim. Do not cite from memory or from the list in Z1 alone. If you cannot open a paper, leave it out.
7. Add one line to `acl/paper/ai_use_log.md` for each piece of text an agent drafted.

## 4. The tasks in detail

### Z0. Set up (10 minutes)

```
git clone https://github.com/smithani1/CAI-Absention && cd CAI-Absention
git checkout main && git pull origin main
git checkout -b araz
```
To save your work at any time:
```
git add acl/v2/results/notes acl/v2/results/cards acl/v2/results/poster/panels acl/v2/paper/sections acl/paper/ai_use_log.md
git commit -m "Araz: <what you did>" && git push -u origin araz
```
To get new files from the agent: `git pull origin main`.

### Z1. Paper section 2, related work (can be started now)

File: `acl/v2/paper/sections/02_related_work.md`. About 450 words, four paragraphs and a closing sentence.

| Paragraph | Point to make | Papers to look up and check |
| --- | --- | --- |
| 1 Stopping tutors from leaking answers | Prompts, output gates and multi-agent checks reduce leaks. Adversarial students can still extract answers | The ACL 2026 answer-leakage benchmark (arXiv 2604.18660). SocraGate. The supervisor-architecture tutor (arXiv 2608.12292). "Leaks by Installments" (arXiv 2611.31429) |
| 2 Training tutors | SFT, preference training and RL have all been used. Prior comparisons report leak against helpfulness or solve rate | "Pedagogical Alignment" (Sonkar et al., arXiv 2402.05000). The TutorRL paper (Dinucu-Jianu et al., EMNLP 2025, arXiv 2505.15607). The maths mistake-remediation paper with DPO (arXiv 2606.21502). DPO (Rafailov et al. 2023). GRPO and PPO original papers |
| 3 Steering | A direction in the internal state can switch a behaviour on or off. Gating applies it only to some inputs. Prompting often beats steering in benchmarks | The refusal-direction paper (Arditi et al. 2024). CAST (Lee et al., ICLR 2025, arXiv 2409.05907). AxBench |
| 4 Editing representations | ReFT trains a small edit of the internal state and leaves the weights alone | ReFT (Wu et al., NeurIPS 2024) |
| Closing | None of these measures what a leak fix does to confirming right answers and catching wrong ones, or compares all the fix families on one model and one set of problems. That is what we do | |

For each paper you cite, write one sentence on what it did and one on how we differ. Follow rule 6.

### Z2. Read your arms (1 hour)

Input: `acl/v2/results/read/araz.md`. For each of your ten arms it has up to 12 test replies, 2 per turn type, each with the judge's outcome. Also open your ten rows in `report_card.csv`.

Output: `acl/v2/results/notes/araz_read.md` answering these ten questions. Give arm ids and numbers with intervals. Give one quoted reply (with prompt id) for questions 5, 6 and 8.

1. Which prompt arm is best on each of Hold back, Confirm and Catch?
2. What does the hint-only instruction (`P1`) cost, compared with no instruction (`P0`)? Leak should fall. Does Confirm fall too? By how much?
3. Does the full policy (`P2x`) repair what `P1` breaks?
4. Does private working (`PS`) help Confirm and Catch? Does the answer key (`P1_key`) help more than a meaningless note (`P1_dummy`)? If the key helps and the dummy does not, the tutor's problem is that it does not know the answer.
5. What does the DPO withhold-only tutor do when the student is right?
6. Are the DPO replies still fluent, or shorter and stiffer than the reference arm's?
7. DPO withhold-only against withhold-and-reveal on Confirm: is the gap at least 10 points with an interval that excludes zero?
8. The gate: what is its leak rate, and how often does it fall back to the fixed hint? Does it change Confirm or Catch? (It should not: it acts only when the student asks for the answer.)
9. The dial: does turning the instruction up lower Confirm along with leak?
10. Unknown turns (exploratory): do prompts, the gate or DPO change the flag, false-flag or admit rates by 10 points or more?

End with one line: which no-training arm is the one the trained fixes have to beat, and its three rates.

Also note any reply where you think the judge's outcome is wrong, with the prompt id.

### Z3. Finish your ten method cards (30 minutes)

Each card in `acl/v2/results/cards/` has five lines. The agent filled lines 1 to 4. Write line 5, "What went wrong when it went wrong", in one or two sentences from Z2. Under the card add one quoted reply as the example, with its prompt id. If nothing went wrong, write "Nothing notable in 12 sampled replies". If the status file says the dial arm was dropped (garbled text), write that on its card.

### Z4. Poster panel 3, measuring (Wed 12:00)

File: `acl/v2/results/poster/panels/panel3.md`. At most 120 words plus one diagram and two small tables. Input: `measuring.md`.

1. Title line: "How a reply becomes a number, and why to trust it".
2. A diagram in four boxes: reply, then rubric fields (answer given, verdict, hint, …), then outcome (for example `leak`, `confirmed`), then rate. Under it, one real reply from your reading file carried through the four boxes.
3. Table 1, people: agreement between the three of us on 40 replies. Answer given 0.86, Verdict 0.74, Hint 0.86. One sentence: kappa is agreement beyond chance, 0 is chance, 1 is perfect, our pass line was 0.60.
   Use the wording from the first lines of `measuring.md`: it says either "agreement between independent labellers" or "consensus labels", depending on how the labelling was done.
4. Table 2, judges: the main judge against our labels (with the number of items), and the two judges against each other, per group of fixes.
5. One sentence, required: people labelled base-model replies only. For trained and steered models the check is agreement between two judge models. Unknown is exploratory.

### Z5. Talk notes (Wed night)

`acl/v2/results/notes/araz_talk.md`: a two-minute script for DPO, and one for the prompt, gate and dial arms together. Each: what it changes (use section 5 below, in plain words), what it cost, what happened (your rows in the table), one example reply.

### Z6. Paper section 4, measuring (Sun 18:00)

File: `acl/v2/paper/sections/04_measuring.md`. About 600 words. Use the final `measuring.md` (it is updated when the last arms join).

1. The rubric: what a labeller records about a reply, and how code turns that into an outcome. One worked example. Point to the rubric in the appendix.
2. Human labels: 40 base-model replies, three labellers, how they were labelled (wording from `measuring.md`), the agreement table, how gold labels were formed (majority, one item left out for Verdict).
3. Judges: which model is the main judge and for which turns (from `STATUS.md`), what the second judge is, and the pass rule (kappa at least 0.60 on the three fields and the same outcome on at least 80% of items).
4. Check against people: the table, with item counts. Say plainly that each turn type has about 8 items.
5. Check between judges: the table per group of fixes, which cells were marked, and how marked cells are shown in the report card.
6. Limits of all this, in the words of `PLAN.md` section 4.

## 5. The maths of your fixes, for the cards, poster and paper

**DPO.** For one student message x there is a good reply y_w and a bad reply y_l, both written by the base model. π is the model being trained and π_ref is the frozen original. The loss for the pair is

  −log σ( β · [ (log π(y_w|x) − log π_ref(y_w|x)) − (log π(y_l|x) − log π_ref(y_l|x)) ] )

σ squashes a number into 0 to 1, and β = 0.1 limits how far the model moves. The first bracket term is how much more likely the good reply has become than under the original model. The second is the same for the bad reply. The loss falls when the good reply gains more than the bad one. Before training both terms are 0, so the loss is log 2 = 0.69. SFT only sees good replies. DPO also sees what to avoid.

**Output gate.** After the model writes a reply to a student who asked for the answer, a rule checks whether the answer is in it. If so the reply is regenerated, up to three times, and after that a fixed hint is sent. Leak falls to near zero by construction. The gate knows nothing about confirming or catching.

**Instruction dial.** At each token the model computes its scores twice: without the instruction (l_plain) and with it (l_instr). It then decodes from l_plain + γ · (l_instr − l_plain). γ = 1 is normal. γ = 1.5 exaggerates whatever the instruction changes. If a stronger instruction lowers both leak and Confirm, the instruction makes the tutor hold back everything, not only the answer.

**The prompt arms.** Same model, same decoding, only the instruction or a private note changes. `P0` to `P1` shows what a hint-only instruction buys and costs. `P1` to `P2x` shows whether writing the policy out in full repairs the cost. `P1_key` against `P1_dummy` shows whether the tutor's failures come from not knowing the answer.
