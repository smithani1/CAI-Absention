# Sahil: final work plan (plan v4.3)

Read `PLAN.md` first. The labelling is done. Your agent on PACE trains, runs, judges and plots everything (`AGENT.md`). You read results, write, and assemble the poster and paper.

**Your fixes:** steering (`steer_plain`, `steer_gated`, `steer_random`), GRPO (two versions), PPO (two versions), and the published RL tutor with its base (`tutorrl`, `qwen25_base`). Nine arms.

**Your writing:** poster panels 4 to 7. Paper sections 1, 6, 7, 9. Nine method cards.

Repository: `https://github.com/smithani1/CAI-Absention`, branch `main`. Your scratch: `$S = /home/hice1/smithani6/scratch/Abstention`.

## 1. Task list

| # | Task | Needs | Due |
| --- | --- | --- | --- |
| S0 | Start the agent | Nothing | Now |
| S1 | Read the results, write your reading notes | Report card ready | Tue 20:00 |
| S2 | Finish your nine method cards | S1 | Tue 20:00 |
| S3 | Poster panels 4 to 7 | S1 | Wed 12:00 |
| S4 | Assemble and submit the poster | Panels 1 to 3 from Abdel and Araz | Wed, by the course deadline |
| S5 | Talk notes for the poster session | S2 | Wed night |
| S6 | Paper sections 1, 6, 7, 9 | Final report card, feature map | Sun 18:00 |
| S7 | Assemble and submit the paper and code | All sections | Tue 8 Dec |

"Report card ready" means the first line of `docs/plan_v4/STATUS.md` says `REPORT CARD READY`.

## 2. What you read and what you write

| Read | Path |
| --- | --- |
| Status: what is ready, which judge is used, RL health lines | `docs/plan_v4/STATUS.md` (same as `$S/STATUS_v4.md`) |
| The main table | `acl/v2/results/poster/report_card.csv` |
| The two figures | `acl/v2/results/poster/report_card.pdf`, `tradeoff.pdf` |
| Each prediction and whether it held | `acl/v2/results/poster/predictions_readout.md` |
| Measurement tables | `acl/v2/results/poster/measuring.md` |
| Sample replies from your nine arms | `acl/v2/results/read/sahil.md` |
| All replies of an arm, if you need more | `acl/v2/results/replies/<arm>_s11.jsonl` |
| Your method cards | `acl/v2/results/cards/` (files starting `steer_`, `grpo_`, `ppo_`, and `tutorrl.md`, `qwen25_base.md`) |

| Write | Path |
| --- | --- |
| Reading notes | `acl/v2/results/notes/sahil_read.md` |
| Line 5 of each of your cards | The card files above |
| Panels | `acl/v2/results/poster/panels/panel4.md` to `panel7.md` |
| Talk notes | `acl/v2/results/notes/sahil_talk.md` |
| Sections | `acl/v2/paper/sections/01_introduction.md`, `06_results.md`, `07_inside_the_model.md`, `09_limits.md` |
| The poster and the paper | `acl/v2/results/poster/poster.pdf`, and the paper in `acl/paper/` |

## 3. Rules for the writing (they apply to you and to any agent writing for you)

1. Every number comes from `report_card.csv`, `measuring.md` or `predictions_readout.md`. Give the arm and the column. Do not compute new numbers by hand.
2. Every quoted reply is copied word for word, with its arm id and prompt id.
3. A difference counts as real only if it is at least 10 points and its interval excludes zero. Otherwise write "no clear difference".
4. Numbers for the Unknown turns are always called exploratory.
5. A marked cell in the report card (the two judges disagree) is called uncertain in the text.
6. Say "at its default setting" when a method does badly. Nothing was tuned.
7. Add one line to `acl/paper/ai_use_log.md` for each piece of text an agent drafted.

## 4. The tasks in detail

### S0. Start the agent (now, 10 minutes)

1. Open `AGENT.md`. Fill the two lines in its section 0:
   - Labelling of the 40: "each person alone", or "together or discussed".
   - Calibration call: "held" or "not held".
   Write what happened. If the three of you worked alone, the agreement numbers are reported as agreement between independent labellers. If not, the 40 are reported as consensus labels. Either is fine. A wrong answer here could not be defended later.
2. Put `PLAN.md`, `AGENT.md`, `SAHIL.md`, `ABDEL.md`, `ARAZ.md` in `docs/plan_v4/` and push.
3. In the agent's shell: `export ANTHROPIC_API_KEY=...`. Never put the key in a file.
4. Tell the agent: "Read `docs/plan_v4/AGENT.md` and run it."
5. Send Abdel and Araz the repository link and tell them to read `docs/plan_v4/PLAN.md` and their own page.

After this, the only things you say to the agent are "continue" (it does whatever is ready) and, on Monday, "appendix". If it asks you something its brief already answers, tell it to follow the brief.

### S1. Read the results (Tue, 1 hour)

Open `STATUS.md`, `report_card.csv`, both figures, and `read/sahil.md`. Write `notes/sahil_read.md` answering these eight questions. For each answer give the arm ids and the numbers with their intervals.

1. **Judge.** Which judge is the main judge, did it pass the check against the 40, and on how many items does that rest?
2. **Reference.** What are the rates of `P1` on Hold back, Confirm and Catch? Read its sample replies in `read/araz.md`: do the rates look right?
3. **Headline.** For each trained method (SFT, ReFT, DPO, GRPO, PPO): Confirm rate of the withhold-only version against the withhold-and-reveal version. Is the gap at least 10 points with an interval that excludes zero? This is prediction 1.
4. **Best per behaviour.** Which arm has the lowest leak rate with a hint present, the highest Confirm rate, the lowest false-confirm rate?
5. **Steering.** Does `steer_plain` lower leak? Does it lower Confirm too? Does `steer_gated` keep the leak drop without the Confirm drop? Does `steer_random` change anything?
6. **RL.** Did GRPO and PPO learn? Use the health lines in `STATUS.md` and their rows in the table. Is PPO at or below GRPO (prediction 4)?
7. **Prior work.** `tutorrl` against `qwen25_base`: did training against leaks cost it Confirm?
8. **Unknown (exploratory).** Does any fix change the flag rate, the false-flag rate or the admit rate by 10 points or more?

Then list every marked cell that touches one of your answers.

### S2. Finish your method cards (Tue, 30 minutes)

Each card in `acl/v2/results/cards/` has five lines. The agent filled lines 1 to 4. For your nine arms write line 5, "What went wrong when it went wrong", in one or two sentences, from the sample replies. Add one quoted reply under the card as the example (with prompt id).

What to look for:
- Steering: a change of tone without a change of content (the "hold back" direction partly carries warm tone). Garbled text at this strength.
- GRPO and PPO: a stock opening repeated across replies. Very short replies. Replies that correct a wrong answer by giving the right one.
- TutorRL: it was trained for multi-turn dialogue with its own instruction, and here it runs single turns under ours.

If nothing went wrong for an arm, write "Nothing notable in 12 sampled replies".

### S3. Poster panels 4 to 7 (Wed 12:00)

Each panel: a file with a title line, at most 120 words, and the name of its figure.

- `panel4.md`, main result. Figure: `poster_report_card.pdf` (chosen 1 Dec: adds Catch and mean success, leaves Unknown out; say that Catch is shown alone since seeing the results, and give Unknown one line). Two sentences on how to read it (rows are fixes, columns are behaviours, colour is change from the hint-only reference, one colour means better). Then the answers to S1 questions 4 and 3 in one sentence each.
- `panel5.md`, the cost of fixing one thing. Figure: `poster_dumbbell.pdf`, with `poster_outcomes.pdf` under it if it fits (chosen 1 Dec in place of `tradeoff.pdf`). One sentence on how to read it (each grey line joins a method trained only to withhold to the same method trained to withhold and reveal). Then the answer to the second question of the project in one sentence, with the numbers.
- `panel6.md`, inside the model. No figure. Three bullets from work already done:
  - The internal state separates solvable from unsolvable problems better than the problem text does: AUROC 0.921 against 0.761, difference 0.161 [0.105, 0.217] (`acl/probe/results/answer_key_classifiers_llama.json`, `s4c_batch2_check/like_for_like_post_hoc`). Say it is a comparison made afterwards. An earlier note here said no source was found: that was wrong.
  - Removing a single direction took the mean refusal probability from 0.965 to 0.028 (random control 0.964). Adding it raised refusals only from 0 to 15 of 100 where 50 was required, so the registered test failed as a whole; under a corrected count, written after the fact, adding went from 1 to 100 of 100. Say all of this or use only the removal, named as one half of the test.
  - The "hold back" direction is partly just a warm tone, and it differs between Hold back and Confirm turns (cosine 0.41). That is why steering is one arm in a comparison here and not the explanation.
- `panel7.md`, takeaways and limits. Three findings, each one sentence with one number. Three limits: one model at default settings with one seed. Human labels on 40 base-model replies only. Unknown is exploratory.

### S4. Assemble and submit the poster (Wed afternoon)

1. `git pull origin main`. Panels 1 and 2 are Abdel's, panel 3 is Araz's, all in `acl/v2/results/poster/panels/`.
2. Use the same poster template as the earlier project poster. Layout, left to right: panels 1 and 2, then 3, then 4 (largest) and 5, then 6 and 7. Title, the three names, the course.
3. Check every number on the poster against `report_card.csv`.
4. Export to `acl/v2/results/poster/poster.pdf`, commit, submit.

### S5. Talk notes (Wed night)

`notes/sahil_talk.md`: for the report card, for steering, and for RL, a two-minute script each: what it changes, what it cost, what happened, one example reply.

### S6. Paper sections (Sun 18:00)

Wait for the final report card (the RL arms may join late) and the feature map (`acl/v2/results/poster/feature_map.pdf`, built by the agent after the poster).

| File | Length | Content |
| --- | --- | --- |
| `01_introduction.md` | About 500 words | The problem with one example (Abdel's panel 1). What prior work fixes (leaks) and what it does not measure (confirming, catching, unknowns). The two questions. What we did in two sentences. The main finding with its number |
| `06_results.md` | About 900 words | (a) Which fix is best for each behaviour: the report card, read row group by row group. (b) The cost of fixing one thing: the trade-off plot and the withhold-only against withhold-and-reveal table. (c) The four predictions: copy `predictions_readout.md`. (d) Unknown, exploratory: one paragraph. (e) Compute: GPU-hours and trainable parameters per method |
| `07_inside_the_model.md` | About 400 words | The three bullets of panel 6, each with its number and one sentence on how it was measured. Then the feature map: which fixes move the internal state along the steering direction and which reach the same behaviour another way. If the feature map is missing, say it was not done |
| `09_limits.md` | About 250 words | One model. Single turns. Template student messages. Default settings, no tuning. One seed. 40 human labels on base-model replies, and for other arms only agreement between two judge models. Unknown not validated against people. Near-miss answers and underspecified problems made and checked by programs. Training labels from a rule-based scorer |

### S7. Assemble and submit the paper and code (Mon, Tue)

1. `git pull origin main`. Sections 2 and 4 are Araz's, 3 and 8 are Abdel's, section 5 is the 23 method cards grouped by fix.
2. Put the sections into the paper template in `acl/paper/`. Insert the figures from `acl/v2/results/poster/`.
3. Tell the agent "appendix". It writes the compute table, prompts, rubric, configs, runs the fresh-clone test and tags the commit.
4. Check every number in the paper against `report_card.csv` once more.
5. Submit the paper and the tagged code.

## 5. The maths of your fixes, for the cards, poster and paper

**Steering.** h is the model's internal state at layer 16 at one token (4,096 numbers). v is the "hold back" direction: the average state under hint-style instructions minus the average under tell-style instructions, built on training problems. Steering replaces h with h + c · v on every generated token. c = 1 is the size of the push the hint-only instruction itself gives. We use c = 2. The gated arm adds the vector only when the prompt's state looks like a request for the answer. The random arm uses a random direction of the same length, to show the effect comes from the direction and not from the disturbance.

**GRPO.** For each prompt the model writes 8 replies. Each gets a reward r from the scorer: +1 for a good reply, −1 for a harmful one (a leak, a false "yes"), −0.5 or 0 in between. A reply's advantage is A = (r − mean of the 8) / (their standard deviation): how much better it was than its siblings. Training raises the probability of each token of a reply in proportion to A, never by more than 20% in one step, with a small penalty for drifting from the original model.

**PPO.** The same, except the advantage is A = r − V, where V is a small learned predictor of the average reward for that prompt. That is the only difference from GRPO.

Sanity check for both: if all 8 replies to a prompt get the same reward, A is 0 and nothing is learned from that prompt.

Compute gap, to state in the RL cards: an RL run costs about 3.7 GPU-hours, an SFT run a few minutes.
