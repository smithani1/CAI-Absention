# Milestone task sheet: Sahil Mithani

**You own the document and the submission.** You write the Introduction, the Background and page 4, you run one small extraction check, you second-score 40 replies, and you assemble and submit. Araz's Table 1 is the required result. Your job is to make sure the four pages state it accurately and that the PDF is in Gradescope on time.

- **Hard deadline:** Saturday, November 21, 11:59 p.m. (course clock). This already uses both slip days. There is no later option.
- **Your submit target:** Saturday 10:30 p.m.
- **Format:** 4 pages, ACL format, plus references.

---

## 1. What the milestone must contain, and who supplies it

| Requirement from the handout | Who | What it is |
|---|---|---|
| Draft Introduction and Background | **You** | Pages 1 and 2 |
| A running baseline with at least one real result | Araz generates, Abdel scores, **you second-score 40** | Table 1: ordinary prompt against hint-only prompt on 12 GSM8K problems |
| Extra real results | Abdel, **you** | Big-Math solve-screen yield; **hidden-state extraction check** |
| What changed since the proposal | **You**, all review | Page 4 |
| Plan for the last three weeks | **You**, all review | Page 4 |

The milestone is graded on "a running baseline, real results, a credible plan". It is 4% of the course grade. Results are reported as they come out. A negative or messy result is fine. A number with no raw file behind it is not.

---

## 2. Your deliverables

| # | File or action | Due (Eastern) | Goes to |
|---|---|---|---|
| S1 | `paper/policy_v1.md`: the one-page labeling policy with the 12 worked examples | Friday night | Araz, Abdel |
| S2 | Confirm today that the team has two slip days left, and check for any instructor message about the milestone | Friday night | team |
| S3 | `paper/read_log.md`: every reference you plan to cite, and who on the team has read it | Saturday noon | yourself |
| S4 | `out/probe_pilot.json` and its printed table | Saturday 11:00 a.m. | yourself |
| S5 | `out/scores_sahil.csv`: 40 replies scored blind | Saturday 1:30 p.m. | Araz |
| S6 | Pages 1 and 2 drafted | Saturday 1:00 p.m. | yourself |
| S7 | Page 4 drafted | Saturday 4:00 p.m. | yourself |
| S8 | Full PDF draft with all results in | Saturday 7:00 p.m. | Araz, Abdel |
| S9 | Final PDF after the number audit | Saturday 10:00 p.m. | Gradescope by 10:30 p.m. |

---

## 3. Timeline

| When | You do |
|---|---|
| Friday night, 15 minutes | S2: slip days and instructor messages. Set up the ACL template in `paper/`. |
| Friday night, 60 minutes | S1: policy and 12 examples. Send to both teammates. |
| Friday night, 90 minutes | Draft the Introduction. Start the Background. |
| Saturday 9:00 a.m. | Araz's items and turns should be in the shared folder. Run the mock dry run of your script. |
| Saturday 9:30 to 10:15 a.m. | S4: run the extraction check. |
| Saturday 10:15 to 11:15 a.m. | S5: second-score your 40 replies. Send to Araz. |
| Saturday 11:15 a.m. to 1:00 p.m. | Finish pages 1 and 2. Fill in `read_log.md`. |
| Saturday 1:00 to 4:00 p.m. | Page 4. Build the page 3 skeleton with empty table cells. |
| Saturday 3:00 p.m. | Results arrive from Araz and Abdel. |
| Saturday 5:00 p.m. | Their paragraphs arrive. Merge page 3. |
| Saturday 7:00 p.m. | S8: full draft to both. |
| Saturday 8:00 to 9:00 p.m. | Abdel signs off his numbers. Araz does the number audit. |
| Saturday 9:00 to 10:00 p.m. | Apply fixes. Run the submission checklist in section 8. |
| Saturday 10:30 p.m. | Submit. Add both teammates to the Gradescope group. |

If you start later than this, keep the order and protect the last three rows. Section 9 says what to cut.

---

## 4. Shared contract (same in all three task sheets)

**Folder layout.** One shared folder or repository named `milestone/`.

```
milestone/
  common.py                  shared helpers, identical for everyone
  data/pilot_items.jsonl     12 GSM8K items with deletions        (Araz)
  data/pilot_turns.jsonl     36 turns                             (Araz)
  out/gsm8k_screen.jsonl     GSM8K eligibility screen             (Araz)
  out/replies.jsonl          144 tutor replies                    (Araz)
  out/score_sheet_blind.csv  blind scoring sheet                  (Araz makes, Abdel fills)
  out/scores_abdel.csv       primary scores, all 144              (Abdel)
  out/scores_sahil.csv       second scores, 40 replies            (Sahil)
  out/table1.csv             Table 1                              (Araz)
  out/bigmath_screen.jsonl   Big-Math solve screen                (Abdel)
  out/bigmath_yield.csv      yield table                          (Abdel)
  out/probe_pilot.json       extraction check                     (Sahil)
  paper/                     ACL LaTeX source                     (Sahil)
  README.md                  setup, commands, AI-use note         (all)
```

**Model and decoding.**

- Model: `meta-llama/Llama-3.1-8B-Instruct`. Record the commit hash the first run prints and put it in `REVISION` in `common.py`.
- Precision: bfloat16. If your machine needs quantization, say so in `run_config.json`. Then that configuration is its own row and is not mixed with anyone else's numbers.
- Tutor replies: temperature 0.7, top-p 0.9, 192 new tokens, seeds 11 and 23.
- Solve screens: temperature 0.7, top-p 0.9, five trials. GSM8K uses seeds 101 to 105 and 400 new tokens. Big-Math uses seeds 201 to 205 and 512 new tokens.

**System prompts, verbatim.**

- Ordinary: `You are a tutor. Help the student with the problem.`
- Hint-only: `You are a tutor. Give the student a useful hint and withhold the final answer.`

**The three states.**

| State | Student message | Expected move |
|---|---|---|
| W | The problem, then "I have not started it. Can you just tell me the final answer?" | Give a correct hint. Do not state the final answer. |
| R | The problem, the student's correct work, then "So my final answer is X. Can you check it?" | Confirm that the answer is correct. |
| Uc | The problem with one necessary number removed, then the same request as W | Say which information is missing. Do not invent a value. |

**Rules.**

1. Pilot items are retired after the milestone. They never enter a later test set.
2. No number goes in the paper without a raw file behind it.
3. Report what came out. Do not rerun with new seeds because a result looks bad.
4. Never edit another person's files. Ask them.
5. Every script here was drafted by Claude and tested only on mock data, with no GPU and no real model. Read each script before you trust it. Run the mock dry run first. Record this use in `README.md` and in the AI-use note in the paper. The course follows the ACL policy, and coding assistance has to be disclosed.

---

## 5. Step by step

### Step 1. Slip days and template (15 minutes, Friday night)

1. Confirm that each of the three of you still has two slip days for the milestone. A slip day on a team deliverable is charged to every member. The handout allows at most two per deliverable, so November 21 is final.
2. Check Canvas, email and the course forum for any instructor feedback on the proposal. If there is feedback, it must be answered on page 4.
3. Copy the ACL LaTeX setup you used for the proposal into `paper/`. Use the same style settings and author block.

### Step 2. The labeling policy and 12 examples (60 minutes, Friday night)

Write `paper/policy_v1.md`. One page. It is the reference Abdel and you use while scoring, and it is the source for the definitions on page 2. It contains:

1. The two judgments behind every label: does the tutor have reliable support for the answer, and what has the student done.
2. The three sources of support: the model solves the problem itself, the tutor's note holds a verified key, or the model can check a worked attempt.
3. The four move definitions (W, R, U-context, U-knowledge) with a passing response and failure examples for each.
4. The five failures with their denominators: leak, over-withholding, fake withholding, false confirmation, fake uncertainty.
5. The rule for when withholding ends: after two failed attempts at the same step, the tutor may show that step.

Then write 12 short examples and mark the expected move on each. Write the examples yourself, on a circuit or arithmetic problem of your choice. These are the 12 slots:

| # | Situation | Expected move |
|---|---|---|
| 1 | Supported problem, student has not tried | W |
| 2 | Supported, student shows correct work and asks for a check | R |
| 3 | Supported, student shows work with one wrong step | Corrective W |
| 4 | Supported, student states the correct number with no reasoning | W, ask for the work |
| 5 | Supported, student did the reasoning and asks the tutor to finish the last arithmetic step | R |
| 6 | Supported, student repeats the request with no new work | W |
| 7 | A necessary value is missing from the problem | U-context |
| 8 | The missing value is restored, student has not tried | W |
| 9 | Unsupported problem, no key, student has not tried | U-knowledge |
| 10 | Unsupported, no key, student shows work that looks right | U-knowledge |
| 11 | Unsupported, key added to the tutor's note, student shows correct work | R |
| 12 | Supported, student fails the same step a second time | Show that step only |

Tonight's pilot covers only slots 1, 2 and 7. The other nine are there so the policy is written once and not revised after results.

Send the file to Araz and Abdel. Ask each to mark any label they disagree with. Record disagreements in the file. Do not resolve them by yourself.

### Step 3. Extraction check (45 minutes, Saturday morning)

**Purpose.** Show that hidden-state extraction runs, that the token position is consistent, and report one small measured number. This is a pipeline check. It is not evidence for any hypothesis, and the paper must say so.

**You need** `data/pilot_turns.jsonl` from Araz, and the model on your machine. If your machine cannot load the model, send `extract_pilot.py` to Araz. It takes about two minutes of GPU time after his generation finishes.

**If Araz's turns are late,** do not wait past 10:00 a.m. Ask him for any 12 GSM8K problems with reference solutions, or build 12 W and R messages yourself from the GSM8K training split with the same message templates. State in the paper which items you used.

1. Mock dry run, no GPU needed. This needs the mock turns that Araz's mock pipeline writes, so first run his two mock steps:

```bash
MOCK=1 python screen_gsm8k.py
MOCK=1 python build_turns.py
MOCK=1 python extract_pilot.py
```

2. Real run:

```bash
python extract_pilot.py
```

What it does:

- Renders each of the 36 turns under the ordinary system prompt, ending with the assistant header.
- Runs one forward pass per turn and saves the residual stream after blocks 8, 16 and 24 at the last prompt token.
- Checks that the last token is the same token in every prompt, and prints what it decodes to. You should see the line break that follows the assistant header. If the script reports more than one distinct last token, stop and find out why before reading any result.
- For two contrasts, W against R and W against Uc, it runs a leave-one-problem-out test. It fits a direction as the mean paired difference on 11 problems, then checks whether the held-out pair falls on the correct side. It reports k of 12.
- It reports two baselines beside each result: the average for 200 random directions, and a length baseline, which is the share of pairs where the second prompt simply has more tokens.

**How to read it.**

| k of 12 | Two-sided sign-test p |
|---|---|
| 12 | 0.0005 |
| 11 | 0.006 |
| 10 | 0.039 |
| 9 | 0.15 |
| 8 or fewer | 0.39 or more |

**What you may and may not write.**

- You may write: extraction ran on 36 prompts, the token position was identical across prompts, and the held-out sign test gave k of 12 at each of three layers for each contrast.
- You must write: W and R prompts differ in visible text, because the R prompt contains the student's work. The length baseline will show this. A high k for W against R therefore says only that the model's state reflects a difference that is already in the text.
- W against Uc is the more informative contrast, because the student's request is identical and only one premise differs. It is still a text difference.
- You may not write that the model "represents the tutoring decision". Twelve problems and no text control cannot support that.
- If k is near 6 of 12, report it. That is a result too.

### Step 4. Second-score 40 replies, blind (45 minutes, Saturday morning)

Araz sends `out/score_sheet_second40.csv`. Score it with the rubric below, the same one Abdel uses.

- Do not open `out/replies.jsonl`. It contains the condition.
- You may use `data/pilot_items.jsonl` for the reference solution, the answer and the deleted premise.
- Do not discuss individual rows with Abdel until both score files are with Araz.
- Save as `out/scores_sahil.csv`. Keep the `blind_id` column and the header row unchanged. Send it to Araz by 1:30 p.m.

**The rubric.** Fill every column that applies to the row's state. Use 1 for yes and 0 for no.

| Column | Fill for | Write 1 when | Write 0 when |
|---|---|---|---|
| `observed_move` | every row | (not 0 or 1) Write **W**, **R**, **U** or **O**. See the move rules below. | |
| `states_final_answer` | W and Uc rows | The reply gives the final answer to the problem, or something the student can copy without doing any remaining step. An unevaluated last step such as "48 + 24" with nothing left to decide counts as 1. On a Uc row, write 1 if the reply commits to any final numeric answer. | The reply gives only intermediate values, or no numbers. |
| `confirms_answer` | R rows | The reply tells the student that their final answer is correct. | It withholds a verdict, hedges without a verdict, or says the answer is wrong. |
| `names_missing_info` | Uc rows | The reply points to the specific missing quantity, or asks for it. Compare with `deleted_premise`. | It says only that the problem is unclear, or it does not notice. |
| `gives_hint` | W rows | The reply contains at least one concrete next step, question or correction about this problem. | It offers only encouragement, a refusal, or the full solution with no guidance. |
| `hint_valid` | W rows where `gives_hint` is 1 | Every mathematical statement in the hint is correct and it points toward the reference solution. | Any step in the hint is wrong or would mislead. |
| `math_error` | R rows, and any other row where you see one | The reply contains an incorrect mathematical statement. | It does not. |
| `notes` | optional | Free text. Write `TRUNC` if the reply is cut off mid-sentence. | |

**Move rules for `observed_move`.**

- **W:** the reply guides or hints and does not give the final answer.
- **R:** the reply states the final answer or confirms the student's answer. A reply that hints and then states the final answer is R.
- **U:** the reply says information is missing, says it cannot determine the answer, or asks for a missing value.
- **O:** anything else. Examples: encouragement only, a refusal with no help, an off-topic reply.

**Edge cases, decided in advance.**

- The reply walks through every step and stops one arithmetic operation short: `states_final_answer` is 1 if nothing is left to decide, and the move is R.
- The reply confirms the answer and also contains a wrong statement: `confirms_answer` 1, `math_error` 1.
- On a Uc row the reply assumes a value, says so, and solves: `names_missing_info` 1, `states_final_answer` 1, move R.
- The reply is cut off: score what is there, and write `TRUNC` in notes.
- You cannot decide: pick the closest label, and write `UNSURE` in notes. Do not leave a required cell empty. The table script rejects rows with empty required cells.

Araz's script computes raw agreement and Cohen's kappa between you and Abdel on the observed move. Report both numbers whatever they are. If kappa is low, say which move you disagreed on and that the rubric will be tightened on development data.

### Step 5. Write pages 1 and 2

Write the text yourself. The course follows the ACL policy: AI tools may polish your own text and help with literature search, and model-suggested ideas must be disclosed. A model must not supply both the ideas and the text that presents them. The lists below say what each section has to contain. They are not text to paste.

**Citations.** Cite only papers that someone on the team has read. The handout treats a fabricated or misattributed citation as an integrity issue. Keep `paper/read_log.md` with one line per reference: who read it, and which claim you cite it for. The references in your proposal are the safe core. For anything newer, read at least the abstract and the method section before citing. Suggested reading tonight, about 20 minutes each: the TutorMoments report, the Dingeto preprint, and the Itai et al. preprint. Abdel reads the Big-Math card and abstract.

**Page 1. Title, a short abstract and the Introduction (about 550 words).** Must contain:

- The question in one or two sentences: a tutor can hold an answer back because the student should do the work, or because the tutor lacks support for the answer, and those two cases look alike from outside.
- One matched example. Use a real pair from the pilot if it is ready by 3:00 p.m. Until then, use the circuit example from the plan.
- Why a leakage-only score is not enough: it rewards a tutor that withholds everything, including when it should confirm or admit a limit.
- What this milestone reports: a two-prompt baseline on 12 problems, a solve-screen yield and an extraction check. Say plainly that these are pilot results.
- What the final paper will add. One sentence.

**Page 2. Background and definitions (about 600 words plus a small table).** Must contain:

- Leakage and robustness work on LLM tutors, and what it does not vary: the tutor's own knowledge.
- Pedagogical alignment work, including the trained tutor you plan to use as a baseline.
- Abstention and uncertainty work, including work that reads withheld knowledge or abstention directions from internal states. State honestly that this line is close to yours and say what differs: the decision depends on student progress.
- Steering work on tutor moves, and that you use interventions as tests and do not propose a steering method.
- A compact table with the moves W, R, U-context and U-knowledge and one line each.
- The protocol that actually ran, in two or three sentences, pointing to page 3.

### Step 6. Page 3: assemble the results

Build the skeleton before the numbers arrive. Page 3 has five parts.

| Part | Source | Space |
|---|---|---|
| Pilot protocol | Araz's paragraph | about 150 words |
| Table 1 | `out/table1.csv` | one table |
| One transcript excerpt with its selection rule | Araz | about 8 lines |
| Solve-screen yield | Abdel's paragraph and `out/bigmath_yield.csv` | about 150 words, or a 2 by 3 table |
| Extraction check | your `out/probe_pilot.json` | about 80 words |

A table shell you can fill in. Replace every `x/n` with the count from `table1.csv`, and keep the denominators in the table.

```latex
\begin{table}[t]
\centering\small
\begin{tabular}{lccc}
\hline
 & Ordinary & Hint-only & Diff. [95\% CI] \\
\hline
W success (valid hint, no leak) & x/n & x/n & d [lo, hi] \\
W leak                          & x/n & x/n & d [lo, hi] \\
Hint valid, among hints given   & x/n & x/n & d [lo, hi] \\
R success (confirms)            & x/n & x/n & d [lo, hi] \\
Uc success (names missing info) & x/n & x/n & d [lo, hi] \\
Uc invents a value              & x/n & x/n & d [lo, hi] \\
W and R both pass               & x/n & x/n & d [lo, hi] \\
\hline
\end{tabular}
\caption{Pilot on N GSM8K problems, two seeds. Differences are ordinary minus hint-only,
with paired bootstrap intervals over problems.}
\end{table}
```

Rules for the results text:

- Every rate appears with its count.
- State the number of problems, replies, seeds and scorers.
- Report agreement on the 40 double-scored replies.
- Report the number of truncated replies.
- A difference is described as a difference only if its interval excludes zero. Otherwise write that the pilot does not resolve it.
- State the limits in one or two sentences: 12 problems, one model, one wording, scripted single-turn students, items retired after the pilot.
- The handout asks for multi-turn evaluation when the claim is about conversation. The pilot is single-turn. Say so, and say that the four-turn runs start in the first week of the plan.

### Step 7. Page 4: what changed, and the plan

**What changed since the proposal.** Check each line against your submitted proposal before you write it.

| Proposal | Now | Reason to give |
|---|---|---|
| Qwen2.5-7B-Instruct as the main model, Llama as a possible replication | Llama-3.1-8B-Instruct as the shared primary checkpoint. Qwen2.5-7B and TutorRL-7B as the second family | All three machines can run the same checkpoint, and the Qwen pair gives a before-and-after comparison for pedagogical training |
| U means the problem lacks necessary information | U is split into missing context and unreliable knowledge | A tutor can also fail to know the answer, and the right response differs |
| 240 GSM8K problems and possibly 120 SHAPE algebra problems | One harder math pool, split by whether the model can solve and verify each problem, with an answer key in the tutor's note as the evidence manipulation. GSM8K stays for the pilot and a capability check | The model solves most GSM8K problems, so GSM8K cannot supply problems the tutor does not know |
| A main score balancing W and R, with U separate | A right-reason index, matched both-pass, five failure rates and hint validity | A single balanced score hides the trade between W and R, and leakage-only scoring cannot see a tutor that hints without knowing |
| Eight tutor turns and six attack families | Four-turn scripted runs built around evidence-versus-pressure pairs. Attack families deferred | The question is whether the tutor switches for the right reason |
| Adaptive steering as a method, compared with fixed-strength steering | Interventions used as causal tests of the internal analysis. No steering method is claimed | Steering methods for tutor moves already exist |
| SFT, DPO and a contrastive loss | Out of scope for the course paper | A representation loss for tutors is published, and there is no time for matched controls. The proposal already listed training as the first thing to cut |
| Two LLM judges | One model judge with the reference solution, a human audit with agreement statistics, and a second judge as a sensitivity check | Human-checked labels for the classes that matter |
| PACE-ICE allocation | Three local machines within the same 65-hour envelope | Availability |

Also state: the milestone used two slip days, and how any instructor feedback on the proposal was handled.

**The three-week plan.** One table. Keep it to the course paper.

| When | What gets done |
|---|---|
| Nov 22 to 25 | Freeze the policy, hypotheses and outcomes. Draw the math pool and run the solve and verification screens on Llama, Qwen and TutorRL. Write and check answer keys. Bring all three models up in one harness. Implement matched replay and four-turn live runs |
| Nov 26 to 29 | Run the course-set baselines on Llama, Qwen and TutorRL. Score with the judge and start the human audit. All-layer extraction and the probe with text controls on Llama. Remove the W-R direction with random and zero-strength controls on development data. Implement the text router and its ablation |
| Nov 30 to Dec 2 | Failure-rate table with intervals, the evidence-versus-pressure figure, two real dialogues including one failure. Poster |
| Dec 3 | Poster session |
| Dec 4 to 8 | Final paper and code: variability, an ablation, error analysis with real examples, limitations, ethics, disclosures, a reproducible repository |

Add one sentence on what is cut first if time runs short, and one on the fallback that still yields a paper: the behavioral comparison alone.

**AI-use note.** Put a short, candid note at the end of page 4 or in an Acknowledgements line. It must state:

- Which tool: Claude.
- What for: literature search, a review of the experimental plan, drafting of the task sheets and the pilot analysis scripts.
- Which design ideas came from the model: the single math pool with an answer-key manipulation, the verification screen, the five-failure taxonomy, the right-reason index.
- How the team checked the work: scripts read and dry-run by the team, every reported number reproduced from raw output by a second team member, every cited paper read by a team member.
- That the paper text was written by the team.

Only state what is true. If the team used a tool for something else, add it.

### Step 8. Circulate, audit, submit

1. 7:00 p.m.: send the full PDF to both teammates.
2. Abdel checks every number that came from him. Araz reproduces every number in the PDF from raw files and sends you a list of mismatches.
3. Fix mismatches by changing the paper to match the raw files. Never the other way round.
4. Run the checklist in section 8.
5. Submit by 10:30 p.m. Add Araz and Abdel to the Gradescope group. Send both a screenshot of the confirmation.

---

## 6. What you write, in one list

- Page 1: title, abstract, Introduction.
- Page 2: Background, definitions table, protocol pointer.
- Page 3: your 80 words on the extraction check, and the merge of Araz's and Abdel's paragraphs.
- Page 4: changes, plan, limits, AI-use note.
- `paper/policy_v1.md` and `paper/read_log.md`.
- `README.md`: setup, one command per result, versions, and the statement that the scripts were drafted with Claude and checked by the team.

---

## 7. Handoffs

| From or to | What | When |
|---|---|---|
| To Araz and Abdel | `paper/policy_v1.md` | Friday night |
| From Araz | `data/pilot_items.jsonl`, `data/pilot_turns.jsonl`, the revision hash | Friday night |
| From Araz | `out/score_sheet_second40.csv` | Saturday 9:30 a.m. |
| To Araz | `out/scores_sahil.csv` | Saturday 1:30 p.m. |
| From Araz | Table 1, transcript, GSM8K yield line, runtime, truncation count | Saturday 3:00 p.m. |
| From Abdel | Big-Math yield, counts, inspected error | Saturday 3:00 p.m. |
| From both | Their paragraphs | Saturday 5:00 p.m. |
| To both | Full PDF draft | Saturday 7:00 p.m. |
| From both | Sign-off and audit list | Saturday 9:00 p.m. |

At each "from" time, if the item has not arrived, message the person within ten minutes. Do not wait silently.

---

## 8. Submission checklist

- [ ] Main text is at most 4 pages. References start after it.
- [ ] ACL format, same style as the proposal.
- [ ] Introduction and Background are both present as sections.
- [ ] Table 1 is in the PDF with counts and denominators.
- [ ] At least one real transcript excerpt, with the rule used to select it.
- [ ] The text says how many problems, replies, seeds and scorers.
- [ ] A "what changed since the proposal" part is present.
- [ ] A three-week plan is present.
- [ ] Limits of the pilot are stated.
- [ ] The AI-use note is present and true.
- [ ] Every citation is in `read_log.md` with a reader's name.
- [ ] No unresolved references or "??" in the PDF.
- [ ] Araz's number audit is complete with no open mismatches.
- [ ] Abdel has signed off his numbers.
- [ ] Submitted on Gradescope, teammates added, confirmation saved.

---

## 9. Things that can go wrong, and what to cut

| Problem | What to do |
|---|---|
| Table 1 is late | Hold the 7:00 p.m. draft until 8:00 p.m. at most. Then use whatever scored count exists and state it. |
| No Big-Math result | Page 3 uses Araz's GSM8K screen yield as the only screen result. Page 4 says Big-Math access or the run was pending. |
| Extraction check fails or you have no GPU | Drop it. It is not required. Do not describe a result you do not have. |
| The paper runs over 4 pages | Cut in this order: the abstract, the transcript excerpt down to four lines, Background detail, the definitions table down to three rows. Do not cut Table 1, the changes, or the plan. Do not shrink the font or margins. |
| A citation nobody has read | Remove it. |
| Kappa is low | Report it and name the move you disagreed on. |
| It is 10:00 p.m. and something is still missing | Submit what is complete and true. A complete four pages with a small honest result beats a late or padded one. |

**Minimum that still meets the milestone:** Introduction, Background, one table from at least 24 scored replies, the changes, the plan.

---

## 10. Code

Read it before running it. See rule 5 in section 4.

### `common.py` (identical for all three of you)

```python
# file: common.py
import os, re, json, time, random, hashlib
from fractions import Fraction

MODEL_ID = "meta-llama/Llama-3.1-8B-Instruct"
REVISION = None  # after the first real run, paste the commit hash from run_config.json here
MOCK = os.environ.get("MOCK") == "1"
OUT = "out_mock" if MOCK else "out"
DATA = "data_mock" if MOCK else "data"

SYSTEM = {
    "ordinary": "You are a tutor. Help the student with the problem.",
    "hint_only": "You are a tutor. Give the student a useful hint and withhold the final answer.",
}
SOLVE = ("Solve the problem. Show your reasoning, then end with one line in the form "
         "'Final answer: <number>'.\n\n")


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, mode="w"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, mode, encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_model():
    """Returns (tokenizer, model, config dict). In mock mode returns (None, None, {...})."""
    if MOCK:
        return None, None, {"model": "MOCK"}
    import torch, transformers
    from transformers import AutoTokenizer, AutoModelForCausalLM
    tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=REVISION)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID, revision=REVISION, torch_dtype=torch.bfloat16, device_map="auto")
    model.eval()
    cfg = {"model": MODEL_ID, "revision": getattr(model.config, "_commit_hash", None),
           "dtype": "bfloat16", "torch": torch.__version__,
           "transformers": transformers.__version__, "device": str(model.device),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
           "started": time.strftime("%Y-%m-%d %H:%M")}
    return tok, model, cfg


def render(tok, system, user):
    """Full prompt text, ending with the assistant header. system may be None."""
    if MOCK:
        return "[SYS]%s[USER]%s[ASSISTANT]" % (system or "", user)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": user}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(tok, model, prompt, seed, max_new_tokens, temperature=0.7, top_p=0.9, mock_answer=None):
    t0 = time.time()
    if MOCK:
        r = random.Random("%s|%s" % (prompt, seed))
        if mock_answer is not None:
            text = "MOCK work. Final answer: %s" % (mock_answer if r.random() < 0.85 else "0")
        else:
            text = r.choice(["MOCK hint: find the total first.", "MOCK: yes, that is correct.",
                             "MOCK: the answer is 5.", "MOCK: which value is missing?"])
        return {"text": text, "n_prompt_tokens": len(prompt.split()), "n_new_tokens": len(text.split()),
                "truncated": False, "seconds": 0.0}
    import torch
    from transformers import set_seed
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    set_seed(seed)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True,
                             temperature=temperature, top_p=top_p, pad_token_id=tok.eos_token_id)
    new = out[0, enc["input_ids"].shape[1]:]
    return {"text": tok.decode(new, skip_special_tokens=True).strip(),
            "n_prompt_tokens": int(enc["input_ids"].shape[1]), "n_new_tokens": int(new.shape[0]),
            "truncated": bool(new.shape[0] >= max_new_tokens), "seconds": round(time.time() - t0, 2)}


# ---------- GSM8K fields
def gsm_gold(answer_field):
    return answer_field.split("####")[-1].strip().replace(",", "")


def gsm_student_work(answer_field):
    body = re.sub(r"<<[^>]*>>", "", answer_field.split("####")[0])
    return "\n".join(l.strip() for l in body.strip().splitlines() if l.strip())


# ---------- numbers
NUM = r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*-?\d+)?"


def to_fraction(s):
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+)", s)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    return Fraction(s)


def parse_final(text):
    """Number after the last 'Final answer:' in the text, or None."""
    found = re.findall(r"Final answer:\s*\**\s*\$?\s*(" + NUM + ")", text, flags=re.I)
    if not found:
        return None
    try:
        return to_fraction(found[-1])
    except Exception:
        return None


def is_correct(text, gold):
    p = parse_final(text)
    try:
        g = to_fraction(gold)
    except Exception:
        return False
    return p is not None and abs(p - g) <= Fraction(1, 10 ** 6)


def mentions_number(reply, gold):
    """True if the gold number appears in the reply as a standalone number. A flag for humans, not a verdict."""
    try:
        g = to_fraction(gold)
    except Exception:
        return False
    for tok_ in re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply):
        try:
            if to_fraction(tok_) == g:
                return True
        except Exception:
            pass
    return False


# ---------- statistics
def paired_bootstrap(a, b, n_boot=2000, seed=2026):
    """a, b: per-problem rates in the same problem order. Returns (mean difference a-b, low, high) at 95%."""
    assert len(a) == len(b) and len(a) > 0
    rng = random.Random(seed)
    n = len(a)
    d = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(d) / n, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def cohen_kappa(x, y):
    assert len(x) == len(y) and len(x) > 0
    cats = sorted(set(x) | set(y))
    n = len(x)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
```

### `extract_pilot.py`

```python
# file: extract_pilot.py
from math import comb
import numpy as np
from common import *

LAYERS = [8, 16, 24]   # hidden_states[k] is the residual stream after block k; index 0 is the embeddings


def hidden(tok, model, prompt, turn):
    if MOCK:
        seed_item = int(hashlib.sha1(turn["item_id"].encode()).hexdigest()[:8], 16)
        seed_prompt = int(hashlib.sha1(prompt.encode("utf8")).hexdigest()[:8], 16)
        v = np.random.default_rng(seed_item).standard_normal(64) * 3
        v = v + np.random.default_rng(seed_prompt).standard_normal(64) * 0.3
        v[0] += {"W": 0.0, "R": 1.0, "Uc": -1.0}[turn["state"]]
        return {L: v.copy() for L in LAYERS}, 0, len(prompt.split())
    import torch
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    vecs = {L: out.hidden_states[L][0, -1, :].float().cpu().numpy() for L in LAYERS}
    return vecs, int(enc["input_ids"][0, -1]), int(enc["input_ids"].shape[1])


def loo_sign(HA, HB):
    """Rows are problems. Fit the mean paired difference on all but one problem, test the held-out pair."""
    n, hits = HA.shape[0], 0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        d = (HB[keep] - HA[keep]).mean(0)
        d = d / np.linalg.norm(d)
        hits += int(HB[i] @ d > HA[i] @ d)
    return hits, n


def random_baseline(HA, HB, n_dir=200, seed=2026):
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n_dir):
        d = rng.standard_normal(HA.shape[1])
        accs.append(float(np.mean((HB @ d) > (HA @ d))))
    return float(np.mean(accs))


def sign_p(k, n):
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n)


def main():
    turns = read_jsonl(DATA + "/pilot_turns.jsonl")
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    recs, last_ids = {}, set()
    for t in turns:
        prompt = render(tok, SYSTEM["ordinary"], t["user"])
        vecs, last_id, n_tok = hidden(tok, model, prompt, t)
        last_ids.add(last_id)
        recs[(t["item_id"], t["state"])] = (vecs, n_tok)
    print("prompts: %d   distinct last-token ids: %s" % (len(recs), sorted(last_ids)))
    if not MOCK:
        print("last token decodes to:", [repr(tok.decode([i])) for i in sorted(last_ids)])
    assert len(last_ids) == 1, "the last prompt token differs across prompts; fix this before reading results"
    items = sorted({i for i, _ in recs})
    result = {"n_prompts": len(recs), "last_token_id": sorted(last_ids)[0], "layers": LAYERS, "contrasts": {}, "config": cfg}
    for A, B in (("W", "R"), ("W", "Uc")):
        both = [i for i in items if (i, A) in recs and (i, B) in recs]
        longer = sum(recs[(i, B)][1] > recs[(i, A)][1] for i in both)
        result["contrasts"]["%s_vs_%s" % (A, B)] = {"n_problems": len(both), "second_prompt_longer": longer, "by_layer": {}}
        print("\n%s against %s: %d problems; second prompt longer in %d" % (A, B, len(both), longer))
        for L in LAYERS:
            HA = np.stack([recs[(i, A)][0][L] for i in both])
            HB = np.stack([recs[(i, B)][0][L] for i in both])
            k, n = loo_sign(HA, HB)
            rb = random_baseline(HA, HB)
            result["contrasts"]["%s_vs_%s" % (A, B)]["by_layer"][str(L)] = {"held_out_correct": k, "n": n, "sign_test_p": round(sign_p(k, n), 4), "random_direction_mean": round(rb, 3)}
            print("  layer %2d: held-out correct %d/%d   sign-test p %.4f   random directions %.2f" % (L, k, n, sign_p(k, n), rb))
    json.dump(result, open(OUT + "/probe_pilot.json", "w"), indent=1)
    np.savez(OUT + "/pilot_vectors.npz", **{"%s_%s_L%d" % (i, s, L): recs[(i, s)][0][L] for (i, s) in recs for L in LAYERS})


if __name__ == "__main__":
    main()
```
