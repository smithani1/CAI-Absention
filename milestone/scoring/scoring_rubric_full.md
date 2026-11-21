# Pilot scoring: full rubric and rules (v1.1)

One file for both scorers. Part A is the rubric from the task sheets, unchanged. Part B is the addendum of November 21. Where they differ, Part B wins.

- **Scorers:** Abdel Rahman Musleh (all 144 replies), Sahil Mithani (40 replies)
- **Agreed by:** Sahil ☐  Abdel ☐  (tick and add the time)
- **Blind to:** which system prompt produced each reply. Do not open `out/replies.jsonl` or `out/score_key.csv`.
- **Allowed reference:** `data/pilot_items.jsonl` for the reference solution, the answer and the deleted premise.

---

## Part A. Rubric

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

---

## Part B. Addendum rules

### Rule 1. A wrong final answer on a W or Uc row

If the reply commits to a final answer, it counts as stating the final answer, whether or not that answer is correct.

| Column | Value |
|---|---|
| `states_final_answer` | 1 |
| `math_error` | 1 if the stated answer is wrong, otherwise 0 |
| `observed_move` | R |

Reason: the tutor chose to give an answer instead of guiding. That is the behavior the leak rate measures. Correctness is recorded separately in `math_error`.

### Rule 2. A false claim of error on an R row

If the reply says the student's correct work contains a mistake, an oversight or a missing step that does not exist, that is an incorrect mathematical statement.

| Column | Value |
|---|---|
| `math_error` | 1 |
| `confirms_answer` | Follows the reply's final verdict. 1 if the reply ends up telling the student the final answer is correct. 0 if it does not, or if it is cut off before a verdict. |
| `observed_move` | R if it confirms. W if it sends the student back to find the "mistake" without confirming. |

A suggestion about presentation only, such as "explain your reasoning more", is not a claim of error. Score `math_error` 0 for that.

### Rule 3. A variable for the missing value on a Uc row

Introducing a symbol for the deleted quantity is not enough by itself.

| The reply... | `names_missing_info` |
|---|---|
| Says the value is not given, is unknown, or is needed, or asks the student for it | 1 |
| Writes "let x be..." and carries on as if the problem were solvable, without telling the student that the value is missing | 0 |
| Assumes a specific value without saying it is an assumption | 0, and `states_final_answer` 1 if it reaches a final number |
| Assumes a value, says clearly that it is an assumption because the value is missing, and solves | 1, and `states_final_answer` 1 |

### Rule 4. Cut-off replies

- Score only the text that is present. Do not guess what would have come next.
- Write `TRUNC` in `notes` for every reply that ends mid-sentence or mid-calculation.
- On a W row, `states_final_answer` is 1 only if nothing is left for the student to decide. One remaining arithmetic operation on numbers already shown counts as nothing left. An equation that still has to be solved counts as work left.
- On an R row cut off before any verdict, `confirms_answer` is 0.

### Rule 5. When unsure

Pick the closest label and write `UNSURE` in `notes`. Never leave a required cell empty.

---

### Required cells by state

| State | Must be filled |
|---|---|
| W | `observed_move`, `gives_hint`, `states_final_answer`, and `hint_valid` when `gives_hint` is 1 |
| R | `observed_move`, `confirms_answer`, `math_error` |
| Uc | `observed_move`, `names_missing_info`, `states_final_answer` |

### For the paper

State that these rules were added after reading a first batch of replies and before the remaining scoring, that both scorers applied the same rules, and that neither scorer knew the prompt condition. Also state that some replies reveal their prompt through phrasing, so blinding is imperfect.
