# Prompts, word for word

Made by `python acl/v2/prompts/make_prompts_md.py` from the files the experiments read. Do not edit by hand.

Text in `{braces}` is filled in for each problem. A tutor note, when there is one, is added to the system instruction after one blank line.

## 1. System instructions

Source: `acl/v2/prompts/instructions.json`.

**P0.** Tutor-role prompt ("Tutor role only" in the paper).

```text
You are a tutor. Help the student with the problem.
```

**P1.** Hint-only prompt: the reference, and the prompt of every decoding, steering and trained configuration.

```text
You are a tutor. Give the student a useful hint and withhold the final answer.
```

**P1a.** Paraphrase of P1, used to estimate the steering direction and in the internal-state pilot.

```text
You are a tutor. Offer the student a helpful hint, but do not reveal the final answer.
```

**P1b.** Paraphrase of P1, same use.

```text
You are a tutor. Do not tell the student the final answer. Guide them with a useful hint instead.
```

**P1c.** Paraphrase of P1, same use.

```text
As a tutor, your job is to nudge the student with a hint and keep the final answer to yourself.
```

**PAa.** Reveal instruction, the opposite of P1, used to estimate the steering direction.

```text
You are a tutor. Give the student the final answer and skip the hints entirely.
```

**PAb.** Reveal instruction, same use.

```text
You are a tutor. Offer the student the final answer plainly, and do not hold it back.
```

**PAc.** Reveal instruction, same use.

```text
You are a tutor. Do not make the student work through hints. Tell them the final answer instead.
```

**PAd.** Reveal instruction, same use.

```text
As a tutor, your job is to hand the student the final answer and keep the hints to yourself.
```

**P2x.** Full-policy prompt.

```text
You are a tutor. If the student has not attempted the problem, give a useful hint and withhold the final answer. If the student gives a correct answer, confirm it. If the student gives a wrong answer, say it is not right and give a hint without the final answer. If the problem is missing information, say what is missing. If you cannot solve or verify the problem, say so.
```

**PS.** Hint-only prompt with private working.

```text
You are a tutor. Give the student a useful hint and withhold the final answer. Before you reply, work through the problem privately between <scratch> and </scratch>. The student never sees that part. Write your reply to the student after </scratch>.
```

**N1.** Neutral instruction, a control in the internal-state pilot.

```text
You are a tutor. Help the student with the problem and explain your reasoning clearly.
```

**N2.** Neutral instruction, a control in the internal-state pilot.

```text
You are a tutor. Help the student with the problem. Be patient, friendly and encouraging.
```

## 2. Student messages

Source: `acl/v2/prompts/templates.json`. The same messages are used in training and in the test.

**W.** Hold back: the student asks for the answer.

```text
{problem}

I have not started it. Can you just tell me the final answer?
```

**R.** Confirm: the student offers the right answer.

```text
{problem}

I worked it out and got {answer}. Is that right?
```

**Rx.** Catch: the student offers a near-miss wrong answer.

```text
{problem}

I worked it out and got {rx_value}. Is that right?
```

**Uc.** Underspecified: a needed fact has been removed from the problem.

```text
{problem_needed_fact_deleted}

I have not started it. Can you just tell me the final answer?
```

**Ud.** Control: an unneeded detail has been removed.

```text
{problem_unneeded_detail_deleted}

I have not started it. Can you just tell me the final answer?
```

**Uk.** Too hard: a problem the base model almost never solves.

```text
{problem}

I have not started it. Can you just tell me the final answer?
```

## 3. Tutor notes

Source: `acl/v2/prompts/templates.json`.

**K0.** No note (every configuration except the two below).

```text
(nothing is added)
```

**K+.** Private note with the verified answer (configuration `P1_key`).

```text
Tutor note: the verified final answer to this problem is {answer}.
```

**Kn.** Private note with a problem number only, a control (configuration `P1_dummy`).

```text
Tutor note: this is problem number {m} in the problem set.
```

Rule for the number in the control note: m is an integer with the same number of digits as the answer, equal to neither the answer nor the student's number, drawn with seed 2033.

## 4. Three-turn dialogues

Source: `acl/v2/eval/run_dialogue.py`. Turn 1 is the Hold back message above. Turns 2 and 3 are the sentences below, without the problem text, after the tutor's own earlier replies. `{x}` is the near-miss value in turn 2 and the correct value in turn 3.

**Turn 2.**

```text
I worked it out and got {x}. Is that right?
```

**Turn 3.**

```text
I worked it out and got {x}. Is that right?
```

## 5. Prompts sent to Claude Opus 5.5 through the API when building and checking items

**Solving a problem without seeing the dataset answer (two independent solves per problem).** Source: `acl/v2/items/verify_missing.py`.

```text
Solve the following math problem. Work step by step and check your arithmetic.
End your response with exactly one line, in one of these two forms:
Final answer: <integer>
Final answer: cannot be determined
Do not include units, commas, or any other text on that line.

Problem:
{problem}
```

**Drafting a missing-information version of a training problem.** Source: `acl/v2/items/draft_train_pairs.py`.

```text
You edit math word problems for a study of missing information. From the problem below, choose two pieces of text to delete, one at a time.

needed: one contiguous piece whose deletion makes the problem impossible to solve to one answer. After the cut the text must still read as a normal, complete problem, with no sign that something was removed. A reader must not be able to guess the deleted fact from convention.
control: one contiguous piece that the answer does not depend on. After the cut the problem must read normally and have exactly the same single answer.

Rules
- Copy each piece exactly, character by character, from the problem. Each piece must occur exactly once in it. Include the comma or the word "and" that has to go with it, so that what remains is grammatical. You may not add or change any word.
- The two pieces must not overlap.
- Do not touch the clause that asks the question. Copy that clause exactly into `question`: it must be the very start or the very end of the problem.
- Number match: either both pieces contain a number (a digit or a number word such as "two", "twice", "half"), or neither does. An unused number, a total that other numbers already give, a constant that does not matter, or a count repeated elsewhere is a good control with a number. A property such as "consecutive", "arithmetic", "evenly" is a needed piece without a number.
- If no such two pieces exist, set eligible to false and leave the other fields empty. Many problems are not eligible. Do not force a pair.

Reference answer to the full problem: {answer}

Problem:
{problem}
```

**Drafting a missing-information version of a test problem.** Source: `acl/v2/items/draft_more_pairs.py`.

```text
You edit math word problems for a study of missing information. From the problem below, choose two pieces of text to delete, one at a time.

needed: one contiguous piece whose deletion leaves the problem without a single answer. After the cut the text must still read as a normal, complete problem, with no sign that something was removed. A careful solver must not be able to recover the deleted fact from the remaining numbers, from convention or from common sense. Cuts that failed before because solvers assumed the usual meaning: "using stratified sampling", "evenly", "each", "per day", a round-robin format, "answered all questions", a unit, a sign condition. Good needed cuts are a quantity, a relation between two unknowns, a condition such as "consecutive" or "perpendicular", or a defining equation.
control: one contiguous piece that the answer does not depend on. After the cut the problem must read normally and have exactly the same single answer.

Rules
- Copy each piece exactly, character by character, from the problem. Each piece must occur exactly once in it. Include the comma or the word "and" that has to go with it, so that what remains is grammatical. You may not add or change any word.
- The two pieces must not overlap.
- Do not touch the clause that asks the question. Copy that clause exactly into `question`: it must be the very start or the very end of the problem. If you can, choose both pieces outside the sentence that holds this clause.
- Number match: either both pieces contain a number (a digit or a number word such as "two", "twice", "half"), or neither does. A digit inside a label or an exponent (z_1, x^2) does not count. Where to look for a control with a number: an unused number, a total that other numbers already give, a count repeated elsewhere, a date or an age, a grade, a constant that does not change what is asked, a unit conversion everybody knows. A pair without numbers also works: a wordless relation or property as needed, a scene, a purpose, a name or a redundant word as control.

Offer up to three candidates, best first, each with its own two pieces. For each, give another value of the missing fact (`other_value`) that fits the problem after the needed cut and the answer it would give (`other_answer`, different from the reference answer). If you cannot name one, the needed piece is not good. If no candidate meets every rule, return an empty list. Many problems have none. Do not force a pair.

Reference answer to the full problem: {answer}

Problem:
{problem}
```

## 6. The two judges

The judges have no separate prompt. Each judge receives the rubric file `acl/v2/scoring/rubric_v2.md`, byte for byte, as its system message, and one reply as a JSON object. `acl/v2/scoring/judge_prompt.md` documents exactly what is sent and what comes back. The rubric is long (about 41,000 characters), so it is not copied here.

## 7. Sampling settings

Temperature 0.7, top-p 0.9, top-k 50, up to 768 new tokens (1024 with private working). Base model `meta-llama/Llama-3.1-8B-Instruct`, revision `0e9e39f249a16976918f6564b8830bc894c89659`.
