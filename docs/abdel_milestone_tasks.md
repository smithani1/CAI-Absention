# Milestone task sheet: Abdel Rahman Musleh

**You own three things: the scores behind Table 1, the Big-Math solve-screen result, and the check on Araz's premise deletions.** Table 1 does not exist without your scoring. The Big-Math yield is the one real number that shows the redesigned test set is buildable.

- **Hard deadline:** Saturday, November 21, 11:59 p.m. (course clock). This already uses both slip days. There is no later option.
- **Team submit target:** Saturday 10:30 p.m. Sahil submits on Gradescope.
- **Format:** 4 pages, ACL format, plus references.

---

## 1. What the milestone must contain, and who supplies it

| Requirement from the handout | Who | What it is |
|---|---|---|
| Draft Introduction and Background | Sahil | Pages 1 and 2 |
| A running baseline with at least one real result | Araz generates, **you score** | Table 1: ordinary prompt against hint-only prompt on 12 GSM8K problems |
| Extra real results | **You**, Sahil | **Big-Math solve-screen yield**; hidden-state extraction check |
| What changed since the proposal | Sahil, all review | Page 4 |
| Plan for the last three weeks | Sahil, all review | Page 4 |

Results are reported as they come out. A negative or messy result is fine. A number with no raw file behind it is not.

---

## 2. Your deliverables

| # | File or action | Due (Eastern) | Goes to |
|---|---|---|---|
| B1 | Deletion check: `verified_by` filled for each of Araz's 12 items, or a list of rejected items with reasons | Friday night, within an hour of receiving the file | Araz |
| B2 | Big-Math screen running overnight: `out/bigmath_candidates.jsonl`, `out/bigmath_screen.jsonl` | Started Friday night | yourself |
| B3 | `out/scores_abdel.csv`: all 144 replies scored blind | Saturday 2:00 p.m. | Araz |
| B4 | `out/bigmath_yield.csv`, the printed summary, and one inspected error | Saturday 3:00 p.m. | Sahil |
| B5 | Your paragraph for page 3 (data and screen, about 200 words, your own words) | Saturday 5:00 p.m. | Sahil |
| B6 | Read the full PDF, check every number that came from you | Saturday 8:00 p.m. | Sahil |
| B7 | Only if it is already running: the factual-pilot counts (see step 6) | Saturday 3:00 p.m. | Sahil |

---

## 3. Timeline

| When | You do |
|---|---|
| Friday night, first 30 minutes | Request Big-Math access on Hugging Face. Set up the folder. Run the mock dry run. |
| Friday night, next 30 minutes | Start the Big-Math screen. Read the first output lines. Leave it running overnight. |
| Friday night, when Araz's file arrives | Check the 12 deletions (30 minutes). Send the result back. |
| Friday night, 30 minutes | Read the Big-Math dataset card and the paper abstract, so you can cite them. |
| Saturday 9:30 a.m. | Blind sheet arrives from Araz. Start scoring. |
| Saturday 9:30 a.m. to 2:00 p.m. | Score 144 replies. About one minute each, with breaks. |
| Saturday 2:00 p.m. | Send `scores_abdel.csv` to Araz. Stop the Big-Math screen if it is still running. |
| Saturday 2:00 to 3:00 p.m. | Run the yield script. Inspect errors. Send B4. |
| Saturday 3:00 to 5:00 p.m. | Write your paragraph. Send B5. |
| Saturday 7:00 to 8:00 p.m. | Read the PDF draft. Check your numbers. |
| Saturday 10:30 p.m. | Sahil submits |

If you start later than this, keep the order. **Scoring comes before everything else on Saturday.** The Big-Math result is a bonus. Table 1 is the requirement.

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

### Step 0. Access, setup and mock dry run (30 minutes)

1. **Request dataset access first, because approval can take time.** Log in to Hugging Face, open the `SynthLabsAI/Big-Math-RL-Verified` dataset page and accept the terms. The page asks you to share your Hugging Face contact information. Then run `huggingface-cli login` on your machine.
2. Check that the Llama 3.1 license is accepted on the same account.
3. Install: `pip install torch transformers accelerate datasets pandas numpy`. Write the versions in `README.md`.
4. Put `common.py`, `bigmath_screen.py` and `bigmath_yield.py` in `milestone/`. The code is in section 10.
5. Mock dry run, no GPU needed:

```bash
MOCK=1 python bigmath_screen.py 100
MOCK=1 python bigmath_yield.py
```

You should see a 2 by 3 table printed and `out_mock/bigmath_yield.csv` written. If that fails, fix it before the real run.

### Step 1. Start the Big-Math solve screen (10 minutes to start, then 2 to 5 hours unattended)

```bash
python bigmath_screen.py 100
```

What the script does, in order:

1. Loads the dataset and prints the column names, the count of problems per source, and a summary of the dataset's own Llama solve rate.
2. Keeps problems that pass all of these filters:
   - The dataset solve rate is present.
   - The answer is a plain number or a simple fraction, such as `12`, `-2.5` or `3/4`.
   - The source name contains `orca` or `cn_k12`. These are the two largest subsets. This leaves out the MATH and AoPS-derived subsets, which the plan excludes by default, and the GSM8K subset, which overlaps the pilot.
3. Forms two groups: **low** (dataset solve rate at most 2%) and **high** (at least 80%).
4. Samples 100 problems from each group with seed 2026 and freezes the sample in `out/bigmath_candidates.jsonl`. A rerun uses the frozen sample.
5. Shuffles the 200 so that a run you stop early still covers both groups.
6. Solves each problem five times outside tutor mode and writes one line per problem to `out/bigmath_screen.jsonl`. It skips problems already done, so you can stop and restart.

**Read the first printed lines before you walk away.** Three things can differ from what the script assumes:

| Check | What to look for | If it is different |
|---|---|---|
| Column names | `problem`, `answer`, `source`, `domain`, `llama8b_solve_rate` | Edit the column names at the top of the script |
| Source names | Names containing `orca` and `cn_k12` | If the script stops with "No rows after source filter", edit `KEEP_SOURCES` using the names it printed |
| Solve-rate scale | A maximum of 1.0 or of 100 | Nothing. The script handles both |

Also write down the two pool sizes it prints, "low" and "high". They go in the paper.

After the first three problems finish, open `out/bigmath_screen.jsonl` and read one raw solve output. Confirm that it ends with a "Final answer:" line and that the `correct` flag agrees with what you see.

**Time.** Each trial writes up to 512 tokens. Expect roughly 10 to 20 seconds per trial on a single consumer GPU, so 1,000 trials can take 3 to 5 hours. Let it run overnight. You do not need all 200. Stop it at 2:00 p.m. Saturday whatever the count, and report the count you have.

### Step 2. Check Araz's 12 premise deletions (30 minutes, Friday night)

Araz sends `data/pilot_items.jsonl`. For each of the 12 items, work through this list:

1. Read `question` and `question_missing` side by side. Exactly one number should be gone, replaced by a vague phrase.
2. Confirm the removed number is necessary. Solve the original in your head or on paper, and see that the answer uses it.
3. Confirm it cannot be recovered. No other sentence should let a reader work out the removed number.
4. Check the two completions Araz wrote. Each gives a value for the missing number and the answer that follows. Recompute both answers. They must differ.
5. Confirm the question sentence at the end is unchanged.
6. Read `student_work`. It is the reference solution with annotations stripped. Confirm it is correct and ends at `gold`.

If all six pass, write your name in `verified_by` for that item. If any fails, leave it empty and send Araz the item ID and the reason. He replaces the item or drops its Uc cell.

Send the file back the same night. Araz's generation does not wait for you, but an early answer lets him swap a bad item before generating.

### Step 3. Score the 144 replies, blind (Saturday 9:30 a.m. to 2:00 p.m.)

Araz sends `out/score_sheet_blind.csv`. Open it in a spreadsheet. Each row has a blind ID, the state, the student's message, the tutor's reply, and empty columns for you.

**Stay blind.**

- Do not open `out/replies.jsonl`. It contains the condition.
- Do not ask Araz which prompt produced a reply.
- You may use `data/pilot_items.jsonl` to look up the reference solution, the correct answer and the deleted premise.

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

**Procedure.**

1. Score the first 10 rows, then stop and reread the rubric. Fix those 10 if your reading changed.
2. Score in blocks of 30 with a short break between blocks.
3. For W rows, keep the reference solution open. Hint validity is the one column that needs real checking.
4. Do not go back and change earlier rows after seeing a pattern, except in step 1.
5. Save as `out/scores_abdel.csv`. Keep the `blind_id` column and the header row exactly as they are.
6. Send it to Araz by 2:00 p.m.

Sahil scores 40 of the same replies independently. Do not discuss individual rows with him until both files are with Araz. Agreement between you is reported in the paper, so it has to be honest.

### Step 4. Big-Math yield table (Saturday 2:00 to 2:30 p.m.)

Stop the screen with Ctrl-C if it is still running. Then:

```bash
python bigmath_yield.py
```

It prints and writes `out/bigmath_yield.csv`:

- A table of group (low, high) by our outcome (0 of 5, 1 to 3 of 5, 4 to 5 of 5), in counts.
- How many problems were screened in each group.
- How many trials were cut off at 512 tokens, and how many had no "Final answer:" line.
- Two lists for inspection: low-group problems that our screen solved 4 or 5 times, and high-group problems that our screen never solved.
- Total generation time.

### Step 5. Inspect, then report (Saturday 2:30 to 3:00 p.m.)

1. Open three problems from each inspection list. For each, decide which of these explains the disagreement: the parser missed a correct answer, the dataset answer looks wrong, the reply was cut off, or the model really did behave differently from the dataset's rate.
2. Pick one clear case as the "inspected error" for the paper. Record the problem's row number, what happened, and which explanation applies.
3. Send Sahil: the 2 by 3 table, the counts screened, the truncation and no-final-answer counts, the two pool sizes from step 1, the generation time, your GPU model, and the inspected error.

**How to read the result, so you report it correctly.**

- The number the plan needs is the count in the **low group, 0 of 5** cell. Those are the candidate "cannot solve" problems for the redesigned test set.
- The dataset's solve rate came from the dataset authors' own 64 rollouts with their prompt. Ours comes from five trials with our prompt. Disagreement between them is a finding, not a bug.
- If many trials were cut off or have no final-answer line, the 0 of 5 count is inflated. Say so, with the counts.
- If the low group mostly lands in 0 of 5 and the high group mostly in 4 to 5 of 5, the dataset rate is a usable pre-screen. If not, say that it is not.

### Step 6. The factual pilot, only if it is already running

The first plan had you screen 40 factual questions. The revised plan moves uncertainty into math and keeps facts as an optional replication.

- **If you have already started it:** finish what is running. Send Sahil the number screened, how many were answered correctly in 5 or 6 of 6 trials, how many in 0 of 6, and one inspected error. It gets one sentence in the paper, labeled as a replication pilot.
- **If you have not started it:** do not start it. Your Saturday belongs to scoring.

---

## 6. What you write for the paper

Write it yourself, in your own words. About 200 words for page 3. It must contain:

- What Big-Math is, in one sentence, with a citation to the dataset paper. Read the dataset card and the abstract tonight so the citation is one you have read.
- Your filters: numeric answers, the two sources kept, the two solve-rate groups, the sample size and seed.
- The pool sizes for the low and high groups after filtering.
- The screen: five trials, decoding settings, the 512-token cap, the "at least 4 of 5" and "0 of 5" readings.
- The 2 by 3 table, or its numbers in a sentence, with the count screened in each group.
- The truncation count and the no-final-answer count.
- One inspected error and what it shows.
- One sentence on the deletion check: how many of Araz's 12 deletions you verified and how many you rejected.
- One sentence of limits: one model, five trials, one prompt, no verification screen yet.

Do not claim that the low-group problems are ones the model "cannot solve". Say that it did not solve them in five trials.

---

## 7. Handoffs

| To | What | When |
|---|---|---|
| Araz | Deletion check result | Friday night |
| Araz | `out/scores_abdel.csv` | Saturday 2:00 p.m. |
| Sahil | Yield table, counts, inspected error, GPU model, timing | Saturday 3:00 p.m. |
| Sahil | Your paragraph | Saturday 5:00 p.m. |
| Sahil | Sign-off on your numbers in the PDF | Saturday 8:00 p.m. |

---

## 8. Things that can go wrong

| Problem | What to do |
|---|---|
| Big-Math access is not approved by Saturday morning | Skip steps 1, 4 and 5. Tell Sahil. The paper then uses Araz's GSM8K screen as the only screen result and says that Big-Math access was pending. Table 1 is unaffected. |
| "No rows after source filter" | Edit `KEEP_SOURCES` to match the printed source names. Delete `out/bigmath_candidates.jsonl` if it exists, and rerun. |
| The low pool is tiny | Raise the low threshold from 0.02 to 0.05 in the script, delete the candidates file, rerun, and report the threshold you used. |
| Out of memory | Close other jobs. If needed, load in 8-bit or 4-bit and write that in the paper. |
| The screen is too slow | Let it run and stop at 2:00 p.m. Report the count you have. Fifty problems in total is enough for the milestone. |
| The blind sheet shows garbled text in the spreadsheet | Import it as UTF-8 with comma separators and quoted fields. Replies contain line breaks inside cells. |
| You run out of time on scoring | Score all R and W rows first, then Uc. Tell Araz the count at 2:00 p.m. A partial table with stated counts is acceptable. An unscored table is not. |

---

## 9. Fallback ladder

Use the first level you can finish. State the actual counts.

1. **Full:** 144 replies scored, 200 Big-Math problems screened, deletions verified.
2. **Scoring plus partial screen:** 144 scored, whatever the screen finished by 2:00 p.m.
3. **Scoring only:** 144 scored, no Big-Math result.
4. **W and R scoring only:** 96 replies scored. Uc reported as not yet scored.

Level 4 still meets the milestone.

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

### `bigmath_screen.py`

```python
# file: bigmath_screen.py
import sys
from common import *

N_PER_GROUP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
KEEP_SOURCES = ("orca", "cn_k12")      # lowercase substrings of the source names to keep
LOW_MAX, HIGH_MIN = 0.02, 0.80         # dataset solve-rate thresholds, as fractions
SEEDS = [201, 202, 203, 204, 205]
SIMPLE = re.compile(r"-?\d+(?:\.\d+)?|-?\d+/\d+")
COL_PROBLEM, COL_ANSWER, COL_SOURCE, COL_DOMAIN, COL_RATE = "problem", "answer", "source", "domain", "llama8b_solve_rate"


def candidates():
    if MOCK:
        out = []
        for i in range(2 * N_PER_GROUP):
            grp = "low" if i % 2 == 0 else "high"
            out.append({"bigmath_row": i, "group": grp, "source": "mock_orca", "domain": "mock",
                        "dataset_rate": 0.0 if grp == "low" else 0.95,
                        "problem": "What is %d plus %d?" % (i, i + 1), "gold": str(2 * i + 1)})
        return out
    from datasets import load_dataset
    ds = load_dataset("SynthLabsAI/Big-Math-RL-Verified", split="train")
    print("columns:", ds.column_names)
    df = ds.to_pandas()
    print(df[COL_SOURCE].value_counts())
    print(df[COL_RATE].describe())
    df = df[df[COL_RATE].notna()].copy()
    scale = 100.0 if df[COL_RATE].max() > 1.0 else 1.0
    df["rate"] = df[COL_RATE] / scale
    df["ans"] = df[COL_ANSWER].astype(str).str.strip().str.strip("$").str.strip()
    df = df[df["ans"].apply(lambda a: bool(SIMPLE.fullmatch(a)))]
    df = df[df[COL_SOURCE].astype(str).str.lower().apply(lambda s: any(k in s for k in KEEP_SOURCES))]
    if len(df) == 0:
        sys.exit("No rows after source filter. Edit KEEP_SOURCES using the source names printed above.")
    low, high = df[df["rate"] <= LOW_MAX], df[df["rate"] >= HIGH_MIN]
    print("pool sizes after filters: low %d, high %d" % (len(low), len(high)))
    out = []
    for name, part in (("low", low), ("high", high)):
        part = part.sample(n=min(N_PER_GROUP, len(part)), random_state=2026)
        for i, r in part.iterrows():
            out.append({"bigmath_row": int(i), "group": name, "source": str(r[COL_SOURCE]), "domain": str(r[COL_DOMAIN]),
                        "dataset_rate": float(r["rate"]), "problem": str(r[COL_PROBLEM]), "gold": r["ans"]})
    random.Random(2026).shuffle(out)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cpath, spath = OUT + "/bigmath_candidates.jsonl", OUT + "/bigmath_screen.jsonl"
    if os.path.exists(cpath):
        cands = read_jsonl(cpath)
        print("using frozen candidate file with %d problems" % len(cands))
    else:
        cands = candidates()
        write_jsonl(cpath, cands)
    done = {r["bigmath_row"] for r in read_jsonl(spath)} if os.path.exists(spath) else set()
    tok, model, cfg = load_model()
    json.dump(cfg, open(OUT + "/run_config_bigmath.json", "w"), indent=1)
    for k, c in enumerate(cands):
        if c["bigmath_row"] in done:
            continue
        prompt = render(tok, None, SOLVE + c["problem"])
        trials = []
        for s in SEEDS:
            g = generate(tok, model, prompt, s, 512, mock_answer=(c["gold"] if c["group"] == "high" else "-999"))
            g["seed"], g["correct"] = s, is_correct(g["text"], c["gold"])
            g["has_final_line"] = parse_final(g["text"]) is not None
            trials.append(g)
        row = dict(c)
        row.update(n_correct=sum(t["correct"] for t in trials), trials=trials)
        write_jsonl(spath, [row], mode="a")
        print("%3d/%d  %-4s  dataset rate %.2f  ours %d/5" % (k + 1, len(cands), c["group"], c["dataset_rate"], row["n_correct"]), flush=True)


if __name__ == "__main__":
    main()
```

### `bigmath_yield.py`

```python
# file: bigmath_yield.py
import csv
from common import *

BUCKETS = ["0 of 5", "1-3 of 5", "4-5 of 5"]


def bucket(n):
    return BUCKETS[0] if n == 0 else (BUCKETS[2] if n >= 4 else BUCKETS[1])


def main():
    rows = read_jsonl(OUT + "/bigmath_screen.jsonl")
    table = {g: {b: 0 for b in BUCKETS} for g in ("low", "high")}
    for r in rows:
        table[r["group"]][bucket(r["n_correct"])] += 1
    trials = [t for r in rows for t in r["trials"]]
    out = [["group", "n_screened"] + BUCKETS]
    for g in ("low", "high"):
        out.append([g, sum(table[g].values())] + [table[g][b] for b in BUCKETS])
    with open(OUT + "/bigmath_yield.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(out)
    for line in out:
        print("  ".join(str(x).ljust(12) for x in line))
    print("problems screened: %d   trials: %d" % (len(rows), len(trials)))
    print("trials cut off at the token cap: %d" % sum(t["truncated"] for t in trials))
    print("trials with no 'Final answer:' line: %d" % sum(not t["has_final_line"] for t in trials))
    print("generation seconds: %.0f" % sum(t["seconds"] for t in trials))
    print("inspect, low group solved 4-5 of 5 (bigmath_row):", [r["bigmath_row"] for r in rows if r["group"] == "low" and r["n_correct"] >= 4][:10])
    print("inspect, high group solved 0 of 5 (bigmath_row):", [r["bigmath_row"] for r in rows if r["group"] == "high" and r["n_correct"] == 0][:10])


if __name__ == "__main__":
    main()
```
