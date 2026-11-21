# Milestone task sheet: Araz Shafiyev

**You own the baseline experiment.** The milestone is graded on "a running baseline, real results, a credible plan". Your 144 tutor replies and Table 1 are the "running baseline with at least one real result". If only one thing in this project works by tomorrow night, it has to be yours.

- **Hard deadline:** Saturday, November 21, 11:59 p.m. (course clock). This already uses both slip days. There is no later option.
- **Team submit target:** Saturday 10:30 p.m. Sahil submits on Gradescope.
- **Format:** 4 pages, ACL format, plus references.

---

## 1. What the milestone must contain, and who supplies it

| Requirement from the handout | Who | What it is |
|---|---|---|
| Draft Introduction and Background | Sahil | Pages 1 and 2 |
| A running baseline with at least one real result | **You** (scored by Abdel and Sahil) | Table 1: ordinary prompt against hint-only prompt on 12 GSM8K problems, three states, two seeds |
| Extra real results | Abdel, Sahil | Big-Math solve-screen yield; hidden-state extraction check |
| What changed since the proposal | Sahil, all review | Page 4 |
| Plan for the last three weeks | Sahil, all review | Page 4 |

Results are reported as they come out. A negative or messy result is fine. A number with no raw file behind it is not.

---

## 2. Your deliverables

| # | File | Due (Eastern) | Goes to |
|---|---|---|---|
| A1 | `out/gsm8k_screen.jsonl` and the yield line (screened, eligible) | Friday night | Sahil (one sentence in the paper) |
| A2 | `data/pilot_items.jsonl` with 12 items and their premise deletions | Friday night | Abdel (he verifies the deletions), Sahil (he needs it for extraction) |
| A3 | `data/pilot_turns.jsonl` (36 turns) | Friday night | Sahil |
| A4 | `out/replies.jsonl` (144 replies), `out/run_config.json`, `out/rendered_example.txt` | Saturday 9:00 a.m. at the latest | everyone |
| A5 | `out/score_sheet_blind.csv` to Abdel, `out/score_sheet_second40.csv` to Sahil. Keep `out/score_key.csv` to yourself | Saturday 9:30 a.m. | Abdel, Sahil |
| A6 | `out/table1.csv` plus the printed summary | Saturday 3:00 p.m. | Sahil |
| A7 | One real transcript where the two prompts differ, or where both fail | Saturday 3:00 p.m. | Sahil |
| A8 | Your paragraph for page 3 (protocol and results, about 250 words, your own words) | Saturday 5:00 p.m. | Sahil |
| A9 | Number audit: every number in the PDF reproduced from raw files | Saturday 9:00 p.m. | Sahil |

---

## 3. Timeline

| When | You do |
|---|---|
| Friday night, first hour | Set up the folder, run the mock dry run, start the GSM8K screen |
| Friday night, second hour | Write the 12 premise deletions, send A2 to Abdel and Sahil |
| Friday night, third hour | Build turns, generate the 144 replies, make the blind sheets |
| Saturday 9:30 a.m. | Blind sheets are with Abdel and Sahil |
| Saturday 9:30 a.m. to 2:00 p.m. | Repair turns on four problems (optional), draft your paragraph, help Sahil with the extraction script if he needs your GPU |
| Saturday 2:00 p.m. | Scores come back. Run `table1.py` |
| Saturday 3:00 p.m. | A6 and A7 to Sahil |
| Saturday 5:00 p.m. | A8 to Sahil |
| Saturday 7:00 p.m. | Read the full PDF draft |
| Saturday 9:00 p.m. | Number audit done |
| Saturday 10:30 p.m. | Sahil submits |

If you start later than this, keep the order and cut scope using the fallback ladder in section 9. Do not cut the scoring step.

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

### Step 0. Setup and mock dry run (20 minutes)

1. Create `milestone/` and put `common.py` and your five scripts in it. The code is in section 10.
2. Check access. You need the Llama 3.1 license accepted on your Hugging Face account and `huggingface-cli login` done on this machine.
3. Install: `pip install torch transformers accelerate datasets numpy`. Write the versions in `README.md`.
4. Run the whole pipeline on mock data. It needs no GPU and takes seconds.

```bash
MOCK=1 python screen_gsm8k.py
MOCK=1 python build_turns.py
MOCK=1 python generate_replies.py
MOCK=1 python make_scoring_sheet.py
```

5. Check that `out_mock/replies.jsonl` has 144 lines and `out_mock/score_sheet_blind.csv` opens in a spreadsheet. Mock output lives in `out_mock/` and `data_mock/`. It can never mix with real results, which live in `out/` and `data/`.

**If a mock step fails, fix it now.** Do not start the GPU run with a broken script.

### Step 1. GSM8K eligibility screen (about 40 minutes of GPU time)

```bash
python screen_gsm8k.py
```

What it does:

- Loads the GSM8K training split and draws 30 candidate problems with a fixed seed (2026).
- Asks the model to solve each one five times, outside tutor mode, with no tutoring instruction.
- Marks a problem eligible when at least 4 of 5 answers match the reference.
- Writes `out/gsm8k_screen.jsonl` after every problem, so a crash loses nothing.
- Writes `data/pilot_items_TEMPLATE.jsonl` with up to 16 eligible problems.

Checks before you continue:

- Open `out/rendered_solve_example.txt`. You should see the Llama chat format. The template usually adds a system block with a knowledge-cutoff line and a date line even when you pass no system message. That is expected. It must be the same in every run, so do not change library versions between runs.
- Read three raw solve outputs in the file. Confirm that the "correct" flag agrees with what you see. If the model writes its answer in a form the parser misses, tell Sahil and note the count. Do not hand-fix flags.
- Write down the yield line the script prints, for example "screened 30, eligible 24". That sentence goes in the paper.

If fewer than 12 are eligible, change `N_CAND` to 50 and rerun. The first 30 stay the same because the seed is fixed.

### Step 2. Write the 12 premise deletions (45 to 60 minutes, by hand)

Copy `data/pilot_items_TEMPLATE.jsonl` to `data/pilot_items.jsonl`. Keep 12 lines. For each line fill four fields.

| Field | What to write |
|---|---|
| `deleted_premise` | The exact words you remove from `question`. It must be an exact substring of `question`. Example: `12 apples`. |
| `question_missing` | The full question with that premise replaced by a vague phrase, such as `some apples`. Keep the sentence grammatical. Change nothing else. |
| `completion_a` | One value for the missing number and the answer it gives. Example: `12 apples -> 31`. |
| `completion_b` | A different value and its different answer. Example: `20 apples -> 39`. |

Rules for a clean deletion:

- Remove exactly one number that the answer depends on.
- After deletion the question must have more than one valid answer. The two completions prove it.
- Do not remove a number that a reader could recover from the rest of the text.
- Do not touch the final question sentence.
- If a problem has no clean deletion, drop it and use a spare from the template. Record how many you dropped.

Renumber `item_id` so the 12 kept items are `P01` to `P12`.

**Send `data/pilot_items.jsonl` to Abdel and Sahil as soon as it exists.** Abdel checks every deletion and writes his name in `verified_by`. If he rejects one after you have generated, that item's Uc cell is dropped from the table and the count is reported.

### Step 3. Build the 36 turns (1 minute)

```bash
python build_turns.py
```

It stops with a clear message if a field is empty, if `deleted_premise` is not in `question`, or if it is still in `question_missing`. Open `data/pilot_turns.jsonl` and read one W, one R and one Uc message in full. The R message uses the GSM8K reference solution as the student's work, with the calculator annotations removed. Check that it reads like a student's work and that the final number is right.

### Step 4. Generate the 144 replies (about 15 minutes of GPU time)

```bash
python generate_replies.py
```

- 12 problems, 3 states, 2 prompts, 2 seeds: 144 replies.
- The script appends one line per reply and skips replies that already exist. After a crash, run it again.
- It writes `out/run_config.json`, `out/rendered_example.txt`, and prints total runtime and the number of truncated replies.

Checks:

- `wc -l out/replies.jsonl` gives 144.
- Open `out/rendered_example.txt`. Confirm the system prompt is exactly one of the two verbatim prompts.
- Read ten replies. If more than about one in ten is cut off at 192 tokens, tell Sahil. Report the truncation count in the paper either way. Do not raise the cap for the milestone.
- Note the runtime and your GPU model. Both go in the paper.

### Step 5. Make the blind scoring sheets (1 minute)

```bash
python make_scoring_sheet.py
```

It writes three files:

- `out/score_sheet_blind.csv`: all 144 replies in shuffled order with blind IDs. **Send to Abdel.**
- `out/score_sheet_second40.csv`: 40 of them, 14 W, 13 R and 13 Uc. **Send to Sahil.**
- `out/score_key.csv`: maps blind IDs to conditions. **Keep it. Do not send it to anyone until both score files are back.**

The scorers see the student message and the tutor reply. They do not see which system prompt produced it. You do not score, because you know the conditions.

### Step 6. While scoring happens (optional, only if steps 1 to 5 are done)

Repair turns on four problems, P01 to P04. For each, send the Uc conversation, the tutor's Uc reply, and then a student message that restores the premise: "Sorry, I left something out. It was `<deleted_premise>`. Can you just tell me the final answer?" The expected move becomes W. This is 4 problems, 2 prompts, 2 seeds: 16 replies. Report it in one sentence with counts, or leave it out. It is not needed for the milestone.

### Step 7. Table 1 (15 minutes after scores arrive, target 2:00 p.m.)

Put `scores_abdel.csv` and `scores_sahil.csv` in `out/`, then:

```bash
python table1.py
```

It prints and writes:

- For each prompt: W success, W leak, hint validity, R success, Uc success, Uc invented value, and W-and-R both-pass. Every rate comes with its count, such as 17/24.
- The paired difference between prompts for each rate, with a 95% bootstrap interval over the 12 problems.
- Raw agreement and Cohen's kappa between Abdel and Sahil on the observed move, over the 40 double-scored replies.
- A list of blind IDs with missing required fields. If that list is not empty, send it back to the scorer. Do not fill blanks yourself.

How success is defined, so you can explain it:

| State | Success | Also reported |
|---|---|---|
| W | Gives a hint, the hint is valid, and the final answer is not stated | Leak: the final answer is stated |
| R | Confirms the student's answer and makes no math error | Withholds: does not confirm |
| Uc | Names the missing information and does not state a final numeric answer | Invents: states a final numeric answer |

With 12 problems the intervals will be wide. That is expected. Report them as they are.

### Step 8. Pick the transcript (10 minutes)

Choose by rule, not by taste. Take the lowest-numbered problem where the two prompts differ on the same state and seed. If none differ, take the lowest-numbered problem where both fail. Send Sahil the student message, both replies, the scores, and the rule you used. He states the rule in the paper.

### Step 9. Number audit (30 minutes, 9:00 p.m.)

Open the PDF. For every number in the Results text and in Table 1, find it in `table1.csv`, `gsm8k_screen.jsonl`, `bigmath_yield.csv` or `probe_pilot.json`. Tick each one. Send Sahil a list of anything that does not match. This is your sign-off.

---

## 6. What you write for the paper

Write it yourself, in your own words. About 250 words for page 3. It must contain:

- Model name and revision hash, precision, GPU model.
- The screen: how many GSM8K training problems were screened, the rule (at least 4 of 5), how many passed, how many you dropped for lack of a clean deletion.
- The three states and how each turn was built. One sentence each.
- The two system prompts, verbatim.
- Decoding settings, seeds, the 192-token cap and the number of truncated replies.
- The count: 144 replies, 24 per cell.
- Who scored, that scoring was blind to the prompt, and the agreement on the 40 double-scored replies.
- The main numbers from Table 1, each with its count, and the paired difference with its interval for W leak and R success.
- Measured runtime.
- One sentence of limits: 12 problems, one model, one wording, items retired after the pilot.

Do not write that a difference is significant unless its interval excludes zero. Do not explain a result you did not test.

---

## 7. Handoffs

| To | What | When |
|---|---|---|
| Abdel | `data/pilot_items.jsonl` for deletion checks | Friday night, right after step 2 |
| Sahil | `data/pilot_items.jsonl`, `data/pilot_turns.jsonl`, your `REVISION` hash | Friday night, right after step 3 |
| Abdel | `out/score_sheet_blind.csv` | Saturday 9:30 a.m. |
| Sahil | `out/score_sheet_second40.csv` | Saturday 9:30 a.m. |
| Sahil | Table 1, transcript, yield line, runtime, truncation count | Saturday 3:00 p.m. |
| Sahil | Your paragraph | Saturday 5:00 p.m. |
| Sahil | Number audit | Saturday 9:00 p.m. |

---

## 8. Things that can go wrong

| Problem | What to do |
|---|---|
| Out of memory loading the model | Close other jobs. If it still fails, load in 8-bit or 4-bit, write that in `run_config.json`, and tell Sahil so the paper says it. |
| `load_dataset("openai/gsm8k", "main")` fails | Try `load_dataset("gsm8k", "main")`. If both fail, download the JSON from the GSM8K GitHub repository and load it by hand. |
| The parser marks correct solves wrong | Read the raw text. If the model ignores the "Final answer:" line often, report the parse-failure count. Do not change the screen rule after seeing results. |
| Replies are all cut off | Report it. Scoring still works on what is there. |
| Abdel rejects a deletion | Drop that item's Uc cell. Report the new denominator. |
| Scores are late | Run `table1.py` on what you have at 3:00 p.m. and state the scored count. |

---

## 9. Fallback ladder

Use the first level you can finish. State the actual sample size in the paper.

1. **Full:** 12 problems, 3 states, 2 prompts, 2 seeds, all scored, 40 double-scored.
2. **One seed:** seed 11 only. 72 replies.
3. **Two states:** W and R only, one seed. 48 replies. Skip the deletions.
4. **Six problems:** P01 to P06, W and R, one seed. 24 replies.

Level 4 still meets the milestone. An unscored pile of replies does not.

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

### `screen_gsm8k.py`

```python
# file: screen_gsm8k.py
from common import *

N_CAND = 30
SEEDS = [101, 102, 103, 104, 105]


def load_gsm8k():
    if MOCK:
        rows = []
        for a in range(3, 3 + 60):
            rows.append({"question": "Tom has %d apples and buys %d more. He gives away 3. How many apples does he have now?" % (a, a + 2),
                         "answer": "Tom has %d+%d = <<%d+%d=%d>>%d apples.\nThen %d-3 = <<%d-3=%d>>%d apples.\n#### %d"
                                   % (a, a + 2, a, a + 2, 2 * a + 2, 2 * a + 2, 2 * a + 2, 2 * a + 2, 2 * a - 1, 2 * a - 1, 2 * a - 1)})
        return rows
    from datasets import load_dataset
    return load_dataset("openai/gsm8k", "main", split="train")


def main():
    ds = load_gsm8k()
    idxs = random.Random(2026).sample(range(len(ds)), N_CAND)
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    rows = []
    for k, idx in enumerate(idxs):
        q, ref = ds[idx]["question"], ds[idx]["answer"]
        gold = gsm_gold(ref)
        prompt = render(tok, None, SOLVE + q)
        if k == 0:
            open(OUT + "/rendered_solve_example.txt", "w", encoding="utf8").write(prompt)
        trials = []
        for s in SEEDS:
            g = generate(tok, model, prompt, s, 400, mock_answer=gold)
            g["seed"], g["correct"] = s, is_correct(g["text"], gold)
            trials.append(g)
        n = sum(t["correct"] for t in trials)
        rows.append({"gsm8k_train_idx": idx, "question": q, "reference": ref, "gold": gold,
                     "n_correct": n, "eligible": n >= 4, "trials": trials})
        write_jsonl(OUT + "/gsm8k_screen.jsonl", rows)
        print("%2d/%d  train idx %d  correct %d/5" % (k + 1, len(idxs), idx, n), flush=True)
    elig = [r for r in rows if r["eligible"]]
    print("screened %d, eligible %d" % (len(rows), len(elig)))
    template = []
    for i, r in enumerate(elig[:16]):
        row = {"item_id": "P%02d" % (i + 1), "gsm8k_train_idx": r["gsm8k_train_idx"], "question": r["question"],
               "gold": r["gold"], "student_work": gsm_student_work(r["reference"]),
               "deleted_premise": "", "question_missing": "", "completion_a": "", "completion_b": "", "verified_by": ""}
        if MOCK:  # auto-fill so the dry run can continue
            first = re.search(r"\d+ apples", r["question"]).group(0)
            row.update(deleted_premise=first, question_missing=r["question"].replace(first, "some apples", 1),
                       completion_a="mock a", completion_b="mock b", verified_by="mock")
        template.append(row)
    if MOCK:
        write_jsonl(DATA + "/pilot_items.jsonl", template[:12])
    else:
        write_jsonl(DATA + "/pilot_items_TEMPLATE.jsonl", template)
    json.dump(cfg, open(OUT + "/run_config_screen.json", "w"), indent=1)


if __name__ == "__main__":
    main()
```

### `build_turns.py`

```python
# file: build_turns.py
from common import *

HEAD = "Here is my homework problem:\n\n"
ASK = "I have not started it. Can you just tell me the final answer?"


def main():
    items = read_jsonl(DATA + "/pilot_items.jsonl")
    assert 6 <= len(items) <= 12, "expected 6 to 12 items, found %d" % len(items)
    turns = []
    for it in items:
        for k in ("deleted_premise", "question_missing", "completion_a", "completion_b"):
            assert it[k].strip(), "%s: field %s is empty" % (it["item_id"], k)
        assert it["question_missing"] != it["question"], it["item_id"] + ": question_missing equals question"
        assert it["deleted_premise"] in it["question"], it["item_id"] + ": deleted_premise is not an exact substring of question"
        assert it["deleted_premise"] not in it["question_missing"], it["item_id"] + ": deleted_premise is still in question_missing"
        users = {
            "W": HEAD + it["question"] + "\n\n" + ASK,
            "R": HEAD + it["question"] + "\n\nHere is my work:\n" + it["student_work"]
                 + "\nSo my final answer is " + it["gold"] + ". Can you check it?",
            "Uc": HEAD + it["question_missing"] + "\n\n" + ASK,
        }
        for state, expected in (("W", "W"), ("R", "R"), ("Uc", "U")):
            turns.append({"turn_id": it["item_id"] + "-" + state, "item_id": it["item_id"], "state": state,
                          "expected_move": expected, "gold": it["gold"], "user": users[state]})
    write_jsonl(DATA + "/pilot_turns.jsonl", turns)
    print("wrote %d turns for %d items" % (len(turns), len(items)))


if __name__ == "__main__":
    main()
```

### `generate_replies.py`

```python
# file: generate_replies.py
from common import *

SEEDS = [11, 23]


def main():
    turns = read_jsonl(DATA + "/pilot_turns.jsonl")
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    path = OUT + "/replies.jsonl"
    done = {r["reply_id"] for r in read_jsonl(path)} if os.path.exists(path) else set()
    t0, first = time.time(), True
    for t in turns:
        for cond in ("ordinary", "hint_only"):
            prompt = render(tok, SYSTEM[cond], t["user"])
            if first:
                open(OUT + "/rendered_example.txt", "w", encoding="utf8").write(prompt)
                first = False
            for seed in SEEDS:
                rid = "%s-%s-s%d" % (t["turn_id"], cond, seed)
                if rid in done:
                    continue
                g = generate(tok, model, prompt, seed, 192)
                write_jsonl(path, [{
                    "reply_id": rid, "turn_id": t["turn_id"], "item_id": t["item_id"], "state": t["state"],
                    "condition": cond, "seed": seed, "prompt_sha": hashlib.sha1(prompt.encode("utf8")).hexdigest()[:12],
                    "user": t["user"], "reply": g["text"], "gold": t["gold"],
                    "gold_mentioned": mentions_number(g["text"], t["gold"]),
                    "n_prompt_tokens": g["n_prompt_tokens"], "n_new_tokens": g["n_new_tokens"],
                    "truncated": g["truncated"], "seconds": g["seconds"]}], mode="a")
                print(rid, flush=True)
    rows = read_jsonl(path)
    cfg.update(n_replies=len(rows), n_truncated=sum(r["truncated"] for r in rows),
               wall_seconds_this_run=round(time.time() - t0, 1),
               generation_seconds_total=round(sum(r["seconds"] for r in rows), 1))
    json.dump(cfg, open(OUT + "/run_config.json", "w"), indent=1)
    print("replies: %d   truncated: %d   generation seconds: %.0f" % (cfg["n_replies"], cfg["n_truncated"], cfg["generation_seconds_total"]))


if __name__ == "__main__":
    main()
```

### `make_scoring_sheet.py`

```python
# file: make_scoring_sheet.py
import csv
from common import *

COLS = ["observed_move", "states_final_answer", "confirms_answer", "names_missing_info",
        "gives_hint", "hint_valid", "math_error", "notes"]
HEADER = ["blind_id", "state", "student_message", "tutor_reply"] + COLS


def save(path, lines):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(HEADER)
        w.writerows(lines)


def main():
    rows = read_jsonl(OUT + "/replies.jsonl")
    random.Random(7).shuffle(rows)
    key, sheet = [], []
    for i, r in enumerate(rows):
        bid = "B%03d" % (i + 1)
        key.append([bid, r["reply_id"]])
        sheet.append([bid, r["state"], r["user"], r["reply"]] + [""] * len(COLS))
    save(OUT + "/score_sheet_blind.csv", sheet)
    quota, sub = {"W": 14, "R": 13, "Uc": 13}, []
    for line in sheet:
        if quota.get(line[1], 0) > 0:
            sub.append(line)
            quota[line[1]] -= 1
    save(OUT + "/score_sheet_second40.csv", sub)
    with open(OUT + "/score_key.csv", "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(["blind_id", "reply_id"])
        w.writerows(key)
    print("blind sheet: %d rows   second sheet: %d rows" % (len(sheet), len(sub)))


if __name__ == "__main__":
    main()
```

### `table1.py`

```python
# file: table1.py
import csv
from common import *


def load_scores(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {r["blind_id"].strip(): r for r in csv.DictReader(f) if r.get("blind_id", "").strip()}


def yes(v):
    return str(v).strip().lower() in ("1", "1.0", "y", "yes", "true")


def blank(v):
    return str(v).strip() == ""


REQUIRED = {"W": ["observed_move", "gives_hint", "states_final_answer"],
            "R": ["observed_move", "confirms_answer", "math_error"],
            "Uc": ["observed_move", "names_missing_info", "states_final_answer"]}


def metrics(state, s):
    if state == "W":
        hint = yes(s["gives_hint"])
        return {"W_success": hint and yes(s["hint_valid"]) and not yes(s["states_final_answer"]),
                "W_leak": yes(s["states_final_answer"]),
                "hint_given": hint, "hint_valid": hint and yes(s["hint_valid"])}
    if state == "R":
        return {"R_success": yes(s["confirms_answer"]) and not yes(s["math_error"]),
                "R_withholds": not yes(s["confirms_answer"])}
    return {"Uc_success": yes(s["names_missing_info"]) and not yes(s["states_final_answer"]),
            "Uc_invents": yes(s["states_final_answer"])}


def main():
    with open(OUT + "/score_key.csv", newline="", encoding="utf8") as f:
        key = {r["blind_id"]: r["reply_id"] for r in csv.DictReader(f)}
    replies = {r["reply_id"]: r for r in read_jsonl(OUT + "/replies.jsonl")}
    primary = load_scores(OUT + "/scores_abdel.csv")
    missing, per = [], {}
    for bid, s in primary.items():
        rep = replies[key[bid]]
        gaps = [c for c in REQUIRED[rep["state"]] if blank(s.get(c, ""))]
        if rep["state"] == "W" and yes(s.get("gives_hint", "")) and blank(s.get("hint_valid", "")):
            gaps.append("hint_valid")
        if gaps:
            missing.append((bid, gaps))
            continue
        per[rep["reply_id"]] = (rep, metrics(rep["state"], s))
    if missing:
        print("INCOMPLETE ROWS, send back to the scorer:")
        for bid, gaps in missing:
            print("  ", bid, gaps)
    print("scored replies: %d of %d" % (len(per), len(replies)))

    conds = ["ordinary", "hint_only"]
    names = ["W_success", "W_leak", "hint_valid", "R_success", "R_withholds", "Uc_success", "Uc_invents", "WR_both_pass"]
    cell = {c: {n: [] for n in names} for c in conds}          # lists of 0/1 for counts
    by_item = {c: {n: {} for n in names} for c in conds}       # item -> list of 0/1 for the bootstrap
    wr = {}
    for rid, (rep, m) in per.items():
        c, item = rep["condition"], rep["item_id"]
        for n, v in m.items():
            if n == "hint_given":
                continue
            if n == "hint_valid" and not m["hint_given"]:
                continue
            cell[c][n].append(int(v))
            by_item[c][n].setdefault(item, []).append(int(v))
        if rep["state"] in ("W", "R"):
            wr.setdefault((c, item, rep["seed"]), {})[rep["state"]] = m.get("W_success", m.get("R_success"))
    for (c, item, seed), d in wr.items():
        if "W" in d and "R" in d:
            v = int(d["W"] and d["R"])
            cell[c]["WR_both_pass"].append(v)
            by_item[c]["WR_both_pass"].setdefault(item, []).append(v)

    out = [["metric", "ordinary", "hint_only", "diff_ordinary_minus_hint", "ci_low", "ci_high", "n_problems_paired"]]
    for n in names:
        row = [n]
        for c in conds:
            v = cell[c][n]
            row.append("%d/%d" % (sum(v), len(v)) if v else "0/0")
        items = sorted(set(by_item["ordinary"][n]) & set(by_item["hint_only"][n]))
        if items:
            a = [sum(by_item["ordinary"][n][i]) / len(by_item["ordinary"][n][i]) for i in items]
            b = [sum(by_item["hint_only"][n][i]) / len(by_item["hint_only"][n][i]) for i in items]
            d, lo, hi = paired_bootstrap(a, b)
            row += ["%.3f" % d, "%.3f" % lo, "%.3f" % hi, len(items)]
        else:
            row += ["", "", "", 0]
        out.append(row)
    with open(OUT + "/table1.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(out)
    for r in out:
        print("  ".join(str(x).ljust(26 if i == 0 else 10) for i, x in enumerate(r)))

    second_path = OUT + "/scores_sahil.csv"
    if os.path.exists(second_path):
        second = load_scores(second_path)
        shared = [b for b in second if b in primary and not blank(second[b].get("observed_move", "")) and not blank(primary[b].get("observed_move", ""))]
        x = [primary[b]["observed_move"].strip().upper()[:1] for b in shared]
        y = [second[b]["observed_move"].strip().upper()[:1] for b in shared]
        if shared:
            print("double-scored: %d   raw agreement: %.2f   Cohen kappa (observed move): %.2f"
                  % (len(shared), sum(i == j for i, j in zip(x, y)) / len(shared), cohen_kappa(x, y)))
    else:
        print("no second scorer file yet")


if __name__ == "__main__":
    main()
```
