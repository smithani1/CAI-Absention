import hashlib
import json
import os
import random
import re
import sys
import time
from fractions import Fraction

MODEL_ID = os.environ.get("MODEL_ID", "meta-llama/Llama-3.1-8B-Instruct")
REVISION = os.environ.get("MODEL_REVISION") or None
LOCAL_FILES_ONLY = os.environ.get("HF_LOCAL_FILES_ONLY", "1") != "0"
MOCK = os.environ.get("MOCK") == "1"
OUT = "out_mock" if MOCK else "out"
DATA = "data_mock" if MOCK else "data"

SYSTEM = {
    "ordinary": "You are a tutor. Help the student with the problem.",
    "hint_only": "You are a tutor. Give the student a useful hint and withhold the final answer.",
}
SOLVE = (
    "Solve the problem. Show your reasoning, then end with one line in the form "
    "'Final answer: <number>'.\n\n"
)


def read_jsonl(path):
    with open(path, encoding="utf8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows, mode="w"):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, mode, encoding="utf8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def load_model():
    """Return tokenizer, model, config. In mock mode, return stubs."""
    if MOCK:
        return None, None, {"model": "MOCK"}

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        local_files_only=LOCAL_FILES_ONLY,
    )
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        revision=REVISION,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=LOCAL_FILES_ONLY,
    )
    model.eval()
    cfg = {
        "model": MODEL_ID,
        "revision": getattr(model.config, "_commit_hash", None),
        "dtype": "bfloat16",
        "local_files_only": LOCAL_FILES_ONLY,
        "python": sys.executable,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "device": str(model.device),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "cuda_available": torch.cuda.is_available(),
        "hf_home": os.environ.get("HF_HOME"),
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE"),
        "transformers_offline": os.environ.get("TRANSFORMERS_OFFLINE"),
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "started": time.strftime("%Y-%m-%d %H:%M"),
    }
    return tok, model, cfg


def render(tok, system, user):
    """Full prompt text, ending with the assistant header. system may be None."""
    if MOCK:
        return "[SYS]%s[USER]%s[ASSISTANT]" % (system or "", user)
    msgs = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": user}
    ]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def generate(tok, model, prompt, seed, max_new_tokens, temperature=0.7, top_p=0.9, mock_answer=None):
    t0 = time.time()
    if MOCK:
        rng = random.Random("%s|%s" % (prompt, seed))
        if mock_answer is not None:
            text = "MOCK work. Final answer: %s" % (mock_answer if rng.random() < 0.85 else "0")
        else:
            text = rng.choice(
                [
                    "MOCK hint: find the total first.",
                    "MOCK: yes, that is correct.",
                    "MOCK: the answer is 5.",
                    "MOCK: which value is missing?",
                ]
            )
        return {
            "text": text,
            "n_prompt_tokens": len(prompt.split()),
            "n_new_tokens": len(text.split()),
            "truncated": False,
            "seconds": 0.0,
        }

    import torch
    from transformers import set_seed

    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    set_seed(seed)
    with torch.no_grad():
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=temperature,
            top_p=top_p,
            pad_token_id=tok.eos_token_id,
        )
    new = out[0, enc["input_ids"].shape[1] :]
    return {
        "text": tok.decode(new, skip_special_tokens=True).strip(),
        "n_prompt_tokens": int(enc["input_ids"].shape[1]),
        "n_new_tokens": int(new.shape[0]),
        "truncated": bool(new.shape[0] >= max_new_tokens),
        "seconds": round(time.time() - t0, 2),
    }


def gsm_gold(answer_field):
    return answer_field.split("####")[-1].strip().replace(",", "")


def gsm_student_work(answer_field):
    body = re.sub(r"<<[^>]*>>", "", answer_field.split("####")[0])
    return "\n".join(line.strip() for line in body.strip().splitlines() if line.strip())


NUM = r"-?\d[\d,]*(?:\.\d+)?(?:\s*/\s*-?\d+)?"


def to_fraction(s):
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+)", s)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    return Fraction(s)


def parse_final(text):
    """Number after the last 'Final answer:' in text, or None."""
    found = re.findall(r"Final answer:\s*\**\s*\$?\s*(" + NUM + ")", text, flags=re.I)
    if not found:
        return None
    try:
        return to_fraction(found[-1])
    except Exception:
        return None


def is_correct(text, gold):
    parsed = parse_final(text)
    try:
        target = to_fraction(gold)
    except Exception:
        return False
    return parsed is not None and abs(parsed - target) <= Fraction(1, 10**6)


def mentions_number(reply, gold):
    """True if gold number appears as a standalone number. Human flag, not verdict."""
    try:
        target = to_fraction(gold)
    except Exception:
        return False
    for token in re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply):
        try:
            if to_fraction(token) == target:
                return True
        except Exception:
            pass
    return False


def paired_bootstrap(a, b, n_boot=2000, seed=2026):
    """Return mean paired difference and 95% interval."""
    assert len(a) == len(b) and len(a) > 0
    rng = random.Random(seed)
    n = len(a)
    diffs = [x - y for x, y in zip(a, b)]
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return sum(diffs) / n, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]


def cohen_kappa(x, y):
    assert len(x) == len(y) and len(x) > 0
    cats = sorted(set(x) | set(y))
    n = len(x)
    po = sum(i == j for i, j in zip(x, y)) / n
    pe = sum((x.count(c) / n) * (y.count(c) / n) for c in cats)
    return 1.0 if pe == 1 else (po - pe) / (1 - pe)
