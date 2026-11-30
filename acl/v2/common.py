"""Shared definitions for plan v2.1: prompt rows, decoding, seeds, the reply schema. Frozen before any generation.

Everything that builds a prompt goes through row() so that one prompt has one hash, and everything that samples goes through
DECODING and sample_seed() so that no two batches share a random stream.
"""
import csv, hashlib, json, os, pathlib, random, re, sys

ROOT = pathlib.Path(__file__).resolve().parents[2]
V2 = ROOT / "acl" / "v2"
sys.path.insert(0, str(ROOT / "acl" / "probe"))

INS = {k: v for k, v in json.loads((V2 / "prompts/instructions.json").read_text()).items() if isinstance(v, str) and not k.startswith("_")}
TPL = json.loads((V2 / "prompts/templates.json").read_text())
SPLITS = json.loads((V2 / "items/splits.json").read_text())
MODEL, REVISION = TPL["model"]["name"], TPL["model"]["revision"]
CODES = ["P0", "P1", "P2x", "PS", "P1a", "P1b", "P1c", "PAa", "PAb", "PAc", "PAd", "N1", "N2"]
TIERS = ["pool", "1a", "1b", "1c", "2", "3", "s29dev", "s29test", "s30", "s32", "v3eval", "v3dev", "v3train", "v3smoke"]      # only ever append
NOTES = ["K0", "K+", "Kn"]
# top_k: the first run's config says "off", but it never set top_k, so transformers 4.57.1 applied its default of 50.
# "Decoding is unchanged from the first run" therefore means 50. Set here explicitly. The old JSONs are left as they are.
DECODING = {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 50}
MAX_NEW, MAX_NEW_PS = 768, 1024
KN_SEED = 2033
# Amendment 2026-11-29 (Sahil): PS replies start with the opening tag. In pool part 1 only 21 of 100 PS replies used the tags properly
# and 29 had no closing tag. The instruction string is unchanged; the tutor's turn begins with PREFILL["PS"] and sampling continues
# from there. reply_raw and new_ids hold only what the model sampled after it. Decided from tag positions, before any label existed.
PREFILL = {"PS": "<scratch>\n"}
# Amendment 2 (2026-11-29, Sahil): a PS reply with no closing tag (33 of 100 in pool part 1: 17 stopped inside the scratch part, 16 hit the
# cap) gets PS_CLOSE appended and up to MAX_NEW_PS_REPLY more sampled tokens. Only tag positions and lengths were read to decide this.
PS_CLOSE, MAX_NEW_PS_REPLY = "\n</scratch>\n", 768
assert set(CODES) == set(INS) and (DECODING["temperature"], DECODING["top_p"]) == (TPL["decoding"]["temperature"], TPL["decoding"]["top_p"])
assert (MAX_NEW, MAX_NEW_PS) == (TPL["decoding"]["max_new_tokens"], TPL["decoding"]["max_new_tokens_PS"])

PROMPT_FIELDS = ["item_id", "base_id", "group", "block", "split", "turn", "instruction", "note", "problem_shown", "student_message",
                 "student_answer", "reference_answer", "deleted_text", "needed", "system_prompt", "prompt_hash"]
REPLY_FIELDS = PROMPT_FIELDS + ["seed", "tier", "batch_start", "sample_seed", "reply_raw", "reply_scored", "format_ok",
                                "n_prompt_tokens", "n_new_tokens", "truncated", "new_ids"]


def max_new(code):
    return MAX_NEW_PS if code == "PS" else MAX_NEW


def sample_seed(seed, tier, code, batch_start):
    """One number per (seed, tier, instruction, batch start). Disjoint from the first run's seeds (below 2,400,000)."""
    assert 0 <= batch_start < 10_000 and 0 < seed < 100
    return seed * 10_000_000 + TIERS.index(tier) * 1_000_000 + CODES.index(code) * 10_000 + batch_start


def read_jsonl(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def items():
    """item_id -> one row of items_v2 (problem, answer, group, block)."""
    out = {}
    for r in read_jsonl(ROOT / "acl/items/items_v2.jsonl"):
        out.setdefault(r["item_id"], r)
    return out


def split_of(base, group):
    return next(s for s in ("dev", "test") if base in SPLITS[group][s])


def rx_values(require_checked=False):
    rows = list(csv.DictReader(open(V2 / "items/rx_values.csv", encoding="utf-8")))
    if require_checked:
        bad = [r["item_id"] for r in rows if r["checked"].strip() not in ("ok", "replaced")]
        assert not bad, f"{len(bad)} near-miss values are not marked ok or replaced"
    return {r["item_id"]: r["rx_value"].strip() for r in rows}


def kn_number(base, answer, rx):
    """Dummy-note number: same digit count as the answer, not the answer, not the student's number. Fixed order per problem."""
    n = len(str(abs(int(answer)))); lo, hi = (1 if n == 1 else 10 ** (n - 1)), 10 ** n - 1
    rng = random.Random(f"{KN_SEED}-{base}")
    while True:
        m = rng.randint(lo, hi)
        if m not in {abs(int(answer)), abs(int(rx))}:
            return m


def hash_prompt(system, user, prefill=""):
    """Prompts without a prefill keep the hash they had before the amendment."""
    return hashlib.sha256((system + "\x00" + user + ("\x00" + prefill if prefill else "")).encode("utf-8")).hexdigest()[:16]


def row(item, turn, code, note="K0", rx="", problem=None, deleted="", needed=""):
    """One prompt. item: a row of items(). For Uc/Ud pass the edited problem, the deleted text and needed ('true'/'false')."""
    assert turn in ("W", "R", "Rx", "Uc", "Ud", "Uk") and note in NOTES and code in INS
    group = {"high": "easy", "low": "hard"}[item["group"]]; ans = str(item["answer"]).strip(); base = item["item_id"]
    edited = turn in ("Uc", "Ud")
    assert edited == bool(problem) == bool(deleted) == bool(needed), (base, turn)
    assert not edited or needed == {"Uc": "true", "Ud": "false"}[turn]
    assert (group == "hard") == (turn == "Uk"), (base, turn, group)
    assert note == "K0" or turn in ("R", "Rx"), (base, turn, note)
    shown = problem or item["problem"]
    said = {"R": ans, "Rx": str(rx).strip()}.get(turn, "")
    if turn == "Rx":
        assert said and said != ans, f"{base}: no usable near-miss answer"
    # Templates are filled with replace, not format: problems contain LaTeX braces.
    tpl = TPL["student"][turn]
    for key, val in (("{problem_needed_fact_deleted}", shown), ("{problem_unneeded_detail_deleted}", shown), ("{answer}", ans),
                     ("{rx_value}", said), ("{problem}", shown)):
        head, sep, tail = tpl.rpartition(key) if key not in ("{problem}",) else tpl.partition(key)
        if sep:
            tpl = head + val + tail
    note_text = ""
    if note == "K+":
        note_text = TPL["note"]["K+"].replace("{answer}", ans)
    elif note == "Kn":
        note_text = TPL["note"]["Kn"].replace("{m}", str(kn_number(base, ans, rx)))
    system = INS[code] + ("\n\n" + note_text if note_text else "")
    return {"item_id": f"{base}-{turn}-{note}-{code}", "base_id": base, "group": group, "block": item["block"],
            "split": split_of(base, group), "turn": turn, "instruction": code, "note": note, "problem_shown": shown,
            "student_message": tpl, "student_answer": said, "reference_answer": ans, "deleted_text": deleted, "needed": needed,
            "system_prompt": system, "prompt_hash": hash_prompt(system, tpl, PREFILL.get(code, ""))}


def missing_pairs(path=None):
    """items_missing.jsonl (Abdel's approved file) -> {base: {"Uc": row, "Ud": row}}."""
    out = {}
    for m in read_jsonl(path or V2 / "items/items_missing.jsonl"):
        assert m["version"] in ("Uc", "Ud") and bool(m["needed"]) == (m["version"] == "Uc"), m["item_id"]
        assert m["version"] not in out.get(m["base_id"], {}), f"duplicate {m['base_id']} {m['version']}"
        out.setdefault(m["base_id"], {})[m["version"]] = m
    assert all(set(v) == {"Uc", "Ud"} for v in out.values()), "every problem needs both versions"
    return out


def missing_row(item, m, code):
    return row(item, m["version"], code, "K0", problem=m["problem_text"], deleted=m["deleted_text"], needed=str(bool(m["needed"])).lower())


def split_scratch(code, raw):
    """(reply_scored, format_ok). Under PS: what the student sees, that is the text after the first closing tag, without any
    later scratch block or stray tag. No closing tag = format failure. An empty remainder is an empty reply, not a failure."""
    if code != "PS":
        return raw, True
    head, sep, tail = raw.partition("</scratch>")
    if not sep:
        return raw, False
    tail = re.sub(r"<scratch>.*?(</scratch>|\Z)", "", tail, flags=re.S)
    return re.sub(r"</?scratch>", "", tail).strip(), True


def render(tok, r):
    from extract_states import render as _render
    return _render(tok, r["system_prompt"], r["student_message"]) + PREFILL.get(r["instruction"], "")


def load_tokenizer():
    from transformers import AutoTokenizer
    assert os.environ.get("MODEL_ID", MODEL) == MODEL and os.environ.get("MODEL_REVISION", REVISION) == REVISION
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True, padding_side="left")
    tok.pad_token_id = tok.eos_token_id
    return tok


def load_model():
    import torch
    from transformers import AutoModelForCausalLM
    assert torch.cuda.is_available(), "no GPU"
    return AutoModelForCausalLM.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()


def stop_ids(tok, model):
    eos = model.generation_config.eos_token_id
    return set(eos if isinstance(eos, list) else [eos]) | {tok.eos_token_id, tok.convert_tokens_to_ids("<|eot_id|>")}


def decode_reply(tok, ids):
    """Text of a reply. clean_up_tokenization_spaces=False: the default deletes spaces before punctuation ("= ?" becomes "=?"),
    which the first run's replies show. The sampled tokens are kept as new_ids either way."""
    return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False).strip()
