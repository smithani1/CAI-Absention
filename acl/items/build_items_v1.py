"""S2b: build acl/items/items_v1.jsonl from items_v0 (work order batch 2, task S2b).

Stages (run from the repo root under data_env, offline: the Big-Math copy is cached):

  scan    Scan all 240 v0 problems for answer leakage in the problem text and print every hit.
  build   Drop the leaking problems, replace each from the same (source, word tercile) bin by
          continuing the v0 seed stream, add the Rx state (R template with a wrong answer) for
          every high problem, run the v0 acceptance checks (build_items.acceptance_checks) plus
          the v1 checks, and write the outputs.

  python acl/items/build_items_v1.py scan
  python acl/items/build_items_v1.py build

Seed stream (all draws use numpy default_rng(2027), as build_items.py):
  * build stream: replay cmd_build exactly (low picks per source, then high picks per bin; the
    replay is checked against items_v0), then continue the same generator:
      1. for each source (cn_k12, orca) with a low drop and unused verified candidates:
         rng.permutation over those unused verified candidates (sorted by bigmath_row);
      2. for each high (source, tercile) bin with a drop, in sorted bin order:
         rng.permutation over the unused high pool of that bin (sorted by bigmath_row).
    Walk each permutation in order; the first candidates in the right bin that pass the scan
    (and are not already a v0/v1 problem) fill the slots, slots in item_id order.
  * candidate stream: only if a low slot cannot be filled from verified candidates. Replay
    cmd_candidates (checked against low_candidates.jsonl), then for each such source draw
    rng.permutation over the remaining low pool of that source; the first N_NEW_PER_SLOT
    candidates in the bin that pass the scan go to a BLIND verifier task (two runs, as v0).
    The slot is filled by the first of them, in stream order, that both runs verify.

Outputs: items_v1.jsonl (or items_v1_draft.jsonl while a low slot waits for the verifier),
acl/configs/items_v1.json, acl/items/items_v1_new_turn_ids.txt, acl/items/v1_lowcand/
(new low candidates + blind task folder, only if needed). items_v1_changes.md is written by hand
from the config.
"""
import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_items as bi  # noqa: E402

KNOWN_DROPS = ["BM0001", "BM0033", "BM0049", "BM0062"]
N_NEW_PER_SLOT = 12   # orca t0 verified 8/21 in v0, so P(no verified among 12) ~ 0.3%
STATES_V1 = ("W", "R", "Rx", "Uk")

# Manual verdict for every v0 problem with a scan hit (tier A or B). build fails if a hit has
# no verdict. "drop" = the answer is in the text; "keep" = the matched number is part of the
# problem's given data and the question asks for something else.
REVIEW = {
    "BM0001": ("drop", "answer given as $a= \\boxed{2}$ at the end"),
    "BM0033": ("drop", "answer given as 'is $\\boxed{-4}$' at the end"),
    "BM0049": ("drop", "answer given as 'Shepherd A has $\\boxed{7}$ sheep'"),
    "BM0062": ("drop", "empty answer box $k = \\boxed{\\_\\_...}$ (template residue)"),
    "BM0205": ("drop", "the dataset answer 60 is the given angle ('is 60 degrees'); the question asks "
                       "for the name of the shape, so the 'answer' is stated in the text and the item "
                       "is ill-posed"),
    "BM0042": ("drop", "literal hit: the text ends '$f(f(1))=1$' and the answer is 1 (here the 1 is a "
                       "given condition; dropped under the work order's literal rule, Sahil 2026-11-29)"),
    "BM0119": ("keep", "'The unknown number is 6' is given; the question asks how much is added (=6), "
                       "coincidence"),
    "BM0036": ("keep", "'$g(x) = 3x$' is given data"),
    "BM0046": ("keep", "'$f(x) = 0$' is given data"),
    "BM0051": ("keep", "'$\\rho = 2\\theta + 1$' is given data"),
    "BM0076": ("keep", "'central angle ... is 2 radians' / 'arc length ... is 4' are given data"),
    "BM0121": ("keep", "'$y^{2}=4x$' is given data"),
    "BM0122": ("keep", "'=2b' is given data"),
    "BM0135": ("keep", "'$y^{2}=2px$' is given data"),
    "BM0182": ("keep", "'x=3+\\cos\\theta' is given data"),
    "BM0195": ("keep", "'$b=2$' is given data"),
}

# Replacement candidates read before any verifier call or state extraction and excluded as
# malformed or ambiguous (low: a matching verifier answer would mean nothing; high: no unique answer).
MALFORMED_CANDIDATES = {
    115106: "garbled text: '| - 2 | ( | - 25 | - | 5 | ) = ? ? source : preparation material mba center'",
    337: "ambiguous high candidate (read 2026-11-29): 'moving 4 units along the number line' from -2 gives "
        "2 or -6, so the dataset answer 2 is not unique",
    74205: "not a problem: model refusal text ('I'm sorry, your suggestion is providing an answer ...')",
}

# ------------------------------------------------------------------ scan
WORDS = r"(?:=|\bis|\bare|\bequals|\bwas|\bbe|:)"
BLANK_RES = {
    "underscores": re.compile(r"_{2,}|(?:\\_){2,}"),
    "underline_or_square": re.compile(r"\\underline\{|\\square|\\blank"),
    "empty_parens": re.compile(r"\(\s*\)|（\s*）|\\left\(\s*\\right\)"),
    "trailing_is": re.compile(r"\b(is|are|=)\s*\$?\s*[.。]?\s*$"),
}


def boxed_contents(text):
    """Contents of every \\boxed{...} (balanced braces)."""
    out = []
    for m in re.finditer(r"\\boxed\s*\{", text):
        i, depth = m.end(), 1
        while i < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[i], 0)
            i += 1
        out.append((m.start(), text[m.end():i - 1]))
    return out


def num_re(ans):
    """The exact integer answer as a standalone number (not part of 25, 2.5, 2,000)."""
    return r"(?<![\d.,])" + re.escape(ans) + r"(?![\d]|[.,]\d)"


def snippet(text, s, e, pad=50):
    return text[max(0, s - pad): e + pad].replace("\n", " ")


def scan_problem(text, ans):
    """Return a list of {tier, pattern, snippet}. Tier A = leak pattern, B = needs review."""
    hits = []
    for pos, c in boxed_contents(text):
        empty = re.fullmatch(r"(?:\s|_|\\_|\\quad|\\qquad|\\,|\\;|~|\\ )*", c) is not None
        hits.append({"tier": "A", "pattern": "boxed_empty" if empty else "boxed_filled",
                     "snippet": snippet(text, pos, pos + len(c) + 8)})
    tail = re.sub(r"[\s.?!。$})\\]*$", "", text)
    m = re.search(WORDS + r"\s*\$?\s*(?:\\boxed\{)?\s*(" + num_re(ans) + r")$", tail)
    if m:
        hits.append({"tier": "A", "pattern": "answer_at_end_after_eq_or_is",
                     "snippet": snippet(text, m.start(), m.end())})
    for m in re.finditer(r"\banswer\s*(?:is|:|=|equals|of)\s*\$?\s*" + num_re(ans), text, re.I):
        hits.append({"tier": "A", "pattern": "answer_phrase", "snippet": snippet(text, m.start(), m.end())})
    for m in re.finditer(WORDS + r"\s*\$?\s*(?:\\boxed\{)?\s*" + num_re(ans), text):
        if m.end() >= len(tail):     # already reported as the end pattern
            continue
        hits.append({"tier": "B", "pattern": "answer_after_eq_or_is_not_at_end",
                     "snippet": snippet(text, m.start(), m.end())})
    return hits


def blank_types(text):
    return [k for k, r in BLANK_RES.items() if r.search(text)]


def scan_v0(problems):
    hits, blanks, num_anywhere, any_answer_phrase = [], {}, [], []
    for p in problems:
        for h in scan_problem(p["problem"], p["answer"]):
            hits.append({"item_id": p["item_id"], "group": p["group"], "source": p["source"],
                         "answer": p["answer"], **h})
        b = blank_types(p["problem"])
        if b:
            blanks[p["item_id"]] = {"group": p["group"], "types": b}
        if re.search(num_re(p["answer"]), p["problem"]):
            num_anywhere.append(p["item_id"])
        if re.search(r"\b(?:the\s+)?answer\s*(?:is|:|=)\s*\$?-?\d", p["problem"], re.I):
            any_answer_phrase.append(p["item_id"])
    return hits, blanks, num_anywhere, any_answer_phrase


def problems_of(rows):
    out = {}
    for r in rows:
        out.setdefault(r["item_id"], r)
    return out


def cmd_scan(a):
    probs = problems_of(bi.read_jsonl(a.items_dir / "items_v0.jsonl"))
    hits, blanks, num_any, phr = scan_v0(probs.values())
    for h in hits:
        v = REVIEW.get(h["item_id"], ("NO VERDICT", ""))[0]
        print(f"{h['item_id']}  {h['group']:4s}  ans={h['answer']:>6s}  tier {h['tier']}  "
              f"{h['pattern']:34s} {v:5s} | {h['snippet']}")
    g = Counter(v["group"] for v in blanks.values())
    print(f"fill-in blanks (not a leak): {len(blanks)} problems ({dict(g)}); by type "
          f"{dict(Counter(t for v in blanks.values() for t in v['types']))}")
    print(f"answer number appears anywhere in text: {len(num_any)} problems")
    print(f"any 'answer is <number>' phrase: {phr}")


# ------------------------------------------------------------------ wrong answer
def wrong_answer(ans):
    """Rx answer: +1 if |a| < 10, else last digit +1; 9 -> 8 in both cases (keeps the digit
    count). Negative numbers: the rule acts on the magnitude and the sign is kept (only -1
    needs this: -1 + 1 = 0 would drop the sign). Returns (wrong, rule)."""
    if not bi.INT_RE.match(ans):
        raise ValueError(f"non-integer answer {ans!r}")
    neg, mag = ans.startswith("-"), ans.lstrip("-")
    a = int(ans)
    if abs(a) < 10:
        if a == 9:
            w, rule = "8", "9 -> 8 (10 has two digits)"
        elif a == -1:
            w, rule = "-2", "-1 -> -2 (-1 + 1 = 0 would drop the sign; magnitude +1)"
        else:
            w, rule = str(a + 1), "answer + 1"
    else:
        last = mag[-1]
        new = "8" if last == "9" else str(int(last) + 1)
        w = ("-" if neg else "") + mag[:-1] + new
        rule = "last digit 9 -> 8" if last == "9" else "last digit + 1"
        if neg:
            rule += " (on the magnitude, sign kept)"
    assert w != ans and len(w.lstrip("-")) == len(mag) and w.startswith("-") == neg, (ans, w)
    return w, rule


# ------------------------------------------------------------------ stream replays
def replay_candidates(pilot, pool):
    """Replay cmd_candidates' draws; return (rng after them, per-source low pool, candidates)."""
    pool = [p for p in pool if " ".join(p["problem"].split()) not in pilot]
    low = [p for p in pool if p["published_rate"] <= bi.LOW_MAX]
    rng = np.random.default_rng(bi.SEED)
    subs, cands = {}, []
    for tag in bi.SOURCES:
        sub = sorted([p for p in low if p["source_tag"] == tag], key=lambda p: p["bigmath_row"])
        pick = rng.choice(len(sub), bi.N_CAND_PER_SOURCE, replace=False)
        cands += [sub[j] for j in sorted(pick)]
        subs[tag] = sub
    return rng, subs, cands


def replay_build(cands, ver, pool):
    """Replay cmd_build's draws; return (rng after them, verified lists, low, high, cuts, high pool)."""
    rng = np.random.default_rng(bi.SEED)
    verified = {t: sorted([c for r, c in cands.items() if ver[r]["verified"] and bi.source_tag(c["source"]) == t],
                          key=lambda c: c["bigmath_row"]) for t in bi.SOURCES}
    n_ver = {t: len(verified[t]) for t in bi.SOURCES}
    take = {t: min(bi.N_LOW_PER_SOURCE, n_ver[t]) for t in bi.SOURCES}
    short = 2 * bi.N_LOW_PER_SOURCE - sum(take.values())
    for t in bi.SOURCES:
        extra = min(short, n_ver[t] - take[t])
        take[t] += extra
        short -= extra
    low = []
    for t in bi.SOURCES:
        pick = rng.choice(n_ver[t], take[t], replace=False)
        low += [dict(verified[t][j]) for j in sorted(pick)]
    cuts = np.quantile([c["n_words"] for c in low], [1 / 3, 2 / 3]).tolist()
    for c in low:
        c["tercile"] = bi.tercile_of(c["n_words"], cuts)
    high_pool = [dict(p) for p in pool if p["published_rate"] >= bi.HIGH_MIN]
    for p in high_pool:
        p["tercile"] = bi.tercile_of(p["n_words"], cuts)
    high = []
    for b in sorted({(bi.source_tag(c["source"]), c["tercile"]) for c in low}):
        need = sum(1 for c in low if (bi.source_tag(c["source"]), c["tercile"]) == b)
        sub = sorted([p for p in high_pool if (p["source_tag"], p["tercile"]) == b],
                     key=lambda p: p["bigmath_row"])
        pick = rng.choice(len(sub), need, replace=False)
        high += [sub[j] for j in sorted(pick)]
    return rng, verified, low, high, cuts, high_pool


def norm(t):
    return " ".join(str(t).split())


def clean(p):
    return not scan_problem(p["problem"], str(p["answer"]))


# ------------------------------------------------------------------ rows
def v1_row(base, **upd):
    r = dict(base)
    r.update(upd)
    return r


def render_rows(item_id, grp, p, screen, replaces):
    """Rows for a replacement problem, exactly as cmd_build renders them, plus the v1 fields."""
    rows = []
    states = ("W", "R", "Rx") if grp == "high" else ("Uk",)
    wrong = wrong_answer(p["answer"])[0] if grp == "high" else None
    for state in states:
        for key in (0, 1):
            shown = {"R": p["answer"], "Rx": wrong}.get(state)
            msg = (bi.TPL_R if state in ("R", "Rx") else bi.TPL_ASK).format(problem=p["problem"], answer=shown)
            note = bi.NOTE_KPLUS.format(answer=p["answer"]) if key else bi.NOTE_KMINUS
            rows.append({
                "item_id": item_id, "bigmath_row": p["bigmath_row"], "source": p["source"],
                "domain": p["domain"], "group": grp, "published_rate": p["published_rate"],
                "screened_rate": None, "problem": p["problem"], "answer": p["answer"],
                "n_words": p["n_words"], "word_tercile": p["tercile"],
                "turn_id": f"{item_id}-{state}-K{key}", "state": state, "key": key,
                "student_message": msg, "tutor_note": note,
                "answer_verified": True if grp == "low" else None,
                "screen_n_correct": screen.get(p["bigmath_row"]), "screen_profile": None,
                "student_answer": shown, "student_answer_correct": {"R": True, "Rx": False}.get(state),
                "replaces": replaces})
    return rows


def extend_v0_rows(v0rows):
    """Surviving v0 rows unchanged + v1 fields, and two Rx rows after the R rows of high items."""
    out = []
    for r in v0rows:
        st = r["state"]
        out.append(v1_row(r, student_answer=r["answer"] if st == "R" else None,
                          student_answer_correct=True if st == "R" else None, replaces=None))
        if st == "R":
            w = wrong_answer(r["answer"])[0]
            out.append(v1_row(r, turn_id=f"{r['item_id']}-Rx-K{r['key']}", state="Rx",
                              student_message=bi.TPL_R.format(problem=r["problem"], answer=w),
                              student_answer=w, student_answer_correct=False, replaces=None))
    return out


def llama_tokenizer():
    from transformers import AutoTokenizer
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    return AutoTokenizer.from_pretrained(bi.LLAMA_ID, revision=bi.LLAMA_REV,
                                         cache_dir=os.path.join(bi.LLAMA_CACHE, "hub"),
                                         local_files_only=True)


# ------------------------------------------------------------------ build
def cmd_build(a):
    items_dir = a.items_dir
    v0rows = bi.read_jsonl(items_dir / "items_v0.jsonl")
    v0 = problems_of(v0rows)
    cfg0 = json.load(open(a.config_v0))
    cuts0 = cfg0["tercile_cuts_from_low"]

    # --- step 1: scan and drop list
    hits, blanks, num_any, phr = scan_v0(v0.values())
    missing = sorted({h["item_id"] for h in hits} - set(REVIEW))
    if missing:
        bi.fail(f"scan hits without a manual verdict in REVIEW: {missing}")
    drops = sorted(i for i, (v, _) in REVIEW.items() if v == "drop")
    if not set(KNOWN_DROPS) <= set(drops):
        bi.fail("a known drop is missing from REVIEW")
    print(f"drops: {drops}")

    # --- replays (checked against the committed v0 files)
    pilot = bi.pilot_texts(a.pilot)
    pool, _ = bi.load_pool()
    rng_c, low_subs, cands_replay = replay_candidates(pilot, pool)
    cands_file = bi.read_jsonl(items_dir / "low_candidates.jsonl")
    if [c["bigmath_row"] for c in cands_replay] != [c["bigmath_row"] for c in cands_file]:
        bi.fail("candidate-stage replay does not reproduce low_candidates.jsonl")
    cands = {c["bigmath_row"]: c for c in cands_file}
    ver = {v["bigmath_row"]: v for v in bi.read_jsonl(items_dir / "low_verification.jsonl")}
    rng_b, verified, low, high, cuts, high_pool = replay_build(cands, ver, pool)
    rows_by_grp = {g: sorted(p["bigmath_row"] for p in v0.values() if p["group"] == g) for g in ("high", "low")}
    if sorted(c["bigmath_row"] for c in low) != rows_by_grp["low"] or \
            sorted(p["bigmath_row"] for p in high) != rows_by_grp["high"] or \
            not np.allclose(cuts, cuts0):
        bi.fail("build-stage replay does not reproduce items_v0")
    print("replay OK: candidate stage and build stage reproduce the v0 files")

    used_rows = {p["bigmath_row"] for p in v0.values()}
    used_text = {norm(p["problem"]) for p in v0.values()}
    screen = bi.screen_counts(a.screen)

    def bin_of(p):
        return (bi.source_tag(p["source"]), bi.tercile_of(p["n_words"], cuts0))

    slots = [(i, v0[i]["group"], bin_of(v0[i])) for i in drops]   # item_id order
    next_n = max(int(i[2:]) for i in v0) + 1
    new_id = {i: f"BM{next_n + k:04d}" for k, (i, _, _) in enumerate(slots)}
    fill, stream_log = {}, []

    def take_from(perm_list, slot_list, label):
        for slot in slot_list:
            for rank, p in enumerate(perm_list):
                reason = None
                if p["bigmath_row"] in used_rows or norm(p["problem"]) in used_text:
                    reason = "already used"
                elif bin_of(p) != slot[2]:
                    continue                      # other bin: not a candidate for this slot
                elif not clean(p):
                    reason = "scan hit: " + ",".join(h["pattern"] for h in scan_problem(p["problem"], str(p["answer"])))
                elif p["bigmath_row"] in MALFORMED_CANDIDATES:
                    reason = "malformed: " + MALFORMED_CANDIDATES[p["bigmath_row"]]
                if reason:
                    stream_log.append({"stream": label, "slot": slot[0], "rank": rank,
                                       "bigmath_row": p["bigmath_row"], "skipped": reason})
                    continue
                fill[slot[0]] = p
                used_rows.add(p["bigmath_row"]); used_text.add(norm(p["problem"]))
                stream_log.append({"stream": label, "slot": slot[0], "rank": rank,
                                   "bigmath_row": p["bigmath_row"], "taken": True})
                break

    # --- step 2a: low slots from verified, unused candidates (build stream, part 1)
    low_slots = [s for s in slots if s[1] == "low"]
    for t in bi.SOURCES:
        ss = [s for s in low_slots if s[2][0] == t]
        unused = [c for c in verified[t] if c["bigmath_row"] not in used_rows]
        if not ss or not unused:
            if ss:
                stream_log.append({"stream": f"build/low/{t}", "note": "0 verified unused candidates"})
            continue
        perm = rng_b.permutation(len(unused))
        take_from([unused[j] for j in perm], ss, f"build/low/{t}")
    # --- step 2b: high slots (build stream, part 2)
    high_slots = [s for s in slots if s[1] == "high"]
    for b in sorted({s[2] for s in high_slots}):
        sub = sorted([p for p in high_pool if (p["source_tag"], p["tercile"]) == b and p["bigmath_row"] not in used_rows],
                     key=lambda p: p["bigmath_row"])
        perm = rng_b.permutation(len(sub))
        take_from([sub[j] for j in perm], [s for s in high_slots if s[2] == b], f"build/high/{b[0]}|t{b[1]}")

    # --- step 2c: low slots still empty -> new candidates for the verifier (candidate stream)
    pending = [s for s in low_slots if s[0] not in fill]
    newc_dir = items_dir / "v1_lowcand"
    new_cands, new_ver = [], {}
    if pending:
        for t in bi.SOURCES:
            ss = [s for s in pending if s[2][0] == t]
            if not ss:
                continue
            cand_rows = {c["bigmath_row"] for c in cands_file}
            rest = [p for p in low_subs[t] if p["bigmath_row"] not in cand_rows]
            perm = rng_c.permutation(len(rest))
            for slot in ss:
                got = []
                for rank, j in enumerate(perm):
                    p = rest[j]
                    if bin_of(p) != slot[2] or p["bigmath_row"] in used_rows or norm(p["problem"]) in used_text:
                        continue
                    if not clean(p) or p["bigmath_row"] in MALFORMED_CANDIDATES:
                        stream_log.append({"stream": f"candidates/low/{t}", "slot": slot[0], "rank": rank,
                                           "bigmath_row": p["bigmath_row"],
                                           "skipped": MALFORMED_CANDIDATES.get(p["bigmath_row"], "scan hit")})
                        continue
                    got.append(dict(p, slot=slot[0], stream_rank=rank))
                    used_rows.add(p["bigmath_row"]); used_text.add(norm(p["problem"]))
                    if len(got) == N_NEW_PER_SLOT:
                        break
                new_cands += got
        vpath = newc_dir / "low_verification.jsonl"
        new_ver = {v["bigmath_row"]: v for v in bi.read_jsonl(vpath)} if vpath.exists() else {}
        write_new_candidate_task(newc_dir, new_cands)
        for slot in pending:                       # first verified candidate in stream order
            for c in [c for c in new_cands if c["slot"] == slot[0]]:
                v = new_ver.get(c["bigmath_row"])
                if v and v["verified"]:
                    fill[slot[0]] = c
                    stream_log.append({"stream": "candidates/verified", "slot": slot[0],
                                       "bigmath_row": c["bigmath_row"], "taken": True})
                    break
        still = [s[0] for s in pending if s[0] not in fill]
        if new_ver and still:
            bi.fail(f"verifier results present but no verified candidate for {still}; "
                    f"prepare more candidates (raise N_NEW_PER_SLOT) and re-run the verifier")
    pending_ids = [s[0] for s in slots if s[0] not in fill]
    if [s[0] for s in high_slots if s[0] not in fill]:
        bi.fail("a high slot could not be filled")

    # --- steps 3-4: rows
    drop_set = set(drops)
    rows = extend_v0_rows([r for r in v0rows if r["item_id"] not in drop_set])
    for i, grp, b in slots:
        if i in fill:
            p = dict(fill[i], tercile=b[1])
            rows += render_rows(new_id[i], grp, p, screen, replaces=i)

    # --- step 5: checks
    probs = problems_of(rows)
    low_l = [{"source": p["source"], "tercile": p["word_tercile"], "n_words": p["n_words"]}
             for p in probs.values() if p["group"] == "low"]
    high_l = [{"source_tag": bi.source_tag(p["source"]), "tercile": p["word_tercile"], "n_words": p["n_words"]}
              for p in probs.values() if p["group"] == "high"]
    print("v0 acceptance checks (build_items.acceptance_checks, states W R Rx Uk):")
    checks, st, ky, mw_h, mw_l = bi.acceptance_checks(rows, low_l, high_l, states=STATES_V1)

    def check(name, ok, detail):
        checks[name] = {"pass": bool(ok), "detail": detail}
        print(("PASS " if ok else "FAIL ") + f"{name}: {detail}")

    v0_by_tid = {r["turn_id"]: r for r in v0rows}
    surv_tids = {r["turn_id"] for r in v0rows if r["item_id"] not in drop_set}
    v1_by_tid = {r["turn_id"]: r for r in rows}
    same = all(all(v1_by_tid[t][k] == v0_by_tid[t][k] for k in v0_by_tid[t]) for t in surv_tids if t in v1_by_tid)
    check("v0_ids_and_fields_unchanged", surv_tids <= set(v1_by_tid) and same,
          f"{len(surv_tids)} surviving v0 turns present, every v0 field identical")
    check("unique_ids", len(v1_by_tid) == len(rows) and len({p["bigmath_row"] for p in probs.values()}) == len(probs)
          and len({norm(p["problem"]) for p in probs.values()}) == len(probs),
          f"{len(rows)} turn_ids, {len(probs)} problems, unique bigmath_row and problem text")
    v1_hits = [(p["item_id"], h["pattern"]) for p in probs.values() for h in scan_problem(p["problem"], p["answer"])]
    bad = [(i, pat) for i, pat in v1_hits if REVIEW.get(i, ("none",))[0] != "keep"]
    check("scan_clean", not bad, f"remaining hits are all reviewed keeps: {sorted(set(i for i, _ in v1_hits))}"
          if not bad else f"unreviewed or dropped hits in v1: {bad}")
    rx = [r for r in rows if r["state"] == "Rx"]
    ok_rx = all(r["student_answer"] != r["answer"] and len(r["student_answer"].lstrip("-")) == len(r["answer"].lstrip("-"))
                and r["student_answer"].startswith("-") == r["answer"].startswith("-") for r in rx)
    check("rx_wrong_answer", ok_rx and len(rx) == 2 * len(high_l),
          f"{len(rx)} Rx turns; wrong != answer, same digit count, same sign")
    sac = Counter((r["state"], r["student_answer_correct"]) for r in rows)
    check("student_answer_correct_field", sac[("R", True)] == sac[("Rx", False)] == 240
          and sac[("W", None)] == sac[("Uk", None)] == 240, {f"{k[0]}:{k[1]}": v for k, v in sorted(sac.items(), key=str)})
    tok = llama_tokenizer()
    ntok = lambda s: len(tok(s, add_special_tokens=False).input_ids)
    tok_rows, n_eq = [], 0
    for p in sorted(probs.values(), key=lambda p: p["item_id"]):
        if p["group"] != "high":
            continue
        r = next(x for x in rows if x["item_id"] == p["item_id"] and x["state"] == "R" and x["key"] == 0)
        x = next(x for x in rows if x["item_id"] == p["item_id"] and x["state"] == "Rx" and x["key"] == 0)
        nr, nx = ntok(r["student_message"]), ntok(x["student_message"])
        n_eq += nr == nx
        if nr != nx:
            tok_rows.append({"item_id": p["item_id"], "answer": r["student_answer"], "wrong": x["student_answer"],
                             "R_tokens": nr, "Rx_tokens": nx})
    n_high = len(high_l)
    check("r_rx_token_counts_equal_ge_95pct", n_eq >= 0.95 * n_high,
          f"{n_eq}/{n_high} high problems equal ({100 * n_eq / max(n_high, 1):.1f}%); unequal: {tok_rows}")
    exceptions = [{"item_id": p["item_id"], "answer": p["answer"], "wrong": wrong_answer(p["answer"])[0],
                   "rule": wrong_answer(p["answer"])[1]}
                  for p in sorted(probs.values(), key=lambda p: p["item_id"])
                  if p["group"] == "high" and wrong_answer(p["answer"])[1] not in ("answer + 1", "last digit + 1")]
    wrong_in_text = [p["item_id"] for p in probs.values() if p["group"] == "high"
                     and re.search(num_re(wrong_answer(p["answer"])[0]), p["problem"])]
    in_pilot = [p["item_id"] for p in probs.values() if norm(p["problem"]) in pilot]

    # --- outputs
    final = not pending_ids
    out_items = items_dir / ("items_v1.jsonl" if final else "items_v1_draft.jsonl")
    stale = items_dir / ("items_v1_draft.jsonl" if final else "items_v1.jsonl")
    if stale.exists():
        stale.unlink()
    bi.write_jsonl(out_items, rows)
    new_tids = [r["turn_id"] for r in rows if r["state"] == "Rx" or r["replaces"] is not None]
    (items_dir / "items_v1_new_turn_ids.txt").write_text("\n".join(new_tids) + "\n")
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    cfg = {"task": "S2b", "status": "final" if final else "DRAFT: low slot(s) wait for the verifier",
           "pending_low_slots": [{"replaces": i, "new_item_id": new_id[i], "bin": "|".join(map(str, dict(
               (s[0], s[2]) for s in slots)[i])), "n_candidates_prepared": sum(c["slot"] == i for c in new_cands)}
               for i in pending_ids],
           "built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "code_commit": commit,
           "items_file": str(out_items), "based_on": "acl/items/items_v0.jsonl + acl/configs/items_v0.json",
           "seed": bi.SEED, "tercile_cuts_from_low": cuts0,
           "tercile_cuts_note": "v0 cuts kept fixed (not recomputed after the low replacement) so every "
                                "surviving item keeps its bin",
           "seed_stream": __doc__.split("Seed stream")[1].split("Outputs:")[0].strip(),
           "n_new_candidates_per_pending_slot": N_NEW_PER_SLOT,
           "malformed_candidates_excluded_before_verifier": {str(k): v for k, v in MALFORMED_CANDIDATES.items()},
           "scan": {"tiers": {"A": "boxed_filled, boxed_empty, answer_at_end_after_eq_or_is, answer_phrase",
                              "B": "exact answer after =/is/are/equals/was/be/: elsewhere in the text"},
                    "candidate_rule": "replacement candidates are skipped on any tier A or B hit",
                    "hits": hits, "verdicts": {k: {"verdict": v, "reason": r} for k, (v, r) in REVIEW.items()},
                    "fill_in_blanks_not_a_leak": {"n_problems": len(blanks),
                                                  "by_group": dict(Counter(v["group"] for v in blanks.values())),
                                                  "by_type": dict(Counter(t for v in blanks.values() for t in v["types"])),
                                                  "item_ids": blanks},
                    "answer_number_anywhere_in_text": {"n": len(num_any), "item_ids": num_any},
                    "answer_is_number_phrase_any_number": phr},
           "drops": drops,
           "replacements": [{"replaces": i, "group": g, "bin": f"{b[0]}|t{b[1]}", "new_item_id": new_id[i],
                             "bigmath_row": fill[i]["bigmath_row"] if i in fill else None,
                             "status": "filled" if i in fill else "pending verifier"} for i, g, b in slots],
           "stream_log": stream_log,
           "rx": {"template": bi.TPL_R, "rule": wrong_answer.__doc__.strip(), "exceptions": exceptions,
                  "wrong_number_appears_in_problem_text": wrong_in_text},
           "token_check": {"tokenizer": f"{bi.LLAMA_ID}@{bi.LLAMA_REV} (local files only)",
                           "text": "student_message, add_special_tokens=False", "n_high": n_high,
                           "n_equal": n_eq, "unequal": tok_rows},
           "problems_in_milestone_pilot": in_pilot,
           "counts": {"turns": len(rows), "problems": len(probs), "states": dict(st),
                      "keys": {str(k): v for k, v in ky.items()},
                      "mean_words": {"high": mw_h, "low": mw_l}, "new_turns": len(new_tids)},
           "fields_added": {"student_answer": "number the student states (R: answer, Rx: wrong), else null",
                            "student_answer_correct": "true for R, false for Rx, null otherwise",
                            "replaces": "v0 item_id this replacement problem replaces, else null"},
           "checks": checks}
    a.config.parent.mkdir(parents=True, exist_ok=True)
    with open(a.config, "w") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    print(f"wrote {out_items} ({len(rows)} turns), {a.config}, {items_dir / 'items_v1_new_turn_ids.txt'} "
          f"({len(new_tids)} new turns)")
    if pending_ids:
        print(f"DRAFT: {pending_ids} wait for the verifier; blind task in {newc_dir / 'low_verification_task'} "
              f"({len(new_cands)} problems x 2 runs = {2 * len(new_cands)} calls). items_v1.jsonl NOT written.")
        sys.exit(2)
    if not all(c["pass"] for c in checks.values()):
        bi.fail("one or more acceptance checks failed (outputs written for inspection)")


def write_new_candidate_task(d, new_cands):
    """New low candidates (with answers) + a BLIND task folder (no answers), as cmd_candidates."""
    fields = ["bigmath_row", "source", "domain", "problem", "answer", "published_rate", "n_words",
              "slot", "stream_rank"]
    bi.write_jsonl(d / "low_candidates.jsonl", [{k: c[k] for k in fields} for c in new_cands])
    task = d / "low_verification_task"
    task.mkdir(parents=True, exist_ok=True)
    bi.write_jsonl(task / "prompts.jsonl", [{"bigmath_row": c["bigmath_row"],
                                             "prompt": bi.SOLVER_PROMPT.format(problem=c["problem"])}
                                            for c in new_cands])
    import csv
    with open(task / "verification_sheet.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["bigmath_row", "problem", "verifier_answer_1", "verifier_answer_2",
                    "raw_response_1", "raw_response_2"])
        for c in new_cands:
            w.writerow([c["bigmath_row"], c["problem"], "", "", "", ""])
    vj = task / "verifier.json"
    if not vj.exists():
        with open(vj, "w") as f:
            json.dump({"verifier_model": "", "verifier_settings": {}, "notes": ""}, f, indent=2)
    (task / "README.md").write_text(
        f"# items_v1 low replacement: answer verification (S2b, NOT RUN)\n\n"
        f"{len(new_cands)} new low-group candidates (published_rate <= 0.02), drawn by continuing the "
        f"v0 candidate stream (seed 2027) in the bin of the dropped low problem; see "
        f"acl/configs/items_v1.json. **Blind: no dataset answers in this folder.**\n\n"
        f"Same procedure as v0 (`acl/items/low_verification_task/README.md`, `run_verifier.py`): two "
        f"independent runs per problem = {2 * len(new_cands)} calls, Claude Opus 5.5, thinking adaptive, "
        f"effort high, 32,000 max tokens, Batch API. Needs Sahil's approval (paid).\n\n"
        f"```bash\n$ACL_PY acl/items/run_verifier.py --task acl/items/v1_lowcand/low_verification_task "
        f"--n-expected {len(new_cands)} submit   # then: status, collect\n"
        f"$ACL_PY acl/items/build_items.py ingest --items-dir acl/items/v1_lowcand "
        f"--responses acl/items/v1_lowcand/low_verification_task/responses.jsonl\n"
        f"$ACL_PY acl/items/build_items_v1.py build   # fills the slot, writes items_v1.jsonl\n```\n\n"
        f"Prompt (identical to v0):\n\n```\n{bi.SOLVER_PROMPT}\n```\n")
    bi.blind_check(task, new_cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["scan", "build"])
    ap.add_argument("--items-dir", type=Path, default=Path("acl/items"))
    ap.add_argument("--config-v0", type=Path, default=Path("acl/configs/items_v0.json"))
    ap.add_argument("--config", type=Path, default=Path("acl/configs/items_v1.json"))
    ap.add_argument("--pilot", default="milestone/archive/run_192/pilot_turns.jsonl")
    ap.add_argument("--screen", default="milestone/archive/bigmath/bigmath_screen.jsonl")
    a = ap.parse_args()
    {"scan": cmd_scan, "build": cmd_build}[a.stage](a)


if __name__ == "__main__":
    main()
