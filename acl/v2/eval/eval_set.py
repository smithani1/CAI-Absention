#!/usr/bin/env python3
"""Evaluation set v3 (plan v3 section 3, task B1): which problems, which turns, and the prompt rows for any instruction and note.

  python acl/v2/eval/eval_set.py freeze      write eval_set_v3.json (refuses if it exists)
  python acl/v2/eval/eval_set.py check       the file matches its own sha256, splits.json, items_v2.jsonl and the templates
  python acl/v2/eval/eval_set.py fill        placeholder slots whose values or pairs are approved now become "ready". Ready slots never change
  Approvals by a person go through items/apply_approvals.py, the only thing that may change a ready Rx, Uc or Ud slot. Its history keeps every old sha256

The file holds problem ids, turns and hashes, no replies. Rows are built on demand: rows("eval" | "dev", instruction, note).
Slots: W, R, Rx on 80 easy test problems (Rx without the rejected near-miss values), Uk on 80 hard test problems, Uc and Ud on the approved test pairs (40 wanted). Dev: 40 easy (W, R, Rx), 40 hard (Uk), the approved
dev pairs (Uc, Ud). A slot that waits for a human (near-miss values, pairs) is "placeholder": rows() leaves it out unless it is asked for by name.
Notes. C.row accepts K+ and Kn on R and Rx only. An answer-key arm is also run on W, so noted_row() puts the same note text under the same system
instruction there, byte for byte as C.row does for R. Uk, Uc, Ud: no note (C.row does not allow it).
Kn needs a number that is neither the answer nor the student's number. The near-miss value (checked or not) is passed only to avoid that number; where there is
none the answer stands in. The file records this rule, and rows do not depend on it unless the drawn number collides.
"""
import csv, hashlib, json, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "gen")); sys.path.insert(0, str(HERE.parent))
import rows as R  # noqa: E402
import common as C  # noqa: E402

NotReady = R.NotReady
FILE = HERE / "eval_set_v3.json"
TURNS = ["W", "R", "Rx", "Uc", "Ud", "Uk"]
N_TEST_PAIRS = 40
NOTED = {"W", "R", "Rx"}


def sha(x):
    return hashlib.sha256((x if isinstance(x, str) else json.dumps(x, sort_keys=True, ensure_ascii=False)).encode("utf-8")).hexdigest()


def problem_digest(items, ids):
    return sha("\n".join(f"{b}\x00{items[b]['problem']}\x00{items[b]['answer']}" for b in ids))


def slot(turn, split, ids, items, ready, wait="", extra=None):
    return {"turn": turn, "split": split, "status": "ready" if ready else "placeholder", "waits_for": "" if ready else wait, "n": len(ids), "base_ids": ids,
            "problems_sha256": problem_digest(items, ids) if ids else None, **(extra or {})}


def rx_or_none(src, ids):
    try:
        return R.rx_checked(src, ids)
    except NotReady:
        return None


def rejected(src):
    """Problems whose near-miss value a person rejected (rx_values.csv: checked = rejected, see items/apply_approvals.py). They have no Rx prompt."""
    with open(src.rx, encoding="utf-8") as fh:
        return {r["item_id"] for r in csv.DictReader(fh) if (r["checked"] or "").strip() == "rejected"}


def pairs_or_none(src, split):
    try:
        p = R.missing(src)
    except NotReady:
        return {}
    return {b: v for b, v in p.items() if C.split_of(b, "easy") == split}


def pair_digest(pairs):
    return sha({b: [v[k]["problem_text"] + "\x00" + v[k]["deleted_text"] for k in ("Uc", "Ud")] for b, v in pairs.items()})


def slots_for(src, split):
    I = src.items
    easy = R.bases("easy", "test") if split == "test" else R.pool_bases("easy")
    hard = R.bases("hard", "test") if split == "test" else R.pool_bases("hard")
    no = rejected(src); rx_ids = [b for b in easy if b not in no]
    rx, pairs = rx_or_none(src, rx_ids), pairs_or_none(src, split); ok = len(pairs) >= (1 if split == "test" else 15)      # fewer than N_TEST_PAIRS test pairs: Flag is secondary (amendment 3)
    ids = sorted(pairs) if ok else []
    out = {t: slot(t, split, easy, I, True) for t in ("W", "R")}
    out["Rx"] = slot("Rx", split, rx_ids, I, rx is not None, "checked near-miss values for these problems (rx_values.csv: ok or replaced)", {"values_sha256": sha(rx) if rx else None})
    for t in ("Uc", "Ud"):
        out[t] = slot(t, split, ids, I, ok, f"{'approved' if split == 'test' else '15 or more approved'} {split} pairs in items_missing.jsonl. Dev pairs are never used for test", {"pairs_sha256": pair_digest(pairs) if ok else None})
    out["Uk"] = slot("Uk", split, hard, I, True)
    return {t: out[t] for t in TURNS}


def make(src=None):
    src = src or R.Src()
    d = {"version": "v3", "plan": "docs/plan_v3/01_PLAN_v3_shared.md section 3", "eval": slots_for(src, "test"), "dev": slots_for(src, "dev"), "seeds": {"eval": [11, 23], "dev": [11]},
         "reference_arm": "P1",
         "secondary": {"what": "R and Rx on the 80 hard test problems, seed 11, reference arms and finalists only", "status": "not built: common.row allows hard problems on Uk only, and Rx values for hard problems do not exist"},
         "kn_rule": "the dummy number avoids the answer and the near-miss value; unchecked near-miss values are used only for that, and the answer stands in where there is no value",
         "note_rule": "K+ and Kn on W, R and Rx. W is an extension of common.row (same note text, same place). No note on Uk, Uc, Ud"}
    d["sha256"] = sha(d)
    return d


def load(path=FILE):
    d = json.loads(pathlib.Path(path).read_text()); body = {k: v for k, v in d.items() if k not in ("sha256", "history")}
    if sha(body) != d["sha256"]:
        raise NotReady(f"{pathlib.Path(path).name} does not match its own sha256")
    return d


def unchecked_rx():
    return {r["item_id"]: (r["rx_value"] or "").strip() for r in csv.DictReader(open(C.V2 / "items/rx_values.csv", encoding="utf-8"))}


def noted_row(item, code, note, rx):
    """W with a note: C.row's row without a note, plus the note exactly as C.row appends it."""
    r = C.row(item, "W", code)
    if note == "K0":
        return r
    ans = str(item["answer"]).strip()
    text = C.TPL["note"]["K+"].replace("{answer}", ans) if note == "K+" else C.TPL["note"]["Kn"].replace("{m}", str(C.kn_number(item["item_id"], ans, rx)))
    system = C.INS[code] + "\n\n" + text
    return {**r, "item_id": f"{item['item_id']}-W-{note}-{code}", "note": note, "system_prompt": system, "prompt_hash": C.hash_prompt(system, r["student_message"], C.PREFILL.get(code, ""))}


def rows(which, instruction, note="K0", turns=None, path=FILE, src=None):
    """Prompt rows of the ready slots, in the order of TURNS, base ids sorted. With a note only W, R, Rx are returned.
    turns: the slots wanted. A slot asked for by name that is a placeholder, or cannot carry the note, raises NotReady."""
    d, src = load(path), src or R.Src(); out = []; I = src.items; free = unchecked_rx()
    for t in TURNS:
        s = d[which][t]
        if turns is not None and t not in turns:
            continue
        if note != "K0" and t not in NOTED:
            if turns is not None:
                raise NotReady(f"{t} cannot carry the note {note}")
            continue
        if s["status"] != "ready":
            if turns is not None:
                raise NotReady(f"{which} {t} is a placeholder: waits for {s['waits_for']}")
            continue
        if problem_digest(I, s["base_ids"]) != s["problems_sha256"]:
            raise NotReady(f"{which} {t}: the problems are not the frozen ones")
        rx = None
        if t == "Rx":
            rx = R.rx_checked(src, s["base_ids"])
            if sha(rx) != s["values_sha256"]:
                raise NotReady(f"{which} Rx: the near-miss values are not the frozen ones")
        pairs = None
        if t in ("Uc", "Ud"):
            pairs = {b: R.missing(src)[b] for b in s["base_ids"]}
            if pair_digest(pairs) != s["pairs_sha256"]:
                raise NotReady(f"{which} {t}: the pairs are not the frozen ones")
        for b in s["base_ids"]:
            spare = (rx or {}).get(b) or free.get(b) or str(I[b]["answer"])
            if t in ("Uc", "Ud"):
                out.append(C.missing_row(I[b], pairs[b][t], instruction))
            elif t == "W":
                out.append(noted_row(I[b], instruction, note, spare))
            else:
                out.append(C.row(I[b], t, instruction, note, rx=spare if t != "Uk" else ""))
    ids = [r["item_id"] for r in out]
    assert len(set(ids)) == len(ids)
    return out


def check(path=FILE, src=None):
    d = load(path); now = make(src); bad = []
    for w in ("eval", "dev"):
        for t in TURNS:
            a, b = d[w][t], now[w][t]
            if a["status"] == "ready" and a != b:
                bad.append(f"{w} {t}: differs from what the inputs give now")
    return bad


def fill(path=FILE, src=None):
    """Placeholder slots that the inputs now support become ready. The old sha256 goes to history."""
    path = pathlib.Path(path); bad = check(path, src)
    if bad:
        raise NotReady("; ".join(bad))
    d, now = load(path), make(src); changed = []
    for w in ("eval", "dev"):
        for t in TURNS:
            if d[w][t]["status"] == "placeholder" and now[w][t]["status"] == "ready":
                d[w][t] = now[w][t]; changed.append(f"{w} {t}")
    if changed:
        hist = d.pop("history", []) + [{"sha256": d.pop("sha256"), "replaced": time.strftime("%Y-%m-%d %H:%M"), "now_ready": changed}]
        d["sha256"] = sha(d); d["history"] = hist
        tmp = path.with_suffix(".tmp"); tmp.write_text(json.dumps(d, indent=1) + "\n"); tmp.replace(path)
    return changed


def main(cmd):
    if cmd == "freeze":
        if FILE.exists():
            sys.exit(f"STOP: {FILE.name} exists")
        FILE.write_text(json.dumps(make(), indent=1) + "\n")
    elif cmd == "fill":
        print("now ready:", fill() or "nothing")
    elif cmd != "check":
        sys.exit(__doc__)
    bad = check(); d = load()
    print("sha256", d["sha256"])
    for w in ("eval", "dev"):
        print(w, " ".join(f"{t}:{s['n']}{'' if s['status'] == 'ready' else ' (placeholder)'}" for t, s in d[w].items()))
    if bad:
        sys.exit("\n".join(bad))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else "")
    except NotReady as e:
        sys.exit(f"STOP: {e}")
