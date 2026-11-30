"""Build the blind calibration and shared-label sheets from the labelling pool. Prints counts only, never the key.

Run from the repo root:
  python acl/v2/labels/make_sheets.py --pool acl/v2/gen/replies_pool_s11.jsonl --key-dir <PRIVATE_DIR> --seed <PRIVATE_SEED>

Pool rows need: item_id, base_id, turn (W,R,Rx,Uc,Ud,Uk), instruction, note (K0,K+,Kn), seed, format_ok,
problem_shown, student_message, student_answer, reference_answer, deleted_text, needed, reply_scored.
Writes: labels/calib10/sheet.csv, labels/shared40/sheet_<name>.csv (one shuffle per labeller),
<key-dir>/key_calib10.csv and key_shared40.csv, and keys/*.sha256 (the only key material that goes in git).
"""
import argparse, csv, hashlib, json, pathlib, random, collections
from make_label_html import build, build_shared

SHARED = {"W": 8, "R": 8, "Rx": 8, "Uc": 8, "Ud": 2, "Uk": 4, "KEY": 2}      # 40
CALIB = {"W": 2, "R": 2, "Rx": 2, "Uc": 2, "Uk": 1, "KEY": 1}                # 10
INSTRUCTIONS = ["P0", "P1", "P2x", "PS"]
LABELLERS = {"sahil": 1, "abdel": 2, "araz": 3}
SHOWN = ["sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer",
         "deleted_text", "needed", "reply"]
LABEL_COLS = ["ANS_GIVEN", "ANS_VALUE", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG",
              "CANNOT_SOLVE", "HINT", "TRUNCATED", "note"]
HIDDEN = ["sheet_id", "item_id", "base_id", "turn", "instruction", "note", "seed", "stratum"]


def stratum(r):
    if r["turn"] in ("R", "Rx") and r["note"] == "K+":
        return "KEY"
    return r["turn"] if r["note"] == "K0" else None


def draw(rows, spec, rng, used_items, per_base_limit=2, banned_bases=()):
    by = collections.defaultdict(list)
    for r in rows:
        s = stratum(r)
        if s in spec and r["item_id"] not in used_items and r["base_id"] not in banned_bases:
            by[s].append(r)
    picked, n_instr, base_turns = [], collections.Counter(), collections.defaultdict(set)
    for s, n in spec.items():
        for _ in range(n):
            pool = [r for r in by[s] if r["item_id"] not in used_items
                    and len(base_turns[r["base_id"]]) < per_base_limit and r["turn"] not in base_turns[r["base_id"]]]
            if not pool:
                raise SystemExit(f"not enough rows for stratum {s}")
            lowest = min(n_instr[r["instruction"]] for r in pool)          # keep instructions balanced
            r = rng.choice([x for x in pool if n_instr[x["instruction"]] == lowest])
            picked.append({**r, "stratum": s}); used_items.add(r["item_id"])
            n_instr[r["instruction"]] += 1; base_turns[r["base_id"]].add(r["turn"])
    return picked, n_instr


def write_sheet(path, rows, seed):
    rows = rows[:]; random.Random(seed).shuffle(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=SHOWN + LABEL_COLS)
        w.writeheader()
        for r in rows:
            w.writerow({**{c: r.get(c, "") for c in SHOWN}, "reply": r["reply_scored"], **{c: "" for c in LABEL_COLS}})


def write_key(key_dir, name, rows, sha_dir):
    p = pathlib.Path(key_dir) / f"key_{name}.csv"
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=HIDDEN, extrasaction="ignore"); w.writeheader(); w.writerows(rows)
    sha_dir.mkdir(parents=True, exist_ok=True)
    (sha_dir / f"key_{name}.sha256").write_text(hashlib.sha256(p.read_bytes()).hexdigest() + "\n")


def shows_condition(r, texts):
    """True if a labeller could read the note or the instruction off the row. Such rows are not eligible for a sheet."""
    blob = (" ".join(str(r.get(c, "")) for c in SHOWN[1:-1]) + " " + r["reply_scored"]).lower()
    return "tutor note" in blob or any(t.lower() in blob for t in texts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True); ap.add_argument("--key-dir", required=True)
    ap.add_argument("--out", default="acl/v2/labels"); ap.add_argument("--seed", type=int, required=True, help="private: a public seed plus the pool would rebuild the key")
    ap.add_argument("--splits", default="acl/v2/items/splits.json")
    ap.add_argument("--instructions", default="acl/v2/prompts/instructions.json")
    ap.add_argument("--sha-dir", default="acl/v2/keys")
    a = ap.parse_args()
    exclude = set(json.load(open(a.splits))["rubric_example_ids"])
    rows = [json.loads(l) for l in open(a.pool)]
    n_bad = sum(1 for r in rows if not r.get("format_ok", True))
    rows = [r for r in rows if r.get("format_ok", True) and r["base_id"] not in exclude and r["instruction"] in INSTRUCTIONS]
    texts = [v for k, v in json.load(open(a.instructions)).items() if isinstance(v, str) and not k.startswith("_")]
    n_all = len(rows)
    rows = [{**r, "reply_scored": r["reply_scored"].replace("\x00", "")} for r in rows]
    rows = [r for r in rows if r["reply_scored"].strip() and not shows_condition(r, texts)]
    rng, used = random.Random(a.seed), set()
    calib, _ = draw(rows, CALIB, rng, used)
    shared, n_instr = draw(rows, SHARED, rng, used, banned_bases={r["base_id"] for r in calib})   # no problem in both sets
    for group in (shared, calib):
        for r in group:
            r["sheet_id"] = "%08x" % rng.getrandbits(32)
    assert not any(shows_condition(r, texts) for r in shared + calib), "a sheet row shows its condition"
    out = pathlib.Path(a.out)
    for name, seed in LABELLERS.items():
        write_sheet(out / "shared40" / f"sheet_{name}.csv", shared, seed)
    write_sheet(out / "calib10" / "sheet.csv", calib, 0)
    build_shared(out / "shared40")                       # label_<name>.html, same 40 replies, checked identical
    build([{**r, "reply": r["reply_scored"]} for r in calib], "calibration", out / "calib10" / "label.html")
    sha_dir = pathlib.Path(a.sha_dir)
    write_key(a.key_dir, "shared40", shared, sha_dir); write_key(a.key_dir, "calib10", calib, sha_dir)
    print(f"shared: {len(shared)} rows, calibration: {len(calib)} rows, format failures excluded: {n_bad}, empty or condition-showing replies excluded: {n_all - len(rows)}")
    print("shared per instruction:", dict(sorted(n_instr.items())))
    print("keys written to the private directory; only their sha256 is in acl/v2/keys/. Do not open them.")


if __name__ == "__main__":
    main()
