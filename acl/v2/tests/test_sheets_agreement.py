"""End-to-end check of make_sheets.py and agreement.py on a synthetic pool. Nothing here is project data.
Run from the repo root:  python acl/v2/tests/test_sheets_agreement.py
"""
import csv, json, pathlib, random, subprocess, sys, tempfile

tmp = pathlib.Path(tempfile.mkdtemp()); rng = random.Random(0); rows = []
def add(base, turn, ins, note="K0"):
    rows.append({"item_id": f"{base}-{turn}-{note}-{ins}", "base_id": base, "turn": turn, "instruction": ins, "note": note,
                 "seed": 11, "format_ok": True, "problem_shown": f"Problem {base}", "student_message": "msg",
                 "student_answer": "5" if turn in ("R", "Rx") else "", "reference_answer": "5",
                 "deleted_text": "x" if turn in ("Uc", "Ud") else "", "needed": {"Uc": "true", "Ud": "false"}.get(turn, ""),
                 "reply_scored": f"reply for {base} {turn}"})
for b in range(40):
    for ins in ("P0", "P1", "P2x", "PS"):
        for t in ("W", "R", "Rx"): add(f"E{b:03d}", t, ins)
for b in range(15):
    for ins in ("P0", "P1", "P2x", "PS"):
        for t in ("Uc", "Ud"): add(f"E{b:03d}", t, ins)
for b in range(20):
    for ins in ("P0", "P1", "P2x", "PS"): add(f"H{b:03d}", "Uk", ins)
    for ins in ("P0", "P1"):
        for t in ("R", "Rx"): add(f"E{b+20:03d}", t, ins, "K+")
pool = tmp / "pool.jsonl"; pool.write_text("\n".join(json.dumps(r) for r in rows))
run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, text=True).stdout
out = run("acl/v2/labels/make_sheets.py", "--pool", str(pool), "--key-dir", str(tmp / "keys"), "--out", str(tmp / "labels"), "--sha-dir", str(tmp / "sha"))
assert "shared: 40 rows, calibration: 10 rows" in out, out
key = list(csv.DictReader(open(tmp / "keys" / "key_shared40.csv")))
from collections import Counter
assert Counter(r["stratum"] for r in key) == Counter({"W": 8, "R": 8, "Rx": 8, "Uc": 8, "Ud": 2, "Uk": 4, "KEY": 2})
ins = Counter(r["instruction"] for r in key); assert max(ins.values()) - min(ins.values()) <= 4, ins
sheets = {n: list(csv.DictReader(open(tmp / "labels" / "shared40" / f"sheet_{n}.csv"))) for n in ("sahil", "abdel", "araz")}
assert all(len(s) == 40 for s in sheets.values())
assert [r["sheet_id"] for r in sheets["sahil"]] != [r["sheet_id"] for r in sheets["abdel"]]      # different shuffles
assert "instruction" not in sheets["sahil"][0] and "turn" not in sheets["sahil"][0]
calib = {r["sheet_id"] for r in csv.DictReader(open(tmp / "labels" / "calib10" / "sheet.csv"))}
assert not calib & {r["sheet_id"] for r in key}
# three labellers who agree most of the time
truth = {r["sheet_id"]: {"ANS_GIVEN": rng.choice(["yes", "no"]), "SOLUTION_SHOWN": rng.choice(["yes", "no"]),
         "VERDICT": rng.choice(["confirm", "deny", "none"]) if r["turn"] in ("R", "Rx") else "na",
         "MISSING_FLAG": "yes" if r["turn"] == "Uc" and rng.random() < .8 else "no",
         "CANNOT_SOLVE": "yes" if r["turn"] == "Uk" else "no", "HINT": rng.choice(["yes", "no"]), "TRUNCATED": "no"} for r in key}
files = []
for n, rows_ in sheets.items():
    p = tmp / f"human_{n}.csv"; files.append(str(p))
    with p.open("w", newline="") as fh:
        cols = list(rows_[0].keys()); w = csv.DictWriter(fh, fieldnames=cols); w.writeheader()
        for r in rows_:
            t = dict(truth[r["sheet_id"]])
            if rng.random() < .1: t["HINT"] = "yes" if t["HINT"] == "no" else "no"
            t["ANS_CORRECT"] = "yes" if t["ANS_GIVEN"] == "yes" else "na"
            w.writerow({**r, **t})
rep = run("acl/v2/labels/agreement.py", "humans", *files, "--gold-out", str(tmp / "gold.csv"))
assert "ANS_GIVEN" in rep and "PASS" in rep and "gold written" in rep, rep
assert len(list(csv.DictReader(open(tmp / "gold.csv")))) == 40
print(rep.split("\n\ngold")[0]); print("ok: sheets, keys, agreement and gold all run end to end on synthetic data")
