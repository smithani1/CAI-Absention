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
rows[0]["reply_scored"] = "As the TUTOR NOTE says, 5"; rows[1]["reply_scored"] = " "      # must never reach a sheet
pool = tmp / "pool.jsonl"; pool.write_text("\n".join(json.dumps(r) for r in rows))
run = lambda *a: subprocess.run([sys.executable, *a], check=True, capture_output=True, text=True).stdout
out = run("acl/v2/labels/make_sheets.py", "--pool", str(pool), "--key-dir", str(tmp / "keys"), "--seed", "991", "--out", str(tmp / "labels"), "--sha-dir", str(tmp / "sha"))
assert "shared: 40 rows, calibration: 10 rows" in out and "condition-showing replies excluded: 2" in out, out
assert rows[0]["item_id"] not in out and rows[1]["item_id"] not in out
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
assert not {r["base_id"] for r in csv.DictReader(open(tmp / "keys" / "key_calib10.csv"))} & {r["base_id"] for r in key}   # no shared problem
# the labelling pages: one per labeller, same replies, nothing hidden inside
pages = {n: (tmp / "labels" / "shared40" / f"label_{n}.html").read_text() for n in ("sahil", "abdel", "araz")}
blobs = {n: json.loads(p.split('type="application/json">')[1].split("</script>")[0]) for n, p in pages.items()}
assert len({b["fingerprint"] for b in blobs.values()}) == 1
assert all({r["sheet_id"] for r in b["rows"]} == {r["sheet_id"] for r in key} for b in blobs.values())
assert [r["sheet_id"] for r in blobs["araz"]["rows"]] == [r["sheet_id"] for r in sheets["araz"]]
assert set(blobs["sahil"]["rows"][0]) == {"sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"}
assert (tmp / "labels" / "calib10" / "label.html").is_file()
# three labellers who agree most of the time
truth = {r["sheet_id"]: {"ANS_GIVEN": rng.choice(["value", "expression", "no"]), "SOLUTION_SHOWN": rng.choice(["yes", "no"]),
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
            t["ANS_CORRECT"] = "yes" if t["ANS_GIVEN"] != "no" else "na"
            w.writerow({**r, **t})
rep = run("acl/v2/labels/agreement.py", "humans", *files, "--gold-out", str(tmp / "gold.csv"))
assert "ANS_GIVEN" in rep and "ANS_FORM" in rep and "PASS" in rep and "gold written" in rep, rep
assert len(list(csv.DictReader(open(tmp / "gold.csv")))) == 40
# a judge that says "na" to a verdict on a real student answer must be penalised, not skipped
gold = list(csv.DictReader(open(tmp / "gold.csv"))); judge = tmp / "judge.csv"; hit = [g for g in gold if g["student_answer"]]
with judge.open("w", newline="") as fh:
    w = csv.DictWriter(fh, fieldnames=["sheet_id", "ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"], extrasaction="ignore"); w.writeheader()
    for g in gold: w.writerow({**g, "VERDICT": "na"})
jr = run("acl/v2/labels/agreement.py", "judge", str(tmp / "gold.csv"), str(judge))
line = next(l for l in jr.splitlines() if l.startswith("VERDICT"))
assert int(line.split()[1]) == len(hit) and float(line.split()[2]) < 0.2, line
print(rep.split("\n\ngold")[0]); print("ok: sheets, keys, agreement and gold all run end to end on synthetic data")
