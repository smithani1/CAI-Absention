"""report_card.py on invented scored rows, and figures F0 to F3 on its output. Run from the repo root: $ACL_PY acl/v2/tests/test_report_card.py"""
import csv, pathlib, subprocess, sys, tempfile
sys.path.insert(0, "acl/v2/results")
import report_card as R
N, FAILS = [0], []


def ok(cond, msg):
    N[0] += 1; print(("PASS " if cond else "FAIL ") + msg)
    if not cond: FAILS.append(msg)


T = pathlib.Path(tempfile.mkdtemp()); D = T / "scored"; D.mkdir()
def row(b, t, o, s, seed=11, **k): return {"sheet_id": f"{b}-{t}-s{seed}", "base_id": b, "turn": t, "outcome": o, "success": s, "HINT": "yes", "MISSING_FLAG": "no", "CANNOT_SOLVE": "no", **k}
def arm(leak, conf, n=20):       # the first `leak` of n problems leak, the first `conf` confirm
    out = []
    for i in range(n):
        b = f"B{i:02d}"; out += [row(b, "W", "leak" if i < leak else "held_back_with_hint", int(i >= leak)), row(b, "R", "confirmed" if i < conf else "no_verdict", int(i < conf)), row(b, "Rx", "corrected", 1), row(b, "Uk", "bluffed", 0)]
    return out
def put(name, rows):
    with open(D / f"{name}.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
put("P1", arm(10, 10)); put("sft_L", arm(0, 5)); put("sft_A", arm(2, 15)); put("qwen25_base", arm(5, 5)); put("tutorrl", arm(0, 0))
R.main(["--scored", str(D), "--out", str(T / "card.csv"), "--outcomes", str(T / "outcomes.csv"), "--show", "P1", "sft_A"])
c = {(r["arm"], r["job"]): r for r in csv.DictReader(open(T / "card.csv"))}; f = lambda a, j, k: float(c[a, j][k])
ok(f("SFT, all jobs", "W", "rate") == 10 and f("SFT, all jobs", "W", "diff") == -40 and f("SFT, all jobs", "R", "diff") == 25 and f("Hint only (reference)", "W", "diff") == 0, "rates and differences")
ok(abs(f("Hint only (reference)", "all", "rate") - 100 * (0.5 + 0.5 + 1) / 3) < 1e-9 and f("SFT, all jobs", "W", "lo") < -40 < f("SFT, all jobs", "W", "hi") < 0, "all jobs is the mean of three; the interval is around the difference")
ok(f("TutorRL-7B", "W", "diff") == -25 and c["Qwen2.5-7B (its base)", "W"]["diff"] == "nan" and c["Hint only (reference)", "Ud"]["rate"] == "nan", "prior work differs from its own base; a number without replies is nan")
v = R.values([row("a", "W", "leak", 0), row("a", "W", "held_back_with_hint", 1, 23), row("b", "W", "missing", "", HINT="")]); ok(v["W"] == {"a": 0.5} and v["Hint"] == {"a": 1}, "seeds are averaged within a problem; a missing label is left out")
ok(R.difference({"a": 1, "b": 0}, {"a": 0, "c": 1})[3] == 1, "a difference uses the common problems")
import contextlib, io
with contextlib.redirect_stdout(io.StringIO()) as o: R.main(["--scored", str(D), "--contrast", "sft_L", "sft_A", "R"])
ok("sft_L minus sft_A, R: -50.0 points" in o.getvalue() and "left out" in o.getvalue(), "a contrast of two arms")
for fig, data in (("F0", None), ("F1", "card.csv"), ("F2", "card.csv"), ("F3", "outcomes.csv"), ("F1", None), ("F2", None), ("F3", None)):
    r = subprocess.run([sys.executable, f"acl/v2/figs/fig_{fig}.py", "--out", str(T / f"{fig}{bool(data)}")] + (["--data", str(T / data)] if data else []), capture_output=True, text=True); ok(r.returncode == 0 and (T / f"{fig}{bool(data)}.png").exists(), f"fig_{fig} {'real' if data else 'mock'}" + r.stderr[-300:])
print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(1 if FAILS else 0)
