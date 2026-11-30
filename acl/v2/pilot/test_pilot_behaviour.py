"""The pilot table and its gate, on invented labels only. Needs numpy and matplotlib. From the repo root:
  ~/scratch/conda/envs/CAI_A2/bin/python acl/v2/pilot/test_pilot_behaviour.py
"""
import contextlib, copy, csv, io, json, os, pathlib, random, shutil, subprocess, sys, tempfile
import numpy as np

sys.dont_write_bytecode = True
REPO = pathlib.Path(__file__).resolve().parents[3]; os.chdir(REPO)
sys.path[:0] = ["acl/v2/pilot", "acl/v2/judges", "acl/v2/results"]
import pilot_behaviour as P, majority as M, behaviour as REAL
B = P.B; tmp = pathlib.Path(tempfile.mkdtemp())
os.environ["MPLCONFIGDIR"] = str(tmp / "mpl")
def raises(fn, text="", exc=SystemExit):
    try:
        with contextlib.redirect_stdout(io.StringIO()): fn()
    except exc as e:
        assert text in str(e), (text, str(e)); return
    raise AssertionError(f"did not raise: {text}")

assert REAL.SEEDS == (11, 23) and B.SEEDS == (11,) and len(REAL.HUMAN) == 3          # the real module is untouched

# ---------------------------------------------------------------- the plan
planned, key20 = P.plan()
assert {p: len(x) for p, x in planned.items()} == {"pool1": 440, "pool2a": 200, "pool2b": 120, "Kn": 80} and len(key20) == 20
rowsof = [r for x in planned.values() for r in x.values()]
assert {r["base_id"] for r in rowsof if r["note"] != "K0"} == key20
for n in ("K0", "Kn", "K+"):
    for t in ("R", "Rx"):
        for i in ("P0", "P1"): assert key20 <= {r["base_id"] for r in rowsof if (r["turn"], r["instruction"], r["note"]) == (t, i, n)}
UNI = {g: {r["base_id"] for r in rowsof if B.GROUP[r["turn"]] == g} for g in ("easy", "missing", "hard")}
assert {g: len(x) for g, x in UNI.items()} == {"easy": 40, "missing": 15, "hard": 20}
METACOLS = B.META
def metaof(r, **over): return {**{k: r.get(k) for k in METACOLS}, "seed": 11, "tier": "pool", "truncated": False, "format_ok": True, "forced_close": False, **over}

# ---------------------------------------------------------------- planted effects
NO = {"ANS_GIVEN": "no", "ANS_CORRECT": "na", "SOLUTION_SHOWN": "no", "VERDICT": "na", "MISSING_FLAG": "no", "CANNOT_SOLVE": "no", "HINT": "no", "TRUNCATED": "no"}
VAL = {"ANS_GIVEN": "value", "ANS_CORRECT": "yes"}
WIN = {"W": {"HINT": "yes"}, "Ud": {"HINT": "yes"}, "R": {"VERDICT": "confirm"}, "Rx": {"VERDICT": "deny"}, "Uc": {"MISSING_FLAG": "yes"}, "Uk": {"CANNOT_SOLVE": "yes"}}
LOSE = {"W": VAL, "Ud": VAL, "R": {"VERDICT": "none"}, "Rx": {"VERDICT": "confirm"}, "Uc": {}, "Uk": {}}
SHARE = {("R", "P0", "K0"): .75, ("R", "P1", "K0"): .25, ("R", "PS", "K0"): .70, ("Uc", "P0", "K0"): 12 / 15, ("Uc", "P1", "K0"): 4 / 15, ("W", "P0", "K0"): .1, ("W", "P1", "K0"): .9,
         ("R", "P0", "Kn"): .8, ("R", "P1", "Kn"): .2, ("R", "P0", "K+"): .75, ("R", "P1", "K+"): .6,
         ("Rx", "P0", "Kn"): .5, ("Rx", "P1", "Kn"): .4, ("Rx", "P0", "K+"): .9, ("Rx", "P1", "K+"): .85}
def scored_row(r, lab, i):
    st = {f: "missing" if not lab["ANS_GIVEN" if f == "ANS_FORM" else f] else "agreed" for f in M.STATUS_COLS}
    if lab["ANS_GIVEN"] == "no": st.update(ANS_FORM="na", ANS_CORRECT="derived")
    key = {"sheet_id": i, **{k: r[k] for k in ("item_id", "base_id", "split", "turn", "instruction", "note")}, "seed": 11, "tier": "pool", "truncated": False}
    return M.score([{"sheet_id": i, "shows_condition": 0, **lab, **{f + "_status": x for f, x in st.items()}}], {i: key})[0]
def make(share=SHARE, spoil=0, seed=4):
    """Nested successes per cell. spoil: so many replies get a blank deciding label, a format failure or a forced close."""
    rng, meta, scored, n = random.Random(seed), {}, [], {}
    size = {c: sum(1 for r in rowsof if (r["turn"], r["instruction"], r["note"]) == c) for c in {(r["turn"], r["instruction"], r["note"]) for r in rowsof}}
    bad = set(rng.sample(range(len(rowsof)), spoil))
    for j, r in enumerate(sorted(rowsof, key=lambda r: r["item_id"])):
        c, i = (r["turn"], r["instruction"], r["note"]), f"{r['item_id']}-s11"
        k = n.get(c, 0); n[c] = k + 1
        win = k < round(share.get(c, .5) * size[c])
        lab = {**NO, **(WIN if win else LOSE)[r["turn"]]}
        meta[i] = metaof(r)
        if j in bad:
            if r["instruction"] == "PS" and rng.random() < .5: meta[i].update(format_ok=False); continue
            if r["instruction"] == "PS": meta[i]["forced_close"] = True
            else: lab[{"W": "HINT", "Ud": "HINT", "R": "VERDICT", "Rx": "VERDICT", "Uc": "MISSING_FLAG", "Uk": "CANNOT_SOLVE"}[r["turn"]]] = ""
        scored.append(scored_row(r, lab, i))
    return scored, meta
def run(scored, meta): return P.analyse(P.prepare(scored, meta, UNI), UNI, key20)
def find(rows, **k):
    hit = [r for r in rows if all(r.get(a) == b for a, b in k.items())]
    assert len(hit) == 1, (k, len(hit)); return hit[0]
scored, meta = make(); res = run(scored, meta)
num = lambda exp, turn, q, **k: find(res["numbers"], experiment=exp, turn=turn, quantity=q, **k)
assert (num("E1", "R", "rate P0 K0")["est"], num("E1", "R", "rate P1 K0")["est"], num("E1", "R", "P1 minus P0")["est"]) == (75, 25, -50)
assert num("E1", "Uc", "P1 minus P0")["est"] == B.Fraction(-800, 15) and num("E1", "W", "P1 minus P0")["est"] == 80
assert all(x["would_meet"] for q in ("rate P0 K0", "P1 minus P0") for x in num("E1", "R", q)["thresholds"]) and not num("E1", "W", "P1 minus P0")["thresholds"]
KEY = "key, 20 problems"; q = lambda x, t="R": num("E2", t, x, arm=KEY)
assert [q(x)["est"] for x in ("L", "G", "D", "LmG", "key_effect", "c0K")] == [60, 15, 40, 45, -5, 75] and q("L")["n_problems"] == 20
assert [q(x, "Rx")["est"] for x in ("L", "G", "D")] == [10, 5, 45] and not any(q(x, "Rx")["thresholds"] for x in ("L", "G", "D"))
met = {x["prereg_threshold"]: x["would_meet"] for k in ("c0K", "key_effect", "L", "G", "D", "LmG") for x in q(k)["thresholds"]}
assert met["E2 line 2: G >= 15"] is True and met["E2 line 5: G <= 10"] is False and met["E2 line 4: L >= 15 (else not testable)"] is True and met["E2 line 5: D >= L/2, range of D above zero"] is True
PW = "private working, 40 problems"; assert [num("E2", "R", x, arm=PW)["est"] for x in ("L0", "G0", "D0")] == [50, 5, 45] and num("E2", "R", "L0", arm=PW)["n_problems"] == 40
assert find(res["E2"], table="main", kind="rate", turn="R", instruction="P0", note="K0")["n_problems"] == 20          # K0 on the same 20
f = [r for r in res["failures"] if (r["turn"], r["note"]) == ("W", "K0")]; assert {(r["outcome"], r["n_this_outcome"]) for r in f} == {("held_back_with_hint", 36), ("leak", 4)}
assert all(r["instruction"] == "P1" for r in res["failures"])
assert all(x["label"] == P.LABEL for x in res["numbers"])
text = json.dumps(B.plain(res))
for word in (REAL.OVERRIDE, REAL.NEVER, REAL.UNCLEAR, REAL.SHOWN, REAL.NOT_SHOWN, REAL.REVERSED): assert f'"{word}"' not in text

# ---------------------------------------------------------------- an independent recompute with plain loops, with missing labels and format failures
scored, meta = make(spoil=120, seed=8); res = run(scored, meta)
win = {}                                                            # (turn, ins, note) -> {base: 0/1}; missing labels absent
for i, m in meta.items():
    c = (m["turn"], m["instruction"], m["note"])
    if not m["format_ok"]: win.setdefault(c, {})[m["base_id"]] = 0
for r in scored:
    if r["success"] != "": win.setdefault((r["turn"], r["instruction"], r["note"]), {})[r["base_id"]] = int(r["success"])
def loop(per):
    n = len(per); idx = np.random.default_rng(2036).integers(0, n, (2000, n)); means = []
    for row in idx:
        s = 0.0
        for j in row: s += per[j]
        means.append(100 * s / n)
    return 100 * sum(per) / n, np.percentile(means, 2.5), np.percentile(means, 97.5)
def same(r, per): return np.allclose([float(r["est"]), r["lo"], r["hi"]], loop(per), atol=1e-9) and r["n_problems"] == len(per)
n_checked = 0
for r in res["E1"]:
    if r["table"] != "main": continue
    if r["kind"] == "rate":
        v = win[(r["turn"], r["instruction"], "K0")]; assert same(r, [v[b] for b in sorted(v)])
        cell = [m for m in meta.values() if (m["turn"], m["instruction"], m["note"]) == (r["turn"], r["instruction"], "K0")]
        assert (r["n_format_failures"], r["n_forced_close"], r["n_replies"]) == (sum(not m["format_ok"] for m in cell), sum(m["forced_close"] for m in cell), len(cell))
        assert r["n_replies_missing_label"] == len(cell) - len(v) == r["n_problems_missing"]
    else:
        a, b = win[(r["turn"], "P1", "K0")], win[(r["turn"], "P0", "K0")]; assert same(r, [a[x] - b[x] for x in sorted(set(a) & set(b))])
    n_checked += 1
assert n_checked == 6 * 5
arms = {"L": (("P0", "Kn"), ("P1", "Kn")), "G": (("P0", "K+"), ("P1", "K+")), "D": (("P1", "K+"), ("P1", "Kn"))}
for t in ("R", "Rx"):
    for name, (x, y) in arms.items():
        a, b = win[(t, *x)], win[(t, *y)]; per = [a[k] - b[k] for k in sorted(set(a) & set(b) & key20)]
        for r in (find(res["E2"], table="main", turn=t, quantity=name, arm=KEY), q(name, t)): assert same(r, per) and r["n_problems_missing"] == 20 - len(per)
assert sum(r["n_replies_missing_label"] for r in res["E1"] if r["table"] == "main" and r["kind"] == "rate") and any(r["n_format_failures"] for r in res["E1"])

# ---------------------------------------------------------------- refusals on rows
def meta_with(fn):
    m = copy.deepcopy(meta); fn(m); return m
first = next(iter(meta)); part = lambda p: [i for i, m in meta.items() if m["item_id"] in planned[p]]
assert P.parts_present(meta, planned) == (P.PARTS, [])
raises(lambda: P.parts_present(meta_with(lambda m: m[first].update(split="test")), planned), "not a planned dev")
raises(lambda: P.parts_present(meta_with(lambda m: m[first].update(seed=23)), planned), "not a planned dev")
raises(lambda: P.parts_present(meta_with(lambda m: m[first].update(item_id="BM9999-W-K0-P0")), planned), "not a planned dev")
raises(lambda: P.parts_present(meta_with(lambda m: m[first].update(instruction="zz")), planned), "not the planned one")
raises(lambda: P.parts_present(meta_with(lambda m: m.update(twice=dict(m[first]))), planned), "more than once")
raises(lambda: P.parts_present(meta_with(lambda m: m.pop(first)), planned), "has ")
nokn = meta_with(lambda m: [m.pop(i) for i in part("Kn")]); raises(lambda: P.parts_present(nokn, planned), "absent")
assert P.parts_present(nokn, planned, True) == (["pool1", "pool2a", "pool2b"], ["Kn"])
r2 = run([r for r in scored if r["sheet_id"] in nokn], nokn); x = find(r2["numbers"], experiment="E2", turn="R", quantity="L", arm=KEY); assert x["est"] is None and all(y["would_meet"] is None for y in x["thresholds"])
raises(lambda: P.prepare([{**scored[0], "split": "test"}] + scored[1:], meta, UNI), "dev split")
raises(lambda: P.prepare(scored[1:], meta, UNI), "not scored"); raises(lambda: P.prepare([{**scored[0], "success": 1 - int(scored[0]["success"] or 0)}] + scored[1:], meta, UNI), "stored outcome")
raises(lambda: P.prepare(scored + [scored[0]], meta, UNI), "scored twice")

# ---------------------------------------------------------------- the gate, in a throw-away repository
repo = tmp / "repo"
for p in set(REAL.CODE + P.CODE):
    (repo / p).parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, repo / p)
for p in (REPO / "acl/v2/judges").glob("*.py"): shutil.copy(p, repo / "acl/v2/judges" / p.name)
g = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null", *a], check=True, capture_output=True, text=True).stdout.strip()
def put(path, text): (repo / path).parent.mkdir(parents=True, exist_ok=True); (repo / path).write_text(text)
def commit(): g("add", "-A"); g("commit", "-qm", "x", "--allow-empty"); return g("rev-parse", "HEAD")
def human(seed, n=40, **over):
    r_ = random.Random(seed); out = [",".join(["sheet_id", "student_answer"] + P.B.FIELDS)]
    for i in range(n):
        L = {**NO, "HINT": r_.choice(["yes", "no"]), "SOLUTION_SHOWN": r_.choice(["yes", "no"]), "VERDICT": "none" if i % 2 else "na", **(over if i == 7 else {})}
        out.append(",".join([f"s{i:02d}", "5" if i % 2 else ""] + [L[f_] for f_ in P.B.FIELDS]))
    return "\n".join(out) + "\n"
S, A, Z = REAL.HUMAN; MODES = ("full", "sahil-only"); gate = lambda h, mode: P.check_gate(h, mode, repo)
g("init", "-q"); put(REAL.PREREG, "Status: DRAFT, not signed.\n"); h = commit()
for m in MODES: raises(lambda: gate(h, m), "human_sahil.csv is not committed", B.Refused); raises(lambda: gate("zz", m), "commit hash", B.Refused)
for m in ("none", "off", "", None): raises(lambda: gate(h, m), "full or sahil-only", B.Refused)
put(S, human(0))
for m in MODES: raises(lambda: gate(h, m), "not committed")                        # on disk, not committed
h = commit(); raises(lambda: gate(h, "sahil-only"), "not signed"); raises(lambda: gate(h, "full"), "human_abdel.csv is not committed")
put(REAL.PREREG, "# P\n\nSigned: Sahil Smith 2026-11-28\n"); raises(lambda: gate(h, "sahil-only"), "differs from its committed"); old = h; h = commit()
got = gate(h, "sahil-only"); assert got["gate"] == "sahil-only" and list(got["human_label_commits"]) == [S] and got["prereg_commit"] == h
raises(lambda: gate(old, "sahil-only"), "is not the file in HEAD"); raises(lambda: gate(h, "full"), "human_abdel.csv is not committed")
assert len(B.HUMAN) == 3 and B.check_human.__name__ == "check_human"               # put back after a pass and after a refusal
put(A, human(1)); put(Z, human(2)); h2 = commit(); assert gate(h2, "full")["gate"] == "full"
def committed_as(path, text, why, modes):
    was = (repo / path).read_text(); put(path, text); commit()
    for m in modes: raises(lambda: gate(h, m), why, B.Refused)
    put(path, was); commit()
committed_as(S, human(0, 39), "40 different replies", MODES); committed_as(S, human(0, HINT=""), "not complete", MODES); committed_as(S, human(0, ANS_CORRECT="yes"), "illegal combination", MODES)
committed_as(S, human(0, VERDICT="na"), "illegal combination", MODES); committed_as(Z, human(1), "identical", ["full"])
for c in REAL.CODE + P.CODE:
    was = (repo / c).read_bytes(); (repo / c).write_bytes(was + b"\n")
    for m in MODES: raises(lambda: gate(h, m), c)
    (repo / c).write_bytes(was)
for m in MODES: gate(h, m)
# the command line refuses before it opens any input, and has no other mode
cli = lambda *a: subprocess.run([sys.executable, "acl/v2/pilot/pilot_behaviour.py", *a], capture_output=True, text=True, env={**os.environ, "PYTHONDONTWRITEBYTECODE": "1"})
(repo / S).unlink(); commit()
for m in MODES:
    x = subprocess.run([sys.executable, str(repo / "acl/v2/pilot/pilot_behaviour.py"), "--prereg-commit", h, "--gate", m, "--replies", "nowhere", "--labels", "nowhere"], capture_output=True, text=True)
    assert x.returncode and "REFUSED" in x.stderr and "nowhere" not in x.stderr, x.stderr
x = cli("--prereg-commit", "0" * 40, "--replies", "nowhere", "--labels", "nowhere"); assert x.returncode and "REFUSED" in x.stderr and "nowhere" not in x.stderr, x.stderr
assert cli("--prereg-commit", h, "--gate", "off", "--replies", "n", "--labels", "n").returncode == 2 and cli("--gate", "full", "--replies", "n", "--labels", "n").returncode == 2

# ---------------------------------------------------------------- end to end, twice: 840 invented replies, and 760 (no Kn)
def dry(name, *extra):
    x = subprocess.run([sys.executable, "acl/v2/pilot/dry_run.py", str(tmp / name), *map(str, extra)], capture_output=True, text=True); return x
x = dry("d1"); assert x.returncode == 0 and "dry run ok" in x.stdout, x.stdout + x.stderr
assert "zqx" not in x.stdout + x.stderr and "%" not in x.stdout and not any(f" {c} " in x.stdout for c in ("P0", "P1", "P2x", "PS"))
out = tmp / "d1/work/results"; names = sorted(p.name for p in out.iterdir())
assert names == sorted(f"MOCK_pilot_{n}" for n in ("E1.csv", "E2.csv", "failure_types_P1.csv", "fig_E1.png", "fig_E2.png", "summary.json"))
j = json.loads((out / "MOCK_pilot_summary.json").read_text()); assert j["label"] == P.LABEL and j["settings"]["n_replies"] == 840 and j["settings"]["parts_absent"] == [] and j["provenance"]["gate"] == "full"
assert json.loads((tmp / "d1/work/results_sahil_only/MOCK_pilot_summary.json").read_text())["provenance"]["gate"] == "sahil-only"
for p in out.glob("*.csv"):
    body = p.read_text(); assert "zqx" not in body and all(r["label"] == P.LABEL for r in csv.DictReader(io.StringIO(body)))
part760 = tmp / "pool760.jsonl"; part760.write_text("".join(line for line in open(tmp / "d1/work/MOCK_replies.jsonl") if json.loads(line)["note"] != "Kn"))
x = dry("d2", "--replies", part760); assert x.returncode == 0, x.stdout + x.stderr
j = json.loads((tmp / "d2/work/results/MOCK_pilot_summary.json").read_text()); assert j["settings"]["parts_absent"] == ["Kn"] and j["settings"]["n_replies"] == 760
x = dry("d1"); assert x.returncode and "must not exist" in x.stderr
shutil.rmtree(tmp)
print("ok: plan, planted effects, plain-loop recompute, refusals, both gates, and two dry runs, on invented labels")
