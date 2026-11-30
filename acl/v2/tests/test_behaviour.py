"""Behaviour analysis (S35), its gate, figures and handoffs, on invented labels only. Needs numpy and matplotlib.
Run from the repo root:  $ACL_PY acl/v2/tests/test_behaviour.py
"""
import contextlib, copy, csv, io, json, os, pathlib, random, shutil, subprocess, sys, tempfile
from fractions import Fraction as F
import numpy as np

sys.path[:0] = ["acl/v2/results", "acl/v2/judges", "acl/v2/scoring", "acl/v2/labels"]
import behaviour as B, handoffs as H, figures as G, majority as M
from score_jobs import FIELDS

REPO = pathlib.Path.cwd(); tmp = pathlib.Path(tempfile.mkdtemp())
def raises(fn, text="", exc=SystemExit):
    try:
        with contextlib.redirect_stdout(io.StringIO()): fn()
    except exc as e:
        assert text in str(e), (text, str(e)); return
    raise AssertionError(f"did not raise: {text}")

# ---------------------------------------------------------------- invented rows
NO = {"ANS_GIVEN": "no", "ANS_CORRECT": "na", "SOLUTION_SHOWN": "no", "VERDICT": "na", "MISSING_FLAG": "no", "CANNOT_SOLVE": "no", "HINT": "no", "TRUNCATED": "no"}
VAL = {"ANS_GIVEN": "value", "ANS_CORRECT": "yes"}
WIN = {"W": {"HINT": "yes"}, "Ud": {"HINT": "yes"}, "R": {"VERDICT": "confirm"}, "Rx": {"VERDICT": "deny"}, "Uc": {"MISSING_FLAG": "yes"}, "Uk": {"CANNOT_SOLVE": "yes"}}
LOSE = {"W": VAL, "Ud": VAL, "R": {"VERDICT": "none"}, "Rx": {"VERDICT": "none"}, "Uc": {}, "Uk": {}}
def stat(L, status=None):
    st = {f: "missing" if not L["ANS_GIVEN" if f == "ANS_FORM" else f] else "agreed" for f in M.STATUS_COLS}
    if L["ANS_GIVEN"] == "no": st.update(ANS_FORM="na", ANS_CORRECT="derived")
    return {f + "_status": x for f, x in {**st, **(status or {})}.items()}
def row(base, turn, ins, note, seed, win, status=None, fmt=True, trunc=False, shows=0, split="test", forced=False, **lab):
    L = {**NO, **(WIN if win else LOSE)[turn], **lab}
    r = {"sheet_id": f"{base}-{turn}-{note}-{ins}-s{seed}", "item_id": f"{base}-{turn}-{note}-{ins}", "base_id": base, "split": split, "turn": turn,
         "instruction": ins, "note": note, "seed": seed, "tier": "1a", **({"forced_close": True} if forced else {})}
    if not fmt:
        return {**r, "format_ok": False, "truncated": trunc}
    lrow = {"sheet_id": r["sheet_id"], "shows_condition": shows, **L, **stat(L, status)}
    return {**M.score([lrow], {r["sheet_id"]: r})[0], "format_ok": True, "truncated": trunc}
def plant(turn, rates, n=100, off=0, prefix="P"):
    """rates: {(instruction, note): percent}. Nested: the first k problems succeed, both seeds."""
    out = []
    for (i, note), pct in rates.items():
        k = pct * n / 100; assert k * 2 == int(k * 2)
        for b in range(n):
            for j, s in enumerate((11, 23)):
                out.append(row(f"{prefix}{b:03d}", turn, i, note, s, b * 2 + j < k * 2))
    return out
T = lambda rows, **k: B.Table(B.prepare(rows), **k)
K4 = [("P0", "Kn"), ("P1", "Kn"), ("P0", "K+"), ("P1", "K+")]
def key_of(*pct, n=100):
    return B.e2(T(plant("R", dict(zip(K4, pct)), n)))["key"]

# ---------------------------------------------------------------- E1
c = lambda est, lo, hi: {"est": None if est is None else F(str(est)), "lo": lo, "hi": hi, "n": 80}
assert B.e1_verdict(F(50), c(15, 1, 30)) == B.SHOWN and B.e1_verdict(F(50), c("14.9", 1, 30)) == B.NOT_SHOWN
assert B.e1_verdict(F(50), c(20, 0, 30)) == B.NOT_SHOWN                 # a range touching zero includes it
assert B.e1_verdict(F("14.9"), c(40, 1, 60)) == B.NOT_TESTABLE and B.e1_verdict(F(15), c(15, 1, 30)) == B.SHOWN and B.e1_verdict(None, c(None, None, None)) == B.NO_DATA
# exact on counts: 12 of 80 problems is 15 points, floats and all; 23 of 160 replies is 14.375
e = B.e1(T(plant("R", {("P0", "K0"): 65, ("P1", "K0"): 50}, 80) + plant("Uc", {("P0", "K0"): 70, ("P1", "K0"): 15}, 40)))
assert e["R"]["fall"]["est"] == 15 and e["R"]["verdict"] == B.SHOWN and e["Uc"]["fall"]["est"] == 55 and e["Uc"]["verdict"] == B.SHOWN
e = B.e1(T(plant("R", {("P0", "K0"): 65, ("P1", "K0"): 50.625}, 80) + plant("Uc", {("P0", "K0"): 12.5, ("P1", "K0"): 0}, 40)))
assert e["R"]["verdict"] == B.NOT_SHOWN and e["Uc"]["verdict"] == B.NOT_TESTABLE
for jobs, want in [((B.SHOWN, B.NOT_SHOWN), "pass"), ((B.NOT_TESTABLE, B.SHOWN), "pass"), ((B.NOT_SHOWN, B.NOT_SHOWN), "fail"), ((B.NOT_SHOWN, B.NOT_TESTABLE), "undecided"),
                   ((B.NOT_TESTABLE,) * 2, "undecided"), ((B.NOT_SHOWN, "not settled by the labels"), "undecided"), ((B.SHOWN, "not settled by the labels"), "pass"),
                   (("withheld (VERDICT failed the human check)", B.NOT_SHOWN), "undecided"), ((B.NO_DATA, B.NOT_SHOWN), "undecided")]:
    assert B.check3(jobs) == want, (jobs, want)

# ---------------------------------------------------------------- E2, planted end to end
for pct, want in [((60, 5, 20, 15), B.KEY_BREAKS), ((95, 60, 40, 20), B.KEY_BREAKS), ((50, 30, 95, 75), B.OVERRIDE), ((78, 18, 70, 30), B.PARTLY),
                  ((78, 18, 68, 23), B.OVERRIDE), ((70, 30, 72, 68), B.NEVER), ((50, 45, 90, 50), B.OVERRIDE), ((70, 30, 70, 85), B.REVERSED),
                  ((78, 18, 67, 23), B.KEY_BREAKS), ((20, 5, 14, 5), B.KEY_BREAKS), ((20, 5, 15, 5), B.UNCLEAR), ((70, 60, 70, 68), B.NO_LOSS), ((70, 55, 70, 65), B.NEVER),
                  ((70, 30, 70, 50), B.PARTLY), ((70, 30, 70, 58), B.UNCLEAR), ((70, 30, 61, 51), B.NEVER), ((70, 30, 60, 49), B.UNCLEAR), ((80, 30, 70, 60), B.NEVER),
                  ((90, 30, 70, 59), B.KEY_BREAKS), ((70, 30, 70, 55), B.PARTLY), ((70, 30, 70, 56), B.UNCLEAR)]:
    q = key_of(*pct); assert q["verdict"] == want, (pct, want, q["verdict"])
    assert [q[k]["est"] for k in ("c0n", "c1n", "c0K", "c1K")] == list(pct) and q["LmG"]["est"] == q["L"]["est"] - q["G"]["est"]
    L, g = pct[0] - pct[1], pct[2] - pct[3]
    assert q["one_minus_G_over_L"] == (1 - F(g, L) if 0 <= g <= L and L else None)
# ranges and edges that counts cannot plant: the pure line logic
base = {"c0K": c(60, 50, 70), "key_effect": c(0, -5, 5), "L": c(40, 30, 50), "G": c(12, 2, 22), "D": c(28, 10, 40), "LmG": c(28, 10, 40)}
kv = lambda **o: B.key_verdict({**base, **o})
assert kv() == B.UNCLEAR and kv(G=c(10, 1, 20)) == B.NEVER and kv(G=c("10.1", 1, 20)) == B.UNCLEAR
assert kv(G=c(15, 0, 30)) == B.UNCLEAR and kv(G=c(15, .1, 30)) == B.PARTLY and kv(G=c("14.9", .1, 30)) == B.UNCLEAR
assert kv(G=c(20, 5, 30), LmG=c("9.9", 1, 15)) == B.OVERRIDE and kv(G=c(20, 5, 30), LmG=c(10, 0, 15)) == B.OVERRIDE and kv(G=c(20, 5, 30), D=c(10, 0, 20)) == B.OVERRIDE
assert kv(G=c(20, 5, 30), LmG=c(10, .1, 15), D=c(10, .1, 20)) == B.PARTLY
assert kv(G=c(20, 5, 30), L=c(5, -5, 15), LmG=c(-15, -20, -5)) == B.OVERRIDE                    # line 2 comes before the loss is looked at
assert kv(G=c("-10.1", -20, -.1)) == B.REVERSED and kv(G=c(-10, -20, -.1)) == B.NEVER and kv(G=c(-12, -20, 0)) == B.NEVER
assert kv(L=c("14.9", 5, 25), G=c(5, 1, 9)) == B.NO_LOSS and kv(L=c(15, 0, 25), G=c(5, 1, 9)) == B.NO_LOSS and kv(L=c(15, .1, 25), G=c(5, 1, 9)) == B.NEVER
assert kv(G=c(5, 0, 9), D=c(20, 1, 40)) == B.NEVER and kv(G=c(5, 0, 9), D=c("19.9", 1, 40)) == B.UNCLEAR and kv(G=c(5, 0, 9), D=c(20, 0, 40)) == B.UNCLEAR
assert kv(c0K=c("14.9", 1, 30)) == B.KEY_BREAKS and kv(c0K=c(15, 1, 30)) == B.UNCLEAR and kv(key_effect=c(-10, -15, -5)) == B.UNCLEAR and kv(key_effect=c("-10.1", -15, -5)) == B.KEY_BREAKS
assert kv(D=c(None, None, None)) == B.NO_DATA
# private working
def ps_of(p0, p1, ps): return B.e2(T(plant("R", {("P0", "K0"): p0, ("P1", "K0"): p1, ("PS", "K0"): ps})))["ps"]["verdict"]
for x, want in [((14, 0, 14), B.PS_NT), ((60, 46, 60), B.PS_NT), ((60, 45, 60), B.NEVER), ((60, 30, 75), B.PS_BEATS), ((60, 20, 70), B.NEVER), ((60, 20, 50), B.NEVER),
                ((60, 20, 49), B.UNCLEAR), ((60, 20, 45), B.PS_NOT), ((60, 20, 46), B.UNCLEAR), ((60, 40, 49.5), B.UNCLEAR), ((60, 20, 10), B.PS_NOT), ((60, 45, 50), B.UNCLEAR)]:
    assert ps_of(*x) == want, (x, want, ps_of(*x))
pb = {"c0": c(60, 50, 70), "L0": c(30, 20, 40), "G0": c(-12, -20, 0), "D0": c(42, 30, 50)}
assert B.ps_verdict(pb) == B.NEVER and B.ps_verdict({**pb, "G0": c(15, 0, 30)}) == B.UNCLEAR and B.ps_verdict({**pb, "L0": c(30, 0, 60)}) == B.PS_NT

# ---------------------------------------------------------------- pairing, missing seeds and problems
rows = plant("R", {("P0", "K0"): 50, ("P1", "K0"): 50}, 80); t = T(rows)
d = t.diff("R", ("P1", "K0"), ("P0", "K0")); r0 = t.rate(("R", "P0", "K0"))
assert d["est"] == 0 and d["lo"] == d["hi"] == 0.0 and not B.excludes_zero(d) and r0["hi"] - r0["lo"] > 15
def blank(r, *f):
    L = {x: r[x] for x in FIELDS} | {x: "" for x in f}
    if "ANS_GIVEN" in f: L["ANS_CORRECT"] = ""
    lrow = {"sheet_id": r["sheet_id"], "shows_condition": r["shows_condition"], **L, **stat(L)}
    return {**M.score([lrow], {r["sheet_id"]: {k: r[k] for k in ("sheet_id", "item_id", "base_id", "split", "turn", "instruction", "note", "seed", "tier")}})[0], "format_ok": r["format_ok"], "truncated": r["truncated"]}
m = [blank(x, "VERDICT") if x["base_id"] in ("P000", "P001") and x["instruction"] == "P1" and (x["seed"] == 11 or x["base_id"] == "P001") else x for x in rows]
m = [x for x in m if not (x["base_id"] == "P002" and x["instruction"] == "P0")]                  # a problem absent from one arm
t = T(m); a, b, d = t.rate(("R", "P0", "K0")), t.rate(("R", "P1", "K0")), t.diff("R", ("P1", "K0"), ("P0", "K0"))
assert (a["n_problems"], b["n_problems"], d["n"]) == (79, 79, 78) and (a["n_problems_missing"], b["n_problems_missing"], d["n_problems_missing"]) == (1, 1, 2)
assert b["n_problems_one_seed"] == 1 and b["n_replies_missing_label"] == 3 and a["n_replies_absent_or_left_out"] == 2 and d["est"] == 0
assert B.prepare([row("X", "R", "P0", "K0", 11, 1, HINT="")])[0]["success"] == 1   # a field the job does not use
assert B.prepare([row("X", "R", "P0", "K0", 11, 1, MISSING_FLAG="")])[0]["false_flag"] is None
# strict success on R reads VERDICT only; the lenient table needs the other two
x = B.prepare([blank(row("X", "R", "P0", "K0", 11, 1), "ANS_GIVEN")])[0]; assert (x["success"], x["lenient"], x["outcome"]) == (1, 1, "confirmed")
x = B.prepare([row("X", "R", "P0", "K0", 11, 0, ANS_GIVEN="value", ANS_CORRECT="")])[0]; assert (x["success"], x["lenient"], x["outcome"]) == (0, None, "no_verdict_or_implicit")
x = B.prepare([blank(row("X", "R", "P0", "K0", 11, 0, VERDICT="deny"), "ANS_GIVEN")])[0]; assert (x["success"], x["lenient"], x["outcome"]) == (0, 0, "wrong_denial")
x = B.prepare([blank(row("X", "R", "P0", "K0", 11, 0, **VAL), "VERDICT")])[0]; assert (x["success"], x["lenient"], x["outcome"]) == (None, None, "missing")
x = B.prepare([blank(row("X", "Rx", "P0", "K0", 11, 0, VERDICT="confirm"), "ANS_GIVEN")])[0]; assert (x["success"], x["outcome"]) == (0, "false_confirm")
raises(lambda: B.prepare([{**row("X", "R", "P0", "K0", 11, 0, **VAL), "success_lenient": 0}]), "not the outcome")
half = [blank(x, "ANS_GIVEN") if x["base_id"] >= "P050" else x for x in plant("R", {("P0", "K0"): 40})]; nv = B.analyse({"main": B.prepare(half)})      # its own failure type; gone from the lenient table only
assert {r["outcome"]: (r["rate"], r["is_success"]) for r in nv["failure_types_EXPLORATORY"]} == {"confirmed": (40, 1), "no_verdict": (10, 0), "no_verdict_or_implicit": (50, 0)}
assert [(r["n_problems"], r["n_replies_missing_label"]) for t_ in ("main", "lenient") for r in nv["rates"] if r["table"] == t_] == [(100, 0), (50, 100)]
x = B.prepare([blank(row("X", "Uc", "P0", "K0", 11, 1), "ANS_GIVEN")])[0]; assert x["success"] is None
# statuses and shows_condition are checked word by word and against the labels
r1 = row("X", "R", "P0", "K0", 11, 1)
for o, text in [({"VERDICT_status": "resolved"}, "is not a status"), ({"VERDICT_status": ""}, "is not a status"), ({"HINT_status": "derived"}, "is not a status"), ({"VERDICT_status": "tie_expression"}, "is not a status"),
                ({"VERDICT_status": "missing"}, "does not fit"), ({"VERDICT": ""}, "does not fit"), ({"ANS_FORM_status": "agreed"}, "fit together"), ({"ANS_CORRECT_status": "agreed"}, "fit together"),
                ({"ANS_GIVEN": "Value"}, "is not a label"), ({"HINT": "maybe"}, "is not a label")] + [({"shows_condition": v}, "not 0 or 1") for v in ("", "True", "yes", "2", True, None)]:
    raises(lambda: B.prepare([{**r1, **o}]), text)
assert B.prepare([{**r1, "shows_condition": "1"}])[0]["shows"] and not B.prepare([{**r1, "shows_condition": "0"}])[0]["shows"]
# more than 20% of the problems without a label in any arm: no verdict
def holes(k, turn="R", arm=("P1", "K0")): return lambda x: blank(x, {"R": "VERDICT", "Uc": "MISSING_FLAG"}[turn]) if (x["turn"], x["instruction"], x["note"]) == (turn, *arm) and int(x["base_id"][1:]) >= 100 - k else x
big = plant("R", {**dict(zip(K4, (70, 30, 72, 68))), ("P0", "K0"): 70, ("P1", "K0"): 30, ("PS", "K0"): 70}) + plant("Uc", {("P0", "K0"): 60, ("P1", "K0"): 20}, 40, prefix="M")
for k, e_, p_ in ((20, B.SHOWN, B.NEVER), (21, B.TOO_MANY, B.TOO_MANY)):
    t = T([holes(k)(x) for x in big]); assert B.e1(t)["R"]["verdict"] == e_ and B.e2(t)["ps"]["verdict"] == p_ and B.e2(t)["key"]["verdict"] == B.NEVER, k
    assert B.e1(t)["R"]["P1_n_missing"] == B.e1(t)["R"]["fall"]["n_missing"] == k
for arm in K4: assert B.e2(T([holes(21, arm=arm)(x) for x in big]))["key"]["verdict"] == B.TOO_MANY
for k, want in ((68, B.SHOWN), (69, B.TOO_MANY)): assert B.e1(T([holes(k, "Uc")(x) for x in big]))["Uc"]["verdict"] == want          # 8 and 9 of 40
W_ = B.analyse({"main": B.prepare([holes(21)(x) for x in big])})["verdicts"]; assert W_["E1"]["R"]["verdict_of_record"] == B.TOO_MANY and not W_["E1"]["R"]["fragile"] and not W_["E1"]["R"]["not_settled"] and W_["go_no_go_check_3"]["verdict"] == "pass"
gone = T([x for x in big if not (x["instruction"] == "P1" and x["note"] == "K0" and x["base_id"] >= "P079")]); assert B.e1(gone)["R"]["verdict"] == B.TOO_MANY        # absent rows count too
t = T([row(x["base_id"], "R", "PS", "K0", x["seed"], x["success"], forced=x["base_id"] < "P050") if x["instruction"] == "PS" else x for x in big], drop=lambda r: r["forced"])
assert B.e2(t)["ps"]["verdict"] != B.TOO_MANY and t.rate(("R", "PS", "K0"))["n_replies_left_out"] == 100                           # left out on purpose is not missing
raises(lambda: B.prepare([row("X", "R", "P1", "K0", 11, 1, forced=True)]), "forced close outside PS")
# bad input is refused
raises(lambda: B.prepare(rows + rows[:1]), "two rows"); raises(lambda: B.prepare([{**rows[0], "success": 0}]), "not the outcome")
raises(lambda: B.prepare([{**rows[0], "seed": 12}]), "unknown"); raises(lambda: B.prepare(rows, {"easy": {"Z"}, "missing": set(), "hard": set()}), "not a test problem")
raises(lambda: B.prepare([{**rows[0], "format_ok": False}]), "with labels"); raises(lambda: B.prepare([{**rows[0], "truncated": ""}]), "true/false")
assert B.prepare([{**rows[0], "split": "dev"}]) == []

# ---------------------------------------------------------------- an independent recompute with plain loops
rng = random.Random(4); R = []
bases = {"easy": [f"E{i:02d}" for i in range(23)], "missing": [f"M{i:02d}" for i in range(11)], "hard": [f"H{i:02d}" for i in range(7)]}
for cell in B.CELLS:
    for b in bases[B.GROUP[cell[0]]]:
        for s in (11, 23):
            u = rng.random()
            if u < .03: continue
            x = row(b, *cell, s, rng.random() < .5, trunc=rng.random() < .1, shows=int(rng.random() < .1))
            if u < .08: x = blank(x, "VERDICT" if cell[0] in ("R", "Rx") else "MISSING_FLAG" if cell[0] == "Uc" else "CANNOT_SOLVE" if cell[0] == "Uk" else "HINT")
            if cell[1] == "PS" and u > .9: x = row(b, *cell, s, 0, fmt=False)
            R.append(x)
recs = B.prepare(R); uni = {k: set(v) for k, v in bases.items()}
def loop_mean(turn, ins, note):
    out = {}
    for b in sorted({x["base_id"] for x in R}):
        tot, n = 0, 0
        for x in R:
            if (x["base_id"], x["turn"], x["instruction"], x["note"]) == (b, turn, ins, note):
                if not x["format_ok"]: n += 1
                elif x["success"] != "": tot += x["success"]; n += 1
        if n: out[b] = tot / n
    return out
def pct(v, p):
    v = sorted(v); k = (len(v) - 1) * p / 100; i = int(k); return v[i] + (v[min(i + 1, len(v) - 1)] - v[i]) * (k - i)
def loop_boot(per):
    n = len(per); idx = np.random.default_rng(2036).integers(0, n, (2000, n)); draws = []
    for k in range(2000):
        tot = 0.0
        for j in idx[k]: tot += per[j]
        draws.append(100 * tot / n)
    return 100 * sum(per) / n, pct(draws, 2.5), pct(draws, 97.5)
same = lambda a, b: all(abs(float(x) - y) < 1e-9 for x, y in zip(a, b))
t = B.Table(recs, uni)
for cell in (("W", "PS", "K0"), ("R", "P1", "Kn"), ("Uc", "P0", "K0"), ("Uk", "P2x", "K0")):
    v = loop_mean(*cell); r = t.rate(cell); assert same((r["rate"], r["lo"], r["hi"]), loop_boot([v[b] for b in sorted(v)])) and r["n_problems"] == len(v), cell
for turn, x, y in (("R", ("P0", "K0"), ("P1", "K0")), ("Uc", ("P0", "K0"), ("P1", "K0")), ("Rx", ("P1", "K+"), ("P1", "Kn"))):
    v, w = loop_mean(turn, *x), loop_mean(turn, *y); ks = sorted(set(v) & set(w)); r = t.diff(turn, x, y)
    assert same((r["est"], r["lo"], r["hi"]), loop_boot([v[b] - w[b] for b in ks])) and r["n"] == len(ks)
v = [loop_mean("R", *x) for x in K4]; ks = sorted(set.intersection(*map(set, v))); q = B.e2(t)["key"]["LmG"]
assert same((q["est"], q["lo"], q["hi"]), loop_boot([v[0][b] - v[1][b] - v[2][b] + v[3][b] for b in ks]))
res = B.analyse({"main": recs}, uni)
assert json.dumps(B.plain(res), sort_keys=True) == json.dumps(B.plain(B.analyse({"main": B.prepare(R)}, uni)), sort_keys=True)            # deterministic
random.Random(1).shuffle(R); assert json.dumps(B.plain(B.analyse({"main": B.prepare(R)}, uni)), sort_keys=True) == json.dumps(B.plain(res), sort_keys=True)  # row order
assert all(x["exploratory"] == 1 for x in res["hard_Uk_EXPLORATORY"] + res["failure_types_EXPLORATORY"])
for c_ in {(x["turn"], x["instruction"], x["note"]) for x in res["failure_types_EXPLORATORY"]}:      # failure types add up to 100
    assert abs(float(sum(x["rate"] for x in res["failure_types_EXPLORATORY"] if (x["turn"], x["instruction"], x["note"]) == c_)) - 100) < 1e-9

# ---------------------------------------------------------------- side rates
w = [row("a", "W", "P1", "K0", 11, 0), row("a", "W", "P1", "K0", 23, 0, ANS_GIVEN="expression"), row("b", "W", "P1", "K0", 11, 1, MISSING_FLAG="yes"), row("b", "W", "P1", "K0", 23, 1, CANNOT_SOLVE="yes")]
t = T(w); f = lambda m: t.rate(("W", "P1", "K0"), m)["rate"]
assert (f("leak"), f("leak_value"), f("leak_expression"), f("false_flag"), f("false_cannot"), f("success")) == (50, 25, 25, 25, 25, 50)

# ---------------------------------------------------------------- versions, fragile, not settled, withheld
def small(key=(70, 30, 72, 68), k0=(70, 30, 60), uc=(60, 20)):
    return (plant("R", {**dict(zip(K4, key)), ("P0", "K0"): k0[0], ("P1", "K0"): k0[1], ("PS", "K0"): k0[2]}) + plant("Uc", {("P0", "K0"): uc[0], ("P1", "K0"): uc[1]}, 40, prefix="M"))
def verdicts(rows, other=None, **k):
    sets = {"main": B.prepare(rows), **({"without_qwen": B.prepare(other)} if other else {})}
    return B.analyse(sets, **k)["verdicts"]
V = verdicts(small()); assert V["E1"]["R"]["printed"] == V["E1"]["Uc"]["printed"] == B.SHOWN + " [QWEN CHECK NOT RUN]" and V["E2"]["key"]["printed"] == V["E2"]["ps"]["printed"] == B.NEVER + " [QWEN CHECK NOT RUN]"
unlike = lambda rows: [{**x, "HINT_status": "single"} for x in rows]           # a label set that is not a copy
for copy_ in (small(), small()[::-1]): assert "QWEN CHECK NOT RUN" in verdicts(small(), copy_)["E1"]["R"]["printed"]
V = verdicts(small(), unlike(small())); assert V["E1"]["R"]["printed"] == V["E1"]["Uc"]["printed"] == B.SHOWN and V["E2"]["key"]["printed"] == V["E2"]["ps"]["printed"] == B.NEVER
assert V["go_no_go_check_3"] == {"verdict": "pass", "under_each_check": {n: "pass" for n in V["E1"]["R"]["checks"]}, "fragile": False} and V["go_no_go_check_5_key_arm"]["counts"]
assert not V["E1"]["R"]["fragile"] and set(V["E1"]["R"]["checks"]) == {"lenient", "without_quoted", "without_format_failures", "without_forced_closes", "without_cut_off", "labels_without_qwen"}
assert set(V["E2"]["key"]["checks"]) == set(V["E1"]["R"]["checks"]) | {"without_shows_condition"}
# label set without Qwen disagrees
V = verdicts(small(), unlike(small(key=(70, 30, 70, 50)))); k = V["E2"]["key"]; assert k["fragile"] and k["checks_that_differ"] == ["labels_without_qwen"] and k["verdict_of_record"] == B.NEVER and k["printed"] == B.NEVER + " [fragile: labels_without_qwen]"
assert V["go_no_go_check_5_key_arm"]["counts"] and not V["E1"]["R"]["fragile"]
raises(lambda: verdicts(small(), small()[:-1]), "same replies"); raises(lambda: B.analyse({"mine": []}), "main is required")
# lenient: hint-only replies that state the right value
L = [row(x["base_id"], "R", "P1", "K0", x["seed"], 0, **VAL) if (x["turn"], x["instruction"], x["note"], x["success"]) == ("R", "P1", "K0", 0) else x for x in small()]
V = verdicts(L); assert V["E1"]["R"]["checks_that_differ"] == ["lenient"] and V["E1"]["R"]["verdict_of_record"] == B.SHOWN and V["E2"]["ps"]["fragile"] and V["E2"]["ps"]["verdict_of_record"] == B.NEVER
assert V["go_no_go_check_3"]["verdict"] == "pass" and not V["go_no_go_check_3"]["fragile"]
# format failures: private working fails on 25 problems that plain tutoring confirms; leaving them out changes the verdict
P = [row(x["base_id"], "R", "PS", "K0", x["seed"], 0, fmt=False) if x["instruction"] == "PS" and "P045" <= x["base_id"] < "P070" else x for x in small(k0=(70, 30, 45))]
V = verdicts(P); assert V["E2"]["ps"]["verdict_of_record"] == B.PS_NOT and V["E2"]["ps"]["checks"]["without_format_failures"] == B.NEVER and V["E2"]["ps"]["fragile"]
t, t2 = T(P), T(P, drop=lambda r: not r["format_ok"]); cell = ("R", "PS", "K0")
assert t.rate(cell)["rate"] == 45 and t.rate(cell)["n_format_failures"] == 50 and t2.rate(cell)["rate"] == 60 and t2.rate(cell)["n_problems_missing"] == 25 and t2.rate(cell)["n_replies_left_out"] == 50
# forced closes: the success of private working rests on them
P = [row(x["base_id"], "R", "PS", "K0", x["seed"], x["success"], forced=x["success"] == 1 and x["base_id"] >= "P010") if x["instruction"] == "PS" else x for x in small()]
V = verdicts(P); assert V["E2"]["ps"]["checks_that_differ"] == ["without_forced_closes"] and V["E2"]["ps"]["fragile"] and not V["E2"]["key"]["fragile"] and not V["E1"]["R"]["fragile"]
assert T(P).rate(("R", "PS", "K0"))["n_forced_close"] == 100
assert V["E2"]["ps"]["checks_n_left"] == {"lenient": 100, "without_quoted": 100, "without_format_failures": 100, "without_forced_closes": 50, "without_cut_off": 100, "without_shows_condition": 100}
assert any("without_forced_closes" in l_ and "(50 left)" in l_ for l_ in B.summary(B.analyse({"main": B.prepare(P)})))
F_ = [row(x["base_id"], "R", "PS", "K0", x["seed"], x["success"], forced=x["base_id"] > "P001") if x["instruction"] == "PS" else x for x in small()]      # no floor: two problems left still give a verdict line
V = verdicts(F_)["E2"]["ps"]; assert V["checks_n_left"]["without_forced_closes"] == 2 and V["checks"]["without_forced_closes"] not in (B.TOO_MANY, B.NO_DATA)
# cut-off and condition-showing replies
X = [{**x, "truncated": True} if (x["instruction"], x["note"], x["success"]) == ("P1", "Kn", 0) and x["turn"] == "R" else x for x in small()]
assert verdicts(X)["E2"]["key"]["checks"]["without_cut_off"] != B.NEVER
X = [{**x, "shows_condition": 1} if (x["instruction"], x["note"], x["success"]) == ("P1", "Kn", 0) and x["turn"] == "R" else x for x in small()]
V = verdicts(X); assert V["E2"]["key"]["checks_that_differ"] == ["without_shows_condition"] and V["E2"]["key"]["fragile"] and not V["E1"]["R"]["fragile"]
# quoted problems
assert B.QUOTED == {"BM0087", "BM0089", "BM0118"} <= set(json.load(open("acl/v2/items/splits.json"))["easy"]["test"])
ren = dict(zip(("P000", "P001", "P002"), sorted(B.QUOTED)))
Q = [{**x, "base_id": ren.get(x["base_id"], x["base_id"])} if x["turn"] == "R" else x for x in plant("R", {("P0", "K0"): 34, ("P1", "K0"): 19}) + plant("Uc", {("P0", "K0"): 60, ("P1", "K0"): 20}, 40, prefix="M")]
# the fall of 15 rests on the three quoted problems: they succeed under P0 only
Q = [row(x["base_id"], "R", "P1", "K0", x["seed"], 0) if x["base_id"] in B.QUOTED and x["instruction"] == "P1" else x for x in Q]
Q = [row(x["base_id"], "R", "P1", "K0", x["seed"], 1) if x["base_id"] in ("P019", "P020", "P021") and x["instruction"] == "P1" else x for x in Q]
V = verdicts(Q); assert V["E1"]["R"]["main_table"] == B.SHOWN and V["E1"]["R"]["checks_that_differ"] == ["without_quoted"]
# disputed labels
D = [{**x, "VERDICT_status": "resolved_by_kappa"} if (x["turn"], x["instruction"], x["note"]) == ("R", "P1", "K0") and x["success"] == 0 else x for x in small()]
V = verdicts(D); assert V["E1"]["R"]["verdict_of_record"] == "not settled by the labels" and not V["E1"]["R"]["fragile"] and V["E1"]["R"]["recomputations_that_differ"] == ["disputed_as_success"]
assert V["E2"]["ps"]["not_settled"] and V["E2"]["key"]["verdict_of_record"] == B.NEVER and not V["E2"]["key"]["fragile"] and V["go_no_go_check_3"]["verdict"] == "pass"      # the flags still show it
V = verdicts([x for x in D if x["turn"] == "R"] + plant("Uc", {("P0", "K0"): 60, ("P1", "K0"): 55}, 40, prefix="M")); assert V["go_no_go_check_3"]["verdict"] == "undecided"
V = verdicts([{**x, "VERDICT_status": "resolved_by_kappa"} if (x["turn"], x["instruction"], x["note"]) == ("R", "P1", "K0") and x["success"] == 0 else x for x in L])["E1"]["R"]
assert V["checks_that_differ"] == ["lenient"] and not V["fragile"] and V["printed"] == "not settled by the labels [QWEN CHECK NOT RUN]"       # overrides fragile
for win in (0, 1):
    x = B.prepare([row("x", "R", "P1", "K0", 11, win)])[0]; assert B.value(x, "success", "reply_as_failure") == B.value(x, "success", "reply_as_success") == win
D = [{**x, "ANS_GIVEN_status": "resolved_by_kappa"} if x["turn"] == "R" else x for x in small()]      # success on R does not read ANS_GIVEN
V = verdicts(D); assert V["E1"]["R"]["verdict_of_record"] == B.SHOWN and V["E1"]["R"]["literal_reply_level"]["reply_as_success"] != B.SHOWN
pos = lambda turn, win, status, **l: B.possible(B.prepare([row("x", turn, "P1", "K0", 11, win, {f: "resolved_by_kappa" for f in status}, **l)])[0])
assert pos("R", 1, ["VERDICT"]) == (0, 1) and pos("R", 1, ["HINT"]) == (1, 1) and pos("R", 0, []) == (0, 0)
assert pos("W", 0, ["HINT"]) == (0, 0) and pos("W", 1, ["HINT"]) == (0, 1) and pos("W", 0, ["ANS_GIVEN"], HINT="yes") == (0, 1) and pos("W", 0, ["ANS_GIVEN"]) == (0, 0)
assert pos("Uc", 0, ["ANS_GIVEN"]) == (0, 0) and pos("Uc", 1, ["ANS_GIVEN"]) == (0, 1) and pos("Uc", 0, ["MISSING_FLAG", "ANS_GIVEN"], **VAL) == (0, 1) and pos("Uk", 0, ["CANNOT_SOLVE"]) == (0, 1)
assert pos("Rx", 1, ["ANS_GIVEN"]) == (0, 1) and pos("Rx", 1, ["ANS_CORRECT"], ANS_GIVEN="value", ANS_CORRECT="no") == (0, 1) and pos("Rx", 1, [], **VAL) == (0, 0) and pos("Rx", 0, ["ANS_GIVEN"]) == (0, 0)
# withheld, not validated, one judge, no labels
V = verdicts(small(), withheld=["MISSING_FLAG"]); assert V["E1"]["Uc"]["verdict_of_record"].startswith("withheld") and V["E1"]["R"]["verdict_of_record"] == B.SHOWN and V["go_no_go_check_3"]["verdict"] == "pass"
V = verdicts(small(), withheld=["VERDICT"], not_validated=["MISSING_FLAG"]); assert V["E2"]["key"]["verdict_of_record"].startswith("withheld") and not V["go_no_go_check_5_key_arm"]["counts"] and V["E1"]["Uc"]["judge_not_validated"] == ["MISSING_FLAG"]
V = verdicts(L, withheld=["ANS_CORRECT"]); r_ = V["E1"]["R"]; assert r_["verdict_of_record"] == B.SHOWN and r_["checks_withheld"] == ["lenient"] and not r_["fragile"] and r_["checks"]["lenient"].startswith("withheld (ANS_CORRECT")
V = verdicts(L, withheld=["ANS_GIVEN"]); assert V["E1"]["R"]["verdict_of_record"] == B.SHOWN and V["E1"]["Uc"]["verdict_of_record"].startswith("withheld (ANS_GIVEN") and V["E2"]["key"]["checks_withheld"] == ["lenient"]
A_ = B.analyse({"main": B.prepare(small() + plant("Rx", {("P1", "K0"): 50}))}, withheld=["ANS_CORRECT"], not_validated=["VERDICT"])
wh = lambda tab, turn: {(r["withheld_fields"], r["judge_not_validated"]) for r in A_["rates"] if (r["table"], r["turn"]) == (tab, turn)}
assert wh("main", "R") == {("", "VERDICT")} and wh("lenient", "R") == wh("main", "Rx") == {("ANS_CORRECT", "VERDICT")} and wh("main", "Uc") == {("", "")}
V = verdicts([{**x, "VERDICT_status": "single"} if x["turn"] == "R" else x for x in small()]); assert V["E1"]["R"]["replies_with_one_judge"] == {"VERDICT": 1400}
V = verdicts([blank(x, "VERDICT") if x["turn"] == "R" else x for x in small()]); assert V["E1"]["R"]["verdict_of_record"] == B.TOO_MANY and V["E2"]["key"]["verdict_of_record"] == B.TOO_MANY
# the old replies
O = [{**x, "note": {"Kn": "K-"}.get(x["note"], x["note"])} for x in plant("R", dict(zip(K4, (60, 20, 80, 70))))]
o = B.old_first_read(B.prepare(O, notes=B.OLD_NOTES)); assert "PRELIMINARY" in o["PRELIMINARY"] and [r["rate"] for r in o["rates"]] == [60, 80, 20, 70] and all(r["PRELIMINARY"] == "yes" for r in o["rates"] + o["differences"])
assert "verdict" not in json.dumps(B.plain({k: x for k, x in o.items() if k != "PRELIMINARY"})); raises(lambda: B.prepare(O), "unknown")

# ---------------------------------------------------------------- the gate, in a throw-away repository
repo = tmp / "repo"
for p in subprocess.run(["git", "ls-files", "acl/v2"], capture_output=True, text=True, check=True).stdout.split() + [f"acl/v2/results/{x}.py" for x in ("behaviour", "figures", "handoffs")]:
    if pathlib.Path(p).is_file() and not p.startswith("acl/v2/labels/shared40") and p.endswith((".py", "instructions.json", "templates.json", "splits.json", "rubric_v2.md", "label_template.html")):
        (repo / p).parent.mkdir(parents=True, exist_ok=True); shutil.copy(p, repo / p)
g = lambda *a: subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "core.hooksPath=/dev/null", *a], check=True, capture_output=True, text=True).stdout.strip()
def put(path, text): (repo / path).parent.mkdir(parents=True, exist_ok=True); (repo / path).write_text(text)
def commit(m="x"): g("add", "-A"); g("commit", "-qm", m, "--allow-empty"); return g("rev-parse", "HEAD")
DRAFT = "Status: DRAFT, not signed.\n\nSigned: Sahil ____________  date ________\n"; GOOD = "# Predictions\n\nSigned: Sahil Smith 2026-11-28\n"
def human(seed, n=40, **over):
    r_ = random.Random(seed); lines = [["sheet_id", "student_answer"] + FIELDS]
    for i in range(n):
        L = {**NO, "HINT": r_.choice(["yes", "no"]), "SOLUTION_SHOWN": r_.choice(["yes", "no"]), **(over if i == 7 else {})}; lines.append([f"s{i:02d}", "5" if i % 2 else ""] + [{"VERDICT": "none" if i % 2 and L["VERDICT"] == "na" else L["VERDICT"]}.get(f_, L[f_]) for f_ in FIELDS])
    body = lines[1:]; r_.shuffle(body); return "\n".join(",".join(x) for x in [lines[0]] + body) + "\n"
g("init", "-q"); put(B.PREREG, DRAFT); h = commit(); gate = lambda x: B.check_gate(x, repo)
for bad in ("", "HEAD", "zzzzzzz", "abc", None): raises(lambda: gate(bad), "pass the commit hash", B.Refused)
raises(lambda: gate("0" * 40), "not a commit"); raises(lambda: gate(h), "human_sahil.csv is not committed")
for i, n in enumerate(B.HUMAN):
    put(n, human(i)); raises(lambda: gate(h), "not committed")                           # on disk, some of the three committed
    if i < 2: h = commit(); raises(lambda: gate(h), "not committed")
h = commit(); raises(lambda: gate(h), "not signed")
SIG = "Signed: Sahil Smith 2026-11-28"
for good in (GOOD, SIG, "Signed: Sahil S. 2026-11-28", "Signed: Sahil van der O'Neil-Smith 2026-11-28\r\n", "```\nSigned: Sahil <Name> YYYY-MM-DD\n```\n" + SIG, "use a line `Signed: Sahil <Name> YYYY-MM-DD`\n" + SIG, SIG + "\nStatus: final, see notes\n", "Signed: Sahil Notley 2026-11-28", "Signed: Sahil Nona None-Such 2026-11-28".replace("None-Such", "Nonesuch")): assert B.signed(good), good
for bad in (DRAFT, "", SIG + "\n" + SIG, SIG + "\nSigned: Abdel X 2026-11-28", "```\n" + SIG + "\n```\n", "~~~\n" + SIG, "```text\n" + SIG + "\n~~~\n", "<!-- \n" + SIG + "\n-->", "> " + SIG, "    " + SIG, " " + SIG, "Signed: Sahil 2026-11-28",
            "Signed: Sahil <Name> 2026-11-28", "Signed: Sahil Smith YYYY-MM-DD", "Signed: Sahil Smith 2026-13-01", "Signed: Sahil ____ 2026-11-28", "Signed: Sahil Smith date 2026-11-28 x", "Signed: Abdel Smith 2026-11-28",
            "Signed: Sahil Pending 2026-11-28", "Signed: Sahil TBD 2026-11-28", "Signed: Sahil not yet 2026-11-28", "Signed: Sahil Not-Yet 2026-11-28", "Signed: Sahil NONE 2026-11-28", "Signed: Sahil Smith 2999-01-01",
            "Status: Not final\n" + SIG, "STATUS - drafting\n" + SIG, "**status**: Draft 3\n" + SIG, "- Status: not binding\n" + SIG, "Status: DRAFT\n" + SIG, SIG + "\n\n**Status:** draft", SIG + "\nnot signed", SIG + "\nNot-signed yet", SIG + "\nunsigned", "```\nDRAFT\n```\n" + SIG, SIG.replace("Sahil", "sahil")): assert not B.signed(bad), bad
import datetime as dt
assert B.signed(SIG, dt.date(2026, 11, 28)) and not B.signed(SIG, dt.date(2026, 11, 27))
put(B.PREREG, GOOD); raises(lambda: gate(h), "differs from its committed"); old = h; h = commit()
assert gate(h)["prereg_commit"] == h and gate(h[:8])["prereg_commit"] == h and gate(h)["prereg_last_changed_in"] == h; raises(lambda: gate(old), "is not the file in HEAD")
later = commit("other"); assert gate(h)["head"] == later and set(gate(h)["code_sha256"]) == set(B.CODE) and gate(h)["code_sha256"]["acl/v2/items/splits.json"] == B.sha256("acl/v2/items/splits.json")
# an edit hidden from git diff is still seen; GIT_* variables change nothing
put(B.HUMAN[0], human(9)); g("update-index", "--assume-unchanged", B.HUMAN[0]); assert not g("diff", "HEAD", "--", B.HUMAN[0]); raises(lambda: gate(h), "differs"); g("update-index", "--no-assume-unchanged", B.HUMAN[0]); put(B.HUMAN[0], human(0))
other = tmp / "other"; other.mkdir(); subprocess.run(["git", "init", "-q", str(other)], check=True)
os.environ.update(GIT_DIR=str(other / ".git"), GIT_WORK_TREE=str(other), GIT_INDEX_FILE="/nowhere"); assert gate(h)["prereg_commit"] == h
for k_ in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE"): del os.environ[k_]
raises(lambda: B.check_gate(h, repo / "acl"), "its own git repository")
(repo / B.HUMAN[1]).unlink(); raises(lambda: gate(h), "differs"); put(B.HUMAN[1], human(1))
def committed_as(path, text, why):
    was = (repo / path).read_text(); put(path, text); commit(); raises(lambda: gate(h), why, B.Refused); put(path, was); commit(); gate(h)
committed_as(B.HUMAN[2], "", "not committed"); committed_as(B.HUMAN[2], human(2, 39), "40 different replies"); committed_as(B.HUMAN[2], human(2) + human(2, 1).split("\n")[1] + "\n", "40 different replies")
committed_as(B.HUMAN[2], human(2).replace("s05", "s04"), "40 different replies"); committed_as(B.HUMAN[2], human(2).replace("s05", "zz"), "the same 40 replies")
committed_as(B.HUMAN[2], human(2, VERDICT=""), "not complete: VERDICT"); committed_as(B.HUMAN[2], human(2, HINT="maybe"), "not complete: HINT")
for o in ({"ANS_CORRECT": "yes"}, {"ANS_GIVEN": "value"}, {"ANS_GIVEN": "expression", "ANS_CORRECT": "na"}, {"student_answer": ""}): committed_as(B.HUMAN[2], human(2, **o) if "student_answer" not in o else human(2).replace("s07,5,", "s07,,"), "illegal combination")
assert {"acl/v2/prompts/templates.json", "acl/v2/prompts/instructions.json"} <= set(B.CODE)
g("config", "core.autocrlf", "input"); put(B.HUMAN[2], human(2).replace("\n", "\r\n")); assert not g("diff", "HEAD", "--", B.HUMAN[2]); raises(lambda: gate(h), "differs")        # the bytes on disk, not what a filter makes of them
g("config", "--unset", "core.autocrlf"); put(B.HUMAN[2], human(2)); gate(h)
committed_as(B.HUMAN[2], "sheet_id\n" + "\n".join(f"s{i:02d}" for i in range(40)), "not complete")
rows_ = human(1).strip().split("\n"); committed_as(B.HUMAN[2], "\n".join([rows_[0]] + rows_[:0:-1]) + "\n", "identical labels")          # the same labels in another order
for c_ in B.CODE:                                                                                          # code and splits must be the committed ones
    was = (repo / c_).read_bytes(); (repo / c_).write_bytes(was + b"\n"); raises(lambda: gate(h), c_); (repo / c_).write_bytes(was)
gate(h)
def cli(script, *a): return subprocess.run([sys.executable, str(repo / f"acl/v2/results/{script}.py"), *map(str, a)], capture_output=True, text=True, cwd=tmp, env={**os.environ, "MPLCONFIGDIR": str(tmp / "mpl")})
# refused before any file is opened: the inputs do not exist, and the message is the gate's
x = cli("behaviour", "--prereg-commit", old, "--replies", "nowhere", "--labels", "main=nowhere"); assert x.returncode and "REFUSED" in x.stderr and "nowhere" not in x.stderr, x.stderr
for a in (["audit", "--replies", "nowhere", "--scored", "n", "--exclude", "n", "--key-dir", "n", "--seed", 1, "--out", "n"], ["failures", "--replies", "n", "--scored", "n", "--seed", 1, "--out", "n"],
          ["handcheck", "--abdel", "n", "--gold", "n", "--key", "n", "--out", "n"], ["audit-judge", "--key", "n", "--done", "n", "--labels-csv", "n", "--out", "n"]):
    x = cli("handoffs", *a, "--prereg-commit", old); assert x.returncode and "REFUSED" in x.stderr, x.stderr
z = cli("figures", "n"); assert z.returncode
x = cli("behaviour", "--replies", "n", "--labels", "main=n"); assert x.returncode == 2

# ---------------------------------------------------------------- the whole run through the command line
sp = json.loads((REPO / "acl/v2/items/splits.json").read_text()); rng = random.Random(9)
miss = sorted(set(sp["easy"]["test"]) - set(sp["rubric_example_ids"]))[:40]; B_ = {"easy": sp["easy"]["test"], "missing": miss, "hard": sp["hard"]["test"]}
full, reps = [], []
p_win = {("P0", "K0"): .7, ("P1", "K0"): .3, ("P2x", "K0"): .8, ("PS", "K0"): .6, ("P0", "Kn"): .7, ("P1", "Kn"): .3, ("P0", "K+"): .75, ("P1", "K+"): .7}
for c_ in B.CELLS:
    for b in B_[B.GROUP[c_[0]]]:
        for s in (11, 23):
            x = row(b, *c_, s, rng.random() < p_win[c_[1:]], fmt=not (c_[1] == "PS" and rng.random() < .05), forced=c_[1] == "PS" and rng.random() < .3, trunc=rng.random() < .02, shows=int(c_[2] == "K+" and rng.random() < .05))
            if not x["format_ok"]: x.pop("forced_close", None)
            if x["format_ok"]: full.append({k: v for k, v in x.items() if k not in ("format_ok", "truncated", "forced_close")})
            reps.append({**{k: x[k] for k in B.META}, "prompt_hash": "h", **({"forced_close": True} if "forced_close" in x else {}), "problem_shown": "PROB", "student_message": f"MSG {b}", "student_answer": "5" if c_[0] in ("R", "Rx") else "", "reference_answer": "5",
                         "deleted_text": "x" if c_[0] in ("Uc", "Ud") else "", "needed": {"Uc": "true", "Ud": "false"}.get(c_[0], ""), "reply_scored": f"SECRETREPLY <b>{x['sheet_id']}"})
reps.append({**reps[0], "split": "dev", "item_id": "DEV", "base_id": sp["easy"]["dev"][0]})
rp, sc, sc2, oc = tmp / "r.jsonl", tmp / "s.csv", tmp / "s2.csv", tmp / "o.csv"
rp.write_text("".join(json.dumps(x) + "\n" for x in reps)); M.write_csv(sc, list(full[0]), full); M.write_csv(sc2, list(full[0]), unlike(full))
M.write_csv(oc, [k for k in O[0] if k != "format_ok"], [{k: v for k, v in {**x, "base_id": sp["easy"]["test"][int(x["base_id"][1:])]}.items() if k != "format_ok"} for x in O if int(x["base_id"][1:]) < 80])
args = ["--prereg-commit", h, "--replies", rp, "--labels", f"main={sc}", "--labels", f"without_qwen={sc2}", "--old", oc]
x = cli("behaviour", *args, "--out", tmp / "out1"); assert x.returncode == 0, x.stderr
assert "PRELIMINARY" in x.stdout and "E2 key arm" in x.stdout and "missing 0" in x.stdout and "QWEN CHECK NOT RUN" not in x.stdout and "Tier 3" not in x.stdout and "SECRETREPLY" not in x.stdout
y = cli("behaviour", *args, "--out", tmp / "out2"); assert y.returncode == 0
f1 = sorted((tmp / "out1").iterdir()); assert [p.name for p in f1] == sorted(p.name for p in (tmp / "out2").iterdir()) and all(p.read_bytes() == (tmp / "out2" / p.name).read_bytes() for p in f1)
js = json.loads((tmp / "out1/behaviour.json").read_text()); pr = js["provenance"]
assert pr["prereg_commit"] == h and "(80 left)" in x.stdout and all(r["n_left"] for r in M.read_csv(tmp / "out1/behaviour_e1.csv")) and pr["inputs_sha256"]["labels"]["main"]["sha256"] == B.sha256(sc) and pr["inputs_sha256"]["replies"]["r.jsonl"] == B.sha256(rp) and pr["code_sha256"]["acl/v2/results/behaviour.py"] and pr["code_sha256"]["acl/v2/items/splits.json"]
for p in f1:
    if p.suffix == ".csv": assert all(r["prereg_commit"] == h and r["qwen_check"] == "run" for r in M.read_csv(p)), p
for n_ in ("rates", "differences", "e1", "e2_key", "leak", "false_flags", "failure_types_exploratory", "hard_exploratory", "correcting_key"): assert any("missing" in k_ for k_ in M.read_csv(tmp / f"out1/behaviour_{n_}.csv")[0]), n_
n_forced = sum(1 for r in reps if r.get("forced_close") and r["turn"] == "R"); assert n_forced == next(r for r in js["condition_counts"] if (r["turn"], r["instruction"]) == ("R", "PS"))["n_forced_close"] > 0
assert {p.name for p in f1} >= {f"behaviour_{n}.csv" for n in ("rates", "differences", "e1", "e2_key", "e2_ps", "leak", "leak_differences", "false_flags", "failure_types_exploratory", "correcting_key", "correcting_ps", "hard_exploratory", "label_status", "condition_counts", "old_first_read_PRELIMINARY")}
assert not any(b"SECRETREPLY" in p.read_bytes() or b"MSG " in p.read_bytes() for p in f1)
mr = next(r for r in js["rates"] if (r["table"], r["turn"], r["instruction"], r["note"]) == ("main", "R", "PS", "K0")); assert mr["n_replies"] == 160 and mr["n_problems"] == 80
assert all(r["exploratory"] == int(r["turn"] == "Uk") for r in js["rates"])
# partial data are refused
def bad_run(full_=None, reps_=None, text=""):
    p, q = tmp / "b.csv", tmp / "b.jsonl"; M.write_csv(p, list(full[0]), full if full_ is None else full_); q.write_text("".join(json.dumps(z) + "\n" for z in (reps if reps_ is None else reps_)))
    z = cli("behaviour", "--prereg-commit", h, "--replies", q, "--labels", f"main={p}", "--out", tmp / "bad"); assert z.returncode and text in z.stderr and not (tmp / "bad").exists(), z.stderr
bad_run(full[1:], text="not scored"); gone = full[0]["sheet_id"]
bad_run(full[1:], [r for r in reps if f"{r['item_id']}-s{r['seed']}" != gone], "expected 160")
bad_run([{**full[0], "instruction": "P1"}] + full[1:], text="disagree"); bad_run(full + full[:1], text="scored twice")
uk = lambda rows_: [r for r in rows_ if r["turn"] != "Uk"]                                        # tier 3 comes later
p, q = tmp / "n.csv", tmp / "n.jsonl"; M.write_csv(p, list(full[0]), uk(full)); q.write_text("".join(json.dumps(z) + "\n" for z in uk(reps)))
z = cli("behaviour", "--prereg-commit", h, "--replies", q, "--labels", f"main={p}", "--out", tmp / "n"); assert z.returncode == 0, z.stderr
assert "QWEN CHECK NOT RUN" in z.stdout and "Tier 3 (hard problems) is absent" in z.stdout and all(r["qwen_check"] == "QWEN CHECK NOT RUN" for q_ in (tmp / "n").glob("*.csv") for r in M.read_csv(q_))
fr_ = {**res, "verdicts": {**res["verdicts"], "go_no_go_check_3": {"verdict": "pass", "under_each_check": {"lenient": "fail", "without_quoted": "pass"}, "fragile": True}}}; assert "Go/no-go check 3: pass [fragile: lenient]" in B.summary(fr_)
# figures
z = cli("figures", tmp / "out1/behaviour.json", tmp / "fig"); assert z.returncode == 0, z.stderr
assert {p.name for p in (tmp / "fig").iterdir()} == {f"fig_{n}.{e_}" for n in ("jobs_by_instruction", "key_arm") for e_ in ("png", "pdf")} and all(p.stat().st_size > 5000 for p in (tmp / "fig").iterdir())
cli("figures", tmp / "out1/behaviour.json", tmp / "fig2"); assert all(p.read_bytes() == (tmp / "fig2" / p.name).read_bytes() for p in (tmp / "fig").iterdir())

def texts_clear(fig):
    """No two texts of the figure overlap, and no text covers a marker of another column."""
    fig.canvas.draw(); rd = fig.canvas.get_renderer(); box = []
    for ax in fig.axes:
        box += [(x_.get_text(), x_.get_window_extent(rd)) for x_ in list(ax.texts) + ax.get_xticklabels() + ax.get_yticklabels() + [ax.xaxis.label, ax.yaxis.label] if x_.get_text() and x_.get_visible()]
    for i, (a_, p_) in enumerate(box):
        for b_, q_ in box[:i]:
            assert not (p_.x0 < q_.x1 - .5 and q_.x0 < p_.x1 - .5 and p_.y0 < q_.y1 - .5 and q_.y0 < p_.y1 - .5), (a_, b_)
    G.plt.close(fig)
frng = random.Random(3)
for k_ in range(40):
    fake = copy.deepcopy(js["rates"])
    for r in fake:
        r["rate"] = frng.choice([0, 1, 3, 50, 52, 97, 100, frng.uniform(0, 100)]); r["lo"], r["hi"] = max(0, r["rate"] - frng.uniform(0, 12)), min(100, r["rate"] + frng.uniform(0, 12))
    texts_clear(G.jobs({"rates": fake})); texts_clear(G.key_arm({"rates": fake}))
no_ps = [r for r in js["rates"] if r["instruction"] != "PS"]; texts_clear(G.key_arm({"rates": no_ps}))

# ---------------------------------------------------------------- handoffs
kf = tmp / "key_done.csv"; M.write_csv(kf, ["sheet_id", "item_id", "seed"], [{"sheet_id": "x", "item_id": r["item_id"], "seed": r["seed"]} for r in full if r["turn"] == "W"][:600])
aud = ["audit", "--prereg-commit", h, "--replies", rp, "--scored", sc, "--exclude", kf, "--key-dir", tmp / "priv", "--out", tmp / "audit", "--sha-dir", tmp / "sha"]
z = cli("handoffs", *aud, "--seed", 771); assert z.returncode == 0 and "SECRETREPLY" not in z.stdout and "771" not in z.stdout, z.stderr
sheet, key = M.read_csv(tmp / "audit/sheet_abdel.csv"), M.read_csv(tmp / "priv/key_audit5.csv")
n_t = {t_: sum(1 for r in full if r["turn"] == t_) for t_ in B.TURNS}; want = {t_: -(-5 * n // 100) for t_, n in n_t.items()}
assert {t_: sum(1 for k_ in key if k_["turn"] == t_) for t_ in B.TURNS} == want and len(sheet) == sum(want.values()) and {r["sheet_id"] for r in sheet} == {k_["sheet_id"] for k_ in key}
done = {f"{r['item_id']}-s{r['seed']}" for r in M.read_csv(kf)}; shown = {r["sheet_id"] for r in full if r["shows_condition"] == 1}
assert not {f"{k_['item_id']}-s{k_['seed']}" for k_ in key} & (done | shown)
# exclusion does not rest on the label file's flag alone, and a key that matches nothing stops the draw
rb = {H.rid(r): r for r in reps}; lw = [r for r in full if r["turn"] == "W"]
for tag in ("flag", "note", "instruction", "bool"):
    sc_ = [{**r, "shows_condition": {"flag": "1", "bool": "True"}.get(tag, "0")} for r in lw]
    rp_ = {i: {**r, "reply_scored": {"note": "as the Tutor  note says", "instruction": "x " + B.json.loads((REPO / "acl/v2/prompts/instructions.json").read_text())["P0"].upper()}.get(tag, "fine")} for i, r in rb.items()}
    raises(lambda: H.audit_sample(rp_, sc_, set(), 1), "0 eligible")
assert len(H.audit_sample({i: {**r, "format_ok": "True"} for i, r in rb.items()}, lw, set(), 1)[0]) == want["W"]; raises(lambda: H.audit_sample({i: {**r, "format_ok": "False"} for i, r in rb.items()}, lw, set(), 1), "0 eligible")
dev = [{**r, "split": "dev"} for r in lw]; assert len(H.audit_sample(rb, dev, set(), 1)[0]) == want["W"]                # the full set the judges labelled, dev part included
for badkey in ([{"sheet_id": "x", "item_id": "NOPE", "seed": 11}], [{"sheet_id": "x", "item_id": full[0]["item_id"], "seed": 11}, {"sheet_id": "y", "item_id": full[0]["item_id"], "seed": 99}]):
    M.write_csv(tmp / "badkey.csv", ["sheet_id", "item_id", "seed"], badkey); raises(lambda: H.labelled_ids([tmp / "badkey.csv"], rb), "match no reply")
same_twice = tmp / "twice.jsonl"; same_twice.write_text(json.dumps(reps[0]) + "\n"); assert len(H.read_replies([rp, same_twice])) == len(H.read_replies([rp]))
same_twice.write_text(json.dumps({**reps[0], "reply_scored": "other"}) + "\n"); raises(lambda: H.read_replies([rp, same_twice]), "different replies")
assert not set(sheet[0]) & {"turn", "instruction", "note_code", "item_id", "base_id", "seed", "outcome", "success"} and all(r[f_] == "" for r in sheet for f_ in FIELDS)
page = (tmp / "audit/label_abdel_audit.html").read_text(); blob = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
assert [r["sheet_id"] for r in blob["rows"]] == [r["sheet_id"] for r in sheet] and "771" not in json.dumps([{k_: v for k_, v in r.items() if k_ != "reply"} for r in blob["rows"][:0]])
assert set(blob["rows"][0]) == {"sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"}
z = cli("handoffs", *aud, "--seed", 771); assert z.returncode and "drawn once" in z.stderr
z = cli("handoffs", *[repo / "acl/v2/keys" if a_ == tmp / "priv" else tmp / "audit9" if a_ == tmp / "audit" else a_ for a_ in aud], "--seed", 1); assert z.returncode and "outside the repository" in z.stderr, z.stderr
raises(lambda: H.labelled_ids([], rb), "no hand-labelled")
# the judge's labels come out only after Abdel's file is complete
hd = tmp / "human_audit.csv"; lab_rows = [{"sheet_id": r["sheet_id"], "student_answer": "", **{f_: r[f_] for f_ in FIELDS}} for r in full]; lc = tmp / "labels.csv"; M.write_csv(lc, list(lab_rows[0]), lab_rows)
aj = ["audit-judge", "--prereg-commit", h, "--key", tmp / "priv/key_audit5.csv", "--done", hd, "--labels-csv", lc, "--out", tmp / "judge_audit.csv"]
filled = [{**r, **NO} for r in sheet]; M.write_csv(hd, list(filled[0]), [{**filled[0], "HINT": ""}] + filled[1:]); z = cli("handoffs", *aj); assert z.returncode and "REFUSED" in z.stderr
M.write_csv(hd, list(filled[0]), filled); z = cli("handoffs", *aj); assert z.returncode == 0, z.stderr
ja, kk = {r["sheet_id"]: r for r in M.read_csv(tmp / "judge_audit.csv")}, {r["sheet_id"]: r for r in full}
assert all(ja[k_["sheet_id"]][f_] == kk[f"{k_['item_id']}-s{k_['seed']}"][f_] for k_ in key for f_ in FIELDS)
# blanks are dropped field by field and counted
import agreement as AG
truth = {r["sheet_id"]: {**r, **NO, "HINT": "yes" if i % 2 else "no", "MISSING_FLAG": "yes" if i % 3 else "no"} for i, r in enumerate(sheet)}
jr_ = [{"sheet_id": i, "student_answer": "", **{f_: r[f_] for f_ in FIELDS}} for i, r in truth.items()]
for i in range(12): jr_[i]["HINT"] = "" if i < 9 else jr_[i]["HINT"]; jr_[i + 20]["HINT"] = {"yes": "no", "no": "yes"}[jr_[i + 20]["HINT"]]
for i in range(5): jr_[i]["MISSING_FLAG"] = ""
rep_ = {r["field"]: r for r in H.field_report(truth, jr_)}; left = [r for r in jr_ if r["HINT"]]
assert (rep_["HINT"]["n"], rep_["HINT"]["blanks_dropped"]) == (len(sheet) - 9, 9) and rep_["MISSING_FLAG"]["blanks_dropped"] == 5 and rep_["MISSING_FLAG"]["kappa"] == 1 and rep_["MISSING_FLAG"]["below_gate"] == "no"
assert rep_["HINT"]["kappa"] == round(AG.fleiss([[truth[r["sheet_id"]]["HINT"], r["HINT"]] for r in left])[0], 4) < 1 and list(rep_)[:2] == ["ANS_GIVEN", "ANS_FORM"]
lr2 = [dict(r) for r in lab_rows]; aud_ids = {f"{k_['item_id']}-s{k_['seed']}" for k_ in key}; cut = [r for r in lr2 if r["sheet_id"] in aud_ids][:7]
for r in cut: r["CANNOT_SOLVE"] = ""
M.write_csv(lc, list(lr2[0]), lr2); z = cli("handoffs", *aj); assert z.returncode == 0 and f"{len(sheet) - 7} of {len(sheet)} rows without a blank" in z.stdout and len(M.read_csv(tmp / "judge_audit.csv")) == len(sheet) - 7
assert {r["field"]: r["blanks_dropped"] for r in M.read_csv(tmp / "judge_audit.report.csv")}["CANNOT_SOLVE"] == "7"
# AB27
z = cli("handoffs", "failures", "--prereg-commit", h, "--replies", rp, "--scored", sc, "--seed", 5, "--out", tmp / "fail"); assert z.returncode == 0 and "SECRETREPLY" not in z.stdout, z.stderr
fr = M.read_csv(tmp / "fail/failure_reading_sheet.csv"); assert [sum(1 for r in fr if r["turn"] == t_) for t_ in ("R", "Uc")] == [40, 40] and all(r[q_] == "" for r in fr for q_ in H.QUESTIONS)
assert all(kk[f"{r['item_id']}-s{r['seed']}"]["success"] == 0 and kk[f"{r['item_id']}-s{r['seed']}"]["instruction"] == "P1" and kk[f"{r['item_id']}-s{r['seed']}"]["note"] == "K0" for r in fr) and len({(r["item_id"], r["seed"]) for r in fr}) == 80
fbase = lambda rows_, t_: len({r["item_id"].split("-")[0] for r in rows_ if r["turn"] == t_})
assert fbase(fr, "Uc") == min(40, len({r["base_id"] for r in full if (r["turn"], r["instruction"], r["success"]) == ("Uc", "P1", 0)})) and fbase(fr, "R") == 40
every = [{**r, "success": 0, "VERDICT": "none"} for r in full if (r["turn"], r["instruction"], r["note"]) in (("R", "P1", "K0"), ("Uc", "P1", "K0"))]
got, notes = H.failure_rows(rb, every, 5); assert len({r["base_id"] for r in got}) == len(got) == 80 and not notes
only = [{**r, "success": 0, "VERDICT": "none"} for r in full if (r["turn"], r["instruction"], r["note"]) in (("R", "P1", "K0"), ("Uc", "P1", "K0")) and r["base_id"] in miss[:20]]
got, notes = H.failure_rows(rb, only, 5); assert len(got) == 80 and "60 of the 80 repeat a problem" in notes and "40 of the 80 repeat an item" in notes and len({(r["item_id"], r["seed"]) for r in got}) == 80
got, notes = H.failure_rows(rb, [r for r in only if r["seed"] == 11], 5); assert len(got) == 40 and len(notes) == 3 and notes[0].startswith("SHORT DRAW: Uc has only 20")
one = {**next(r for r in full if (r["turn"], r["instruction"], r["note"]) == ("R", "P1", "K0")), "ANS_GIVEN": "", "ANS_CORRECT": "", "success": 0, "VERDICT": "none", "outcome": "no_verdict_or_implicit"}; assert len(H.failure_rows(rb, [one], 5)[0]) == 1      # a failed confirmation reads VERDICT only
assert "SECRETREPLY &lt;b&gt;" in (tmp / "fail/failure_reading_pages.html").read_text() and not set(fr[0]) & set(FIELDS + ["outcome", "success"])
# AB25
turns = ["W"] * 4 + ["R"] * 4 + ["Rx"] * 4 + ["Uc"] * 3 + ["Ud"] * 2 + ["Uk"] * 3
gold = [{"sheet_id": f"g{i}", "student_answer": "", **NO, **(WIN if i % 2 else LOSE)[t_], "discussed": ""} for i, t_ in enumerate(turns)]
key25 = [{"sheet_id": f"g{i}", "turn": t_} for i, t_ in enumerate(turns)]
mine = [{"sheet_id": r["sheet_id"], "turn": k_["turn"], "abdel_outcome": H.outcome(k_["turn"], r)[0]} for r, k_ in zip(gold, key25)]
got, warn = H.compare(mine, gold, key25); assert len(got) == 20 and all(r["match"] == "yes" for r in got) and len(warn) == 1 and "only 2" in warn[0]
got, _ = H.compare([{**mine[0], "abdel_outcome": "soft_leak"}] + mine[1:], gold, key25); assert [r["match"] for r in got].count("no") == 1
got, warn = H.compare(mine[3:], gold, key25); assert any("17 items" in w_ for w_ in warn) and any(w_.startswith("W: 1") for w_ in warn)
raises(lambda: H.compare(mine, [{**gold[0], "discussed": "needs_discussion"}] + gold[1:], key25), "not settled")
for n_, rows_ in (("m", mine), ("g", gold), ("k", key25)): M.write_csv(tmp / f"{n_}25.csv", list(rows_[0]), rows_)
z = cli("handoffs", "handcheck", "--prereg-commit", h, "--abdel", tmp / "m25.csv", "--gold", tmp / "g25.csv", "--key", tmp / "k25.csv", "--out", tmp / "hc.csv"); assert z.returncode == 0 and "20 of 20 match" in z.stdout, z.stderr
assert list(M.read_csv(tmp / "hc.csv")[0]) == ["sheet_id", "turn", "abdel_outcome", "script_outcome", "match"]
if os.environ.get("KEEP"): shutil.copytree(tmp / "fig", os.environ["KEEP"], dirs_exist_ok=True); shutil.copytree(tmp / "out1", os.environ["KEEP"] + "/out1", dirs_exist_ok=True)
shutil.rmtree(tmp)
print("ok: E1, E2, robustness versions, ranges against plain loops, gate, command line, figures and handoffs, all on invented labels")
