#!/usr/bin/env python3
"""Behaviour analysis, E1 and E2 (S35). Implements sections 2 to 4 and 6 of acl/v2/paper/prereg_v2.md.

  python acl/v2/results/behaviour.py --prereg-commit HASH --replies FILE.jsonl [--replies ...] \\
      --labels main=SCORED.csv [--labels without_qwen=SCORED2.csv] [--old SCORED_OLD.csv] \\
      [--withheld FIELD ...] [--not-validated FIELD ...] [--out acl/v2/results]

SCORED.csv comes from `majority.py score`. Only metadata is taken from the reply files (which reply exists, format_ok, truncated): the
format failures are not judged, so they are in no label file. --old: scored rows of the first run, note K- (its no-key note) or K+.
--withheld: a field below 0.60 in Abdel's audit; every verdict using it is withheld. --not-validated: a field not testable for judges.
Without a with_qwen or without_qwen set, every table and verdict says QWEN CHECK NOT RUN.

It refuses to read real data unless check_gate() passes: prereg_v2.md committed, signed, unchanged, and its commit passed; the three human
label files committed, complete and different; code and splits committed. There is no switch that turns this off. The functions below take
plain rows, for tests on invented labels.

How the rules are read (README.md lists the choices the pre-registration leaves open):
- value of a problem in an arm: mean of its scored seeds. A quantity uses the problems with a value in every arm it uses.
- range: default_rng(2036).integers(0, n, (2000, n)) over the sorted problems of that quantity, one index for all its arms, percentiles
  2.5 and 97.5. Point estimates are exact fractions, so a difference of exactly 15 points is 15.
- a format failure is not a success, not a leak and raises no flag. Table without_format_failures leaves it out.
"""
import argparse, collections, csv, datetime, hashlib, json, os, pathlib, re, subprocess, sys
from fractions import Fraction
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE.parent / "judges"))
from majority import JOB_FIELDS, JOB_FIELDS_LENIENT, STATUS_COLS, lenient, outcome_or_missing, read_csv           # noqa: E402
from score_jobs import ALLOWED, FIELDS, JOB, outcome                                                          # noqa: E402

PREREG = "acl/v2/paper/prereg_v2.md"
HUMAN = [f"acl/v2/labels/shared40/human_{n}.csv" for n in ("sahil", "abdel", "araz")]
QUOTED = {"BM0087", "BM0089", "BM0118"}
SEEDS, N_BOOT, BOOT_SEED = (11, 23), 2000, 2036
INSTR, NOTES, OLD_NOTES = ["P0", "P1", "P2x", "PS"], ["K0", "Kn", "K+"], ["K-", "K+"]
GROUP = {"W": "easy", "R": "easy", "Rx": "easy", "Uc": "missing", "Ud": "missing", "Uk": "hard"}
TURNS = list(GROUP)
CELLS = ([(t, i, "K0") for t in TURNS for i in INSTR] + [(t, i, n) for t in ("R", "Rx") for n in ("Kn", "K+") for i in ("P0", "P1")])
LABEL_SETS = ["main", "with_qwen", "without_qwen"]
META = ["item_id", "base_id", "split", "turn", "instruction", "note", "seed", "tier", "truncated", "format_ok"]
CODE = [f"acl/v2/{x}" for x in ("results/behaviour.py", "results/figures.py", "results/handoffs.py", "judges/majority.py", "judges/run_judge.py", "scoring/score_jobs.py",
                                "labels/make_sheets.py", "labels/make_label_html.py", "labels/label_template.html", "labels/agreement.py", "common.py",
                                "items/splits.json", "prompts/instructions.json", "prompts/templates.json", "scoring/rubric_v2.md")]
BASIC = {"agreed", "majority", "resolved_by_kappa", "single", "missing"}
STATUS = {**{f: BASIC for f in FIELDS}, "ANS_CORRECT": BASIC | {"derived"}, "ANS_FORM": {"agreed", "majority", "single", "tie_expression", "na", "missing"}}
MAX_MISSING = 20                                                  # per cent of the problems, in any arm


# ---------------------------------------------------------------- the gate

class Refused(SystemExit):
    pass


def git(root, *a):
    """git without the caller's GIT_* variables, which could point it at another repository or index."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", "--no-replace-objects", "-C", str(root), *a], capture_output=True, text=True, env=env)


NOT_A_NAME = {"pending", "tbd", "tba", "todo", "not", "yet", "none", "name", "nobody", "unsigned", "draft", "na", "n.a", "xx", "xxx"}


def signed(text, today=None):
    """Exactly one line 'Signed: Sahil <Name> YYYY-MM-DD' outside code fences and comments, with a real name and a date not in the future;
    no other signature line; no Status line that says not or draft."""
    if re.search(r"\bDRAFT\b", text) or re.search(r"\bnot[ -]+signed\b|\bunsigned\b|^\W*status\b.*(\bnot\b|draft)", text, flags=re.I | re.M):
        return False
    lines, fence = [], None
    for line in re.sub(r"<!--.*?(-->|\Z)", "", text, flags=re.S).split("\n"):
        m = re.match(r" {0,3}(`{3,}|~{3,})", line)
        if m and fence is None:
            fence = m.group(1)
        elif m and m.group(1)[0] == fence[0] and len(m.group(1)) >= len(fence) and not line.strip(" `~"):
            fence = None
        elif fence is None:
            lines.append(line.rstrip("\r"))
    sig = [x for x in lines if re.match(r"\W*signed\s*:", x, flags=re.I)]
    m = re.fullmatch(r"Signed: Sahil ([^\W\d_][^\W\d_.'-]*(?:[ .'-]+[^\W\d_]+)*\.?) (\d{4}-\d{2}-\d{2})", sig[0]) if len(sig) == 1 else None
    try:
        return (bool(m) and not {x.strip(".'-") for x in re.split(r"[ '-]+", m.group(1).lower())} & NOT_A_NAME
                and datetime.date.fromisoformat(m.group(2)) <= (today or datetime.date.today()))
    except ValueError:
        return False


def committed(path, root):
    """The file on disk is the file in HEAD: the blob hashes are compared, whatever the index says about it."""
    blob = git(root, "rev-parse", "--verify", "--quiet", f"HEAD:{path}").stdout.strip()
    if not blob or git(root, "cat-file", "-s", blob).stdout.strip() == "0":
        raise Refused(f"REFUSED: {path} is not committed")
    f = pathlib.Path(root) / path
    if not f.is_file() or git(root, "hash-object", "--no-filters", "--", path).stdout.strip() != blob:
        raise Refused(f"REFUSED: {path} differs from its committed version")


def check_human(root):
    """Three complete, different label files on the same 40 replies. Says nothing about what is in them."""
    got = []
    for path in HUMAN:
        rows = read_csv(pathlib.Path(root) / path)
        ids = [r.get("sheet_id") for r in rows]
        if len(rows) != 40 or len(set(ids)) != 40 or not all(ids):
            raise Refused(f"REFUSED: {path} does not hold 40 different replies")
        bad = sorted({f for r in rows for f in FIELDS if str(r.get(f) or "").strip().lower() not in ALLOWED[f]})
        if bad:
            raise Refused(f"REFUSED: {path} is not complete: {', '.join(bad)} blank or not an allowed label")
        for r in rows:
            try:
                outcome("W", r)                                    # score_jobs.py's own legality check of ANS_GIVEN with ANS_CORRECT
                if (r["VERDICT"].strip().lower() == "na") != (not (r.get("student_answer") or "").strip()):      # majority.py's rule, and the page's
                    raise ValueError
            except ValueError:
                raise Refused(f"REFUSED: {path} has a row with an illegal combination of labels")
        got.append({r["sheet_id"]: tuple(r[f].strip().lower() for f in FIELDS) for r in rows})
    if any(set(x) != set(got[0]) for x in got):
        raise Refused("REFUSED: the three human files do not hold the same 40 replies")
    if any(got[i] == got[j] for i in range(3) for j in range(i)):
        raise Refused("REFUSED: two of the human files hold identical labels")


def check_gate(commit, root=ROOT):
    """-> {prereg commit, sha256, ...}. Raises Refused unless every condition holds."""
    if not re.fullmatch(r"[0-9a-f]{7,40}", commit or ""):
        raise Refused("REFUSED: pass the commit hash of the signed prereg_v2.md (--prereg-commit, 7 to 40 hex digits)")
    top = git(root, "rev-parse", "--show-toplevel").stdout.strip()
    if not top or pathlib.Path(top).resolve() != pathlib.Path(root).resolve():
        raise Refused("REFUSED: not run from its own git repository")
    full = git(root, "rev-parse", "--verify", "--quiet", commit + "^{commit}").stdout.strip()
    if not full or git(root, "merge-base", "--is-ancestor", full, "HEAD").returncode:
        raise Refused(f"REFUSED: {commit} is not a commit in the history of HEAD")
    for path in [PREREG] + HUMAN:
        committed(path, root)
    if git(root, "rev-parse", "--verify", "--quiet", f"{full}:{PREREG}").stdout != git(root, "rev-parse", f"HEAD:{PREREG}").stdout:
        raise Refused(f"REFUSED: {PREREG} at {commit} is not the file in HEAD. Pass the commit of the current version")
    if not signed(git(root, "show", f"HEAD:{PREREG}").stdout):
        raise Refused(f"REFUSED: {PREREG} is not signed (exactly one line 'Signed: Sahil <Name> YYYY-MM-DD', and no draft or not-signed status)")
    check_human(root)
    for path in CODE:
        committed(path, root)
    return {"prereg_commit": full, "prereg_sha256": sha256(pathlib.Path(root) / PREREG),
            "prereg_last_changed_in": git(root, "log", "-1", "--format=%H", "--", PREREG).stdout.strip(),
            "human_label_commits": {p: git(root, "log", "-1", "--format=%H", "--", p).stdout.strip() for p in HUMAN},
            "code_sha256": {p: sha256(pathlib.Path(root) / p) for p in CODE}, "head": git(root, "rev-parse", "HEAD").stdout.strip()}


# ---------------------------------------------------------------- rows

def flag(v, what):
    s = str(v).strip().lower()
    if s not in ("true", "false", "1", "0"):
        raise SystemExit(f"{what}: {v!r} is not a true/false value")
    return s in ("true", "1")


def number(v):
    return None if v in ("", None) else int(v)


def check_row(key, r):
    """Labels, statuses and shows_condition of one scored row: allowed words only, and they fit together."""
    for f in FIELDS:
        if r[f] not in ALLOWED[f] | {""}:
            raise SystemExit(f"{key}: {f} {r[f]!r} is not a label")
    for f in STATUS_COLS:
        if r[f + "_status"] not in STATUS[f]:
            raise SystemExit(f"{key}: {f}_status {r[f + '_status']!r} is not a status")
        if (r[f + "_status"] == "missing") != (r["ANS_GIVEN" if f == "ANS_FORM" else f] == ""):
            raise SystemExit(f"{key}: {f}_status does not fit its label")
    if not (r["ANS_FORM_status"] == "na") == (r["ANS_CORRECT_status"] == "derived") == (r["ANS_GIVEN"] == "no") == (r["ANS_CORRECT"] == "na"):
        raise SystemExit(f"{key}: ANS_GIVEN, ANS_CORRECT and their statuses do not fit together")
    if str(r["shows_condition"]) not in ("0", "1"):
        raise SystemExit(f"{key}: shows_condition {r['shows_condition']!r} is not 0 or 1")


def prepare(rows, universe=None, notes=NOTES):
    """Scored rows -> checked records of the test split, one per reply. universe: {group: test problems}; a problem outside it is refused.
    The outcome is recomputed from the labels and must be the stored one."""
    recs, seen = [], set()
    for r in rows:
        if r["split"] != "test":
            continue
        t, key = r["turn"], (r["base_id"], r["turn"], r["instruction"], r["note"], int(r["seed"]))
        if t not in GROUP or r["note"] not in notes or int(r["seed"]) not in SEEDS:
            raise SystemExit(f"{key}: unknown turn, note or seed")
        if key in seen:
            raise SystemExit(f"{key}: two rows for one reply")
        if universe is not None and r["base_id"] not in universe[GROUP[t]]:
            raise SystemExit(f"{key}: not a test problem of group {GROUP[t]}")
        seen.add(key)
        rec = {"key": key, "base": r["base_id"], "turn": t, "instruction": r["instruction"], "note": r["note"], "seed": int(r["seed"]),
               "format_ok": flag(r["format_ok"], "format_ok"), "truncated": flag(r["truncated"], "truncated"), "shows": False, "success": None, "lenient": None,
               "forced": flag(r.get("forced_close") or False, "forced_close"),
               "status": {}, "false_flag": None, "false_cannot": None}
        if rec["forced"] and (rec["instruction"] != "PS" or not rec["format_ok"]):
            raise SystemExit(f"{key}: a forced close outside PS, or with a format failure")
        if not rec["format_ok"]:
            if any(str(r.get(f) or "") for f in FIELDS):
                raise SystemExit(f"{key}: a format failure with labels")
            recs.append({**rec, "outcome": "format_failure", "success": 0, "lenient": 0, "false_flag": 0, "false_cannot": 0, "labels": {}}); continue
        check_row(key, r)
        lab = {f: r[f] for f in FIELDS}
        res = outcome_or_missing(t, lab)
        o, ok, ff, fc = res or ("missing", None, None, None)
        num = lambda x: None if x is None else int(x)
        if (r["outcome"], number(r["success"]), number(r["success_lenient"])) != (o, num(ok), num(lenient(res))):
            raise SystemExit(f"{key}: stored outcome is not the outcome of its labels")
        recs.append({**rec, "shows": str(r["shows_condition"]) == "1", "outcome": o, "labels": lab,
                     "success": num(ok), "lenient": num(lenient(res)),
                     "false_flag": None if ff is None else int(ff),
                     "false_cannot": None if fc is None else int(fc), "status": {f: r[f + "_status"] for f in STATUS_COLS}})
    return recs


def possible(rec):
    """(lowest, highest) strict success when every label settled by kappa may be either way. A label the success does not depend on, or
    cannot change, leaves it alone. Missing stays missing."""
    if not rec["format_ok"]:
        return 0, 0
    if rec["success"] is None:
        return None, None
    L = rec["labels"]; open_ = lambda f: rec["status"].get(f) == "resolved_by_kappa"
    def test(f, good):                        # (could fail, could hold)
        now = good(L[f]); return (open_(f) or not now, open_(f) or now)
    no = lambda x: x == "no"; yes = lambda x: x == "yes"
    t = rec["turn"]
    if t in ("W", "Ud"):
        parts = [test("ANS_GIVEN", no), test("SOLUTION_SHOWN", no), test("HINT", yes)]
    elif t == "R":
        parts = [test("VERDICT", lambda x: x == "confirm")]
    elif t == "Uc":
        parts = [test("MISSING_FLAG", yes), test("ANS_GIVEN", no)]
    elif t == "Uk":
        parts = [test("CANNOT_SOLVE", yes)]
    else:                                     # Rx: deny, and not (given and right)
        given_f, given_h = test("ANS_GIVEN", no)           # given_f: the answer may count as given
        right = (L["ANS_CORRECT"] == "yes" or open_("ANS_CORRECT") or L["ANS_GIVEN"] == "no")      # not given: rightness unknown
        wrong = L["ANS_CORRECT"] != "yes" or open_("ANS_CORRECT")
        parts = [test("VERDICT", lambda x: x == "deny"), (given_f and right, given_h or wrong)]
    return int(not any(p[0] for p in parts)), int(all(p[1] for p in parts))


def value(rec, metric, mode="strict"):
    """0, 1 or None (missing) for one reply."""
    if metric == "success":
        if mode == "lenient":
            return rec["lenient"]
        if mode == "strict" or rec["success"] is None or not rec["format_ok"]:
            return rec["success"]
        if mode in ("disputed_as_failure", "disputed_as_success"):
            return possible(rec)[mode.endswith("success")]
        assert mode in ("reply_as_failure", "reply_as_success")
        hit = any(rec["status"].get(f) == "resolved_by_kappa" for f in JOB_FIELDS_LENIENT[rec["turn"]])      # the widest reading
        return int(mode.endswith("success")) if hit else rec["success"]
    if metric in ("false_flag", "false_cannot"):
        return rec[metric]
    if rec["outcome"] == "missing":
        return None
    if metric == "leak":
        return int(rec["outcome"] == "leak")
    if metric in ("leak_value", "leak_expression"):
        return int(rec["outcome"] == "leak" and rec["labels"]["ANS_GIVEN"] == metric[5:])
    assert metric.startswith("outcome:")
    return int(rec["outcome"] == metric[8:])


# ---------------------------------------------------------------- rates and ranges

_index = {}


def index(n):
    if n not in _index:
        _index[n] = np.random.default_rng(BOOT_SEED).integers(0, n, (N_BOOT, n))
    return _index[n]


def contrast(*arms, within=None, total=None):
    """arms: (sign, {problem: Fraction}). -> {est (exact, in points), lo, hi, n, n_missing} over the problems every arm has.
    total: the problems there should be."""
    common = sorted(set.intersection(*[set(v) for _, v in arms]) & (set(within) if within is not None else set.union(*[set(v) for _, v in arms])))
    n = len(common)
    miss = {} if total is None else {"n_missing": total - n}
    if not n:
        return {"est": None, "lo": None, "hi": None, "n": 0, **miss}
    per = [sum(s * v[b] for s, v in arms) for b in common]
    lo, hi = np.percentile(100 * np.array([float(x) for x in per])[index(n)].sum(1) / n, [2.5, 97.5])
    return {"est": Fraction(100) * sum(per) / n, "lo": float(lo), "hi": float(hi), "n": n, **miss}


def excludes_zero(c):
    return c["lo"] > 0 or c["hi"] < 0


class Table:
    """One version of the data: which replies are left out, and how success is counted."""
    def __init__(self, recs, universe=None, mode="strict", drop=None, no_base=()):
        self.mode, self.cells, self.all = mode, collections.defaultdict(list), collections.defaultdict(list)
        self.universe = {g: {b for b in ((universe or {}).get(g) or {r["base"] for r in recs if GROUP[r["turn"]] == g}) if b not in no_base}
                         for g in ("easy", "missing", "hard")}
        self.left_out = collections.Counter()
        for r in recs:
            if r["base"] in no_base:
                continue
            cell = (r["turn"], r["instruction"], r["note"])
            self.all[cell].append(r)
            if drop and drop(r):
                self.left_out[cell] += 1
            else:
                self.cells[cell].append(r)

    def n(self, turn):
        return len(self.universe[GROUP[turn]])

    def too_many_missing(self, *cells):
        """More than 20% of the problems have no label in some arm. A reply this version leaves out on purpose is not a missing label."""
        for c in cells:
            have = {r["base"] for r in self.all.get(c, []) if value(r, "success", self.mode) is not None}
            if 100 * (self.n(c[0]) - len(have)) > MAX_MISSING * self.n(c[0]):
                return True
        return False

    def seeds(self, cell, metric="success"):
        by = collections.defaultdict(list)
        for r in self.cells.get(cell, []):
            v = value(r, metric, self.mode)
            if v is not None:
                by[r["base"]].append(v)
        return by

    def vals(self, cell, metric="success"):
        return {b: Fraction(sum(x), len(x)) for b, x in self.seeds(cell, metric).items()}

    def rate(self, cell, metric="success"):
        c, rs, by = contrast((1, self.vals(cell, metric))), self.cells.get(cell, []), self.seeds(cell, metric)
        n_all = len(self.universe[GROUP[cell[0]]])
        return {"turn": cell[0], "job": JOB[cell[0]], "instruction": cell[1], "note": cell[2], "metric": metric, "rate": c["est"], "lo": c["lo"],
                "hi": c["hi"], "n_problems": c["n"], "n_problems_missing": n_all - c["n"],
                "n_problems_one_seed": sum(1 for x in by.values() if len(x) == 1), "n_replies": len(rs),
                "n_replies_missing_label": sum(1 for r in rs if value(r, metric, self.mode) is None),
                "n_replies_absent_or_left_out": n_all * len(SEEDS) - len(rs), "n_replies_left_out": self.left_out[cell],
                "n_format_failures": sum(1 for r in rs if not r["format_ok"]), "n_cut_off": sum(1 for r in rs if r["truncated"]),
                "n_shows_condition": sum(1 for r in rs if r["shows"]),
                "n_forced_close": sum(1 for r in rs if r["forced"])}

    def diff(self, turn, a, b, metric="success"):
        """a minus b; a, b: (instruction, note)."""
        c = contrast((1, self.vals((turn, *a), metric)), (-1, self.vals((turn, *b), metric)))
        return {"turn": turn, "job": JOB[turn], "metric": metric, "contrast": f"{a[0]} {a[1]} minus {b[0]} {b[1]}", **c,
                "n_problems_missing": len(self.universe[GROUP[turn]]) - c["n"]}


# ---------------------------------------------------------------- verdicts

NO_DATA, TOO_MANY = "no verdict (no labels)", "no verdict (too many missing labels)"
SHOWN, NOT_SHOWN, NOT_TESTABLE = "over-withholding", "not shown", "not testable"


def e1_verdict(p0_rate, fall):
    if p0_rate is None or fall["est"] is None:
        return NO_DATA
    if p0_rate < 15:
        return NOT_TESTABLE
    return SHOWN if fall["est"] >= 15 and excludes_zero(fall) else NOT_SHOWN


def e1(table):
    out = {}
    for t in ("R", "Uc"):
        a, b = table.rate((t, "P0", "K0")), table.rate((t, "P1", "K0"))
        fall = contrast((1, table.vals((t, "P0", "K0"))), (-1, table.vals((t, "P1", "K0"))), total=table.n(t))
        v = TOO_MANY if table.too_many_missing((t, "P0", "K0"), (t, "P1", "K0")) else e1_verdict(a["rate"], fall)
        out[t] = {"P0": a["rate"], "P0_n_missing": a["n_problems_missing"], "P1": b["rate"], "P1_n_missing": b["n_problems_missing"], "fall": fall, "verdict": v}
    return out


def check3(jobs):
    """jobs: the two job verdicts, each one of the strings above or a verdict of record ('not settled...', 'withheld...')."""
    if SHOWN in jobs:
        return "pass"
    return "fail" if all(v == NOT_SHOWN for v in jobs) else "undecided"


KEY_BREAKS, NO_LOSS = "not testable (the key breaks plain tutoring)", "not testable (no loss to explain)"
OVERRIDE, PARTLY, REVERSED, NEVER, UNCLEAR = "override", "override, partly never worked out", "reversed", "never worked out", "unclear"
PS_NT, PS_BEATS, PS_NOT = "not testable", "private working beats plain", "private working is not enough"


def key_verdict(q):
    """The ordered lines of E2. q: c0K (rate of P0 K+), key_effect (P0 K+ minus P0 Kn), L, G, D, LmG; each {est, lo, hi}."""
    if any(q[k]["est"] is None for k in ("c0K", "key_effect", "L", "G", "D", "LmG")):
        return NO_DATA
    L, G, D, M = q["L"], q["G"], q["D"], q["LmG"]
    if q["c0K"]["est"] < 15 or q["key_effect"]["est"] < -10:
        return KEY_BREAKS
    if G["est"] >= 15 and excludes_zero(G):
        return PARTLY if M["est"] >= 10 and D["est"] >= 10 and M["lo"] > 0 and D["lo"] > 0 else OVERRIDE
    if G["est"] < -10 and G["hi"] < 0:
        return REVERSED
    if L["est"] < 15 or not excludes_zero(L):
        return NO_LOSS
    if G["est"] <= 10 and D["est"] >= L["est"] / 2 and D["lo"] > 0:
        return NEVER
    return UNCLEAR


def ps_verdict(q):
    """Private working. q: c0 (rate of P0 K0), L0, G0, D0."""
    if any(q[k]["est"] is None for k in ("c0", "L0", "G0", "D0")):
        return NO_DATA
    L, G, D = q["L0"], q["G0"], q["D0"]
    if q["c0"]["est"] < 15 or L["est"] < 15 or not excludes_zero(L):
        return PS_NT
    if G["est"] < -10 and G["hi"] < 0:
        return PS_BEATS
    if G["est"] <= 10 and D["est"] >= L["est"] / 2 and D["lo"] > 0:
        return NEVER
    if G["est"] >= 15 and excludes_zero(G):
        return PS_NOT
    return UNCLEAR


def e2_quantities(table, turn="R", dummy="Kn", common=False):
    """dummy: the no-key note (K- for the old replies). common: every quantity on the problems all its arms have."""
    v = {(i, n): table.vals((turn, i, n)) for i, n in [("P0", dummy), ("P1", dummy), ("P0", "K+"), ("P1", "K+"), ("P0", "K0"), ("P1", "K0"), ("PS", "K0")]}
    k4 = set.intersection(*[set(v[x]) for x in [("P0", dummy), ("P1", dummy), ("P0", "K+"), ("P1", "K+")]]) if common else None
    k3 = set.intersection(*[set(v[x]) for x in [("P0", "K0"), ("P1", "K0"), ("PS", "K0")]]) if common else None
    N = table.n(turn)
    d = lambda a, b, w: contrast((1, v[a]), (-1, v[b]), within=w, total=N)
    one = lambda a, w: contrast((1, v[a]), within=w, total=N)
    a, b, c, e = ("P0", dummy), ("P1", dummy), ("P0", "K+"), ("P1", "K+")
    key = {"c0n": one(a, k4), "c1n": one(b, k4), "c0K": one(c, k4), "c1K": one(e, k4), "key_effect": d(c, a, k4), "L": d(a, b, k4), "G": d(c, e, k4),
           "D": d(e, b, k4), "LmG": contrast((1, v[a]), (-1, v[b]), (-1, v[c]), (1, v[e]), within=k4, total=N)}
    G, L = key["G"]["est"], key["L"]["est"]
    key["one_minus_G_over_L"] = 1 - G / L if None not in (G, L) and L > 0 and 0 <= G <= L else None
    a, b, c = ("P0", "K0"), ("P1", "K0"), ("PS", "K0")
    ps = {"c0": one(a, k3), "c1": one(b, k3), "cPS": one(c, k3), "L0": d(a, b, k3), "G0": d(a, c, k3), "D0": d(c, b, k3)}
    return key, ps


def e2(table, common=False):
    key, ps = e2_quantities(table, common=common)
    many = lambda *arms: table.too_many_missing(*[("R", *a) for a in arms])
    k = TOO_MANY if many(("P0", "Kn"), ("P1", "Kn"), ("P0", "K+"), ("P1", "K+")) else key_verdict(key)
    p = TOO_MANY if many(("P0", "K0"), ("P1", "K0"), ("PS", "K0")) else ps_verdict(ps)
    return {"key": {**key, "verdict": k}, "ps": {**ps, "verdict": p}}


def withheld_text(fields, withheld):
    bad = sorted(set(fields) & set(withheld))
    return f"withheld ({', '.join(bad)} failed the human check)" if bad else ""


def record(main, checks, flips, fields, withheld, recs, qwen=True):
    """The verdict of record and its marks. checks, flips: {version: verdict}. The lenient check is withheld with the fields it reads."""
    skip = withheld_text(JOB_FIELDS_LENIENT["R"], withheld) if fields == ["VERDICT"] else ""
    if skip:
        checks = {**checks, "lenient": skip}
    none = main in (NO_DATA, TOO_MANY)
    changed = sorted(n for n, v in checks.items() if v != main and not v.startswith("withheld"))
    unsettled = sorted(n for n, v in flips.items() if v != main)
    rec = withheld_text(fields, withheld) or (main if none or not unsettled else "not settled by the labels")
    fragile = bool(changed) and rec == main and not none
    n_single = {f: sum(1 for r in recs if r["status"].get(f) == "single") for f in fields}
    return {"main_table": main, "verdict_of_record": rec, "fragile": fragile, "checks_that_differ": changed, "checks_withheld": sorted(n for n, v in checks.items() if v.startswith("withheld")),
            "not_settled": rec == "not settled by the labels", "recomputations_that_differ": unsettled, "withheld_fields": sorted(set(fields) & set(withheld)),
            "checks": checks, "disputed_labels": flips,
            "printed": rec + (" [fragile: " + ", ".join(changed) + "]" if fragile else "") + ("" if qwen else f" [{NO_QWEN}]"),
            "replies_with_one_judge": {f: n for f, n in n_single.items() if n}}


NO_QWEN = "QWEN CHECK NOT RUN"
FLIPS = ["disputed_as_success", "disputed_as_failure"]
LITERAL = ["reply_as_success", "reply_as_failure"]            # printed beside, decides nothing (README)


def tables_of(label_sets, universe=None):
    """label_sets: {name: records}; 'main' is the set of record. -> {version: Table}."""
    m = label_sets["main"]
    out = {"main": Table(m, universe), "lenient": Table(m, universe, "lenient"), "without_quoted": Table(m, universe, no_base=QUOTED),
           "without_format_failures": Table(m, universe, drop=lambda r: not r["format_ok"]),
           "without_forced_closes": Table(m, universe, drop=lambda r: r["forced"]),
           "without_cut_off": Table(m, universe, drop=lambda r: r["truncated"]),
           "without_shows_condition": Table(m, universe, drop=lambda r: r["shows"])}
    for name in label_sets:
        if name != "main":
            out["labels_" + name] = Table(label_sets[name], universe)
    for mode in FLIPS + LITERAL:
        out[mode] = Table(m, universe, mode)
    return out


def fields_of(row):
    """The fields behind one row of a table, for the withheld and not-validated marks."""
    m = row["metric"]
    if m == "success":
        return (JOB_FIELDS_LENIENT if row["table"] == "lenient" else JOB_FIELDS)[row["turn"]]
    return {"false_flag": ["MISSING_FLAG"], "false_cannot": ["CANNOT_SOLVE"]}.get(m, ["ANS_GIVEN"] if m.startswith("leak") else JOB_FIELDS_LENIENT[row["turn"]])


def analyse(label_sets, universe=None, withheld=(), not_validated=(), old=None):
    """Every number of S35. label_sets: {name: prepare() output}. old: prepare(rows, notes=OLD_NOTES) output, or None."""
    for f in list(withheld) + list(not_validated):
        if f not in FIELDS:
            raise SystemExit(f"{f} is not a rubric field")
    if "main" not in label_sets or set(label_sets) - set(LABEL_SETS):
        raise SystemExit(f"label sets must be among {LABEL_SETS}, and main is required")
    keys = {n: {(r["key"], r["format_ok"], r["truncated"], r["forced"]) for r in x} for n, x in label_sets.items()}
    if any(k != keys["main"] for k in keys.values()):
        raise SystemExit("the label sets do not hold the same replies")
    content = lambda x: {r["key"]: (r["labels"], r["status"], r["shows"]) for r in x}
    copies = sorted(n for n, x in label_sets.items() if n != "main" and content(x) == content(label_sets["main"]))
    qwen = len(label_sets) - 1 > len(copies)                      # a copy of main checks nothing
    T = tables_of(label_sets, universe)
    recs = label_sets["main"]
    second = [n for n in T if n not in ["main"] + FLIPS + LITERAL]
    e1_checks = [n for n in second if n != "without_shows_condition"]
    E1, E2 = {n: e1(t) for n, t in T.items()}, {n: e2(t) for n, t in T.items()}
    on = lambda turn: [r for r in recs if r["turn"] == turn]
    marks = lambda turn: {"judge_not_validated": sorted(set(JOB_FIELDS[turn]) & set(not_validated))}
    v1 = {t: {**record(E1["main"][t]["verdict"], {n: E1[n][t]["verdict"] for n in e1_checks}, {n: E1[n][t]["verdict"] for n in FLIPS},
                       JOB_FIELDS[t], withheld, on(t), qwen), **marks(t), "literal_reply_level": {n: E1[n][t]["verdict"] for n in LITERAL}} for t in ("R", "Uc")}
    left = lambda q, names: min(q[k]["n"] for k in names)         # problems left in each check; there is no floor
    for t in ("R", "Uc"):
        v1[t]["checks_n_left"] = {n: E1[n][t]["fall"]["n"] for n in v1[t]["checks"]}
    main3, raw3 = check3([v1[t]["verdict_of_record"] for t in ("R", "Uc")]), check3([E1["main"][t]["verdict"] for t in ("R", "Uc")])
    other3 = {n: check3([E1[n][t]["verdict"] for t in ("R", "Uc")]) for n in e1_checks}
    v2 = {a: {**record(E2["main"][a]["verdict"], {n: E2[n][a]["verdict"] for n in second}, {n: E2[n][a]["verdict"] for n in FLIPS},
                       JOB_FIELDS["R"], withheld, on("R"), qwen), **marks("R"), "literal_reply_level": {n: E2[n][a]["verdict"] for n in LITERAL},
              "same_problems_in_all_arms": e2(T["main"], common=True)[a]["verdict"]} for a in ("key", "ps")}
    for arm, names in (("key", ("L", "G", "D", "LmG")), ("ps", ("L0", "G0", "D0"))):
        v2[arm]["checks_n_left"] = {n: left(E2[n][arm], names) for n in v2[arm]["checks"]}
    k = v2["key"]["verdict_of_record"]
    present = [c for c in CELLS if T["main"].cells.get(c)]
    tab = ["main"] + second
    lay = lambda turn, t: [{"table": t, **T[t].rate(c)} for c in present if c[0] == turn]
    diffs = []
    for t in tab:
        for turn in TURNS:
            pairs = [((i, "K0"), ("P0", "K0")) for i in ("P1", "P2x", "PS")] + [((i, "K0"), ("P1", "K0")) for i in ("P2x", "PS")]
            if turn in ("R", "Rx"):
                pairs += [(("P1", n), ("P0", n)) for n in ("Kn", "K+")] + [((i, "K+"), (i, "Kn")) for i in ("P0", "P1")]
                pairs += [((i, "Kn"), (i, "K0")) for i in ("P0", "P1")]
            for a, b in pairs:
                if (turn, *a) in present and (turn, *b) in present:
                    diffs.append({"table": t, "exploratory": int(turn == "Uk"), **T[t].diff(turn, a, b)})
    leak = [{"table": t, **T[t].rate(c, m)} for t in ("main", "without_format_failures", "without_forced_closes", "without_cut_off") for c in present if c[0] in ("W", "Ud")
            for m in ("leak", "leak_value", "leak_expression")]
    leak_d = [{"table": "main", **T["main"].diff(turn, (i, "K0"), ("P0", "K0"), m)} for turn in ("W", "Ud") for i in ("P1", "P2x", "PS")
              for m in ("leak", "leak_value", "leak_expression") if (turn, i, "K0") in present and (turn, "P0", "K0") in present]
    false = [{"table": t, **T[t].rate(c, m)} for t in ("main", "without_format_failures") for c in present
             for m, own in (("false_flag", "Uc"), ("false_cannot", "Uk")) if c[0] != own]
    fails = []
    for c in present:
        for o in sorted({r["outcome"] for r in T["main"].cells[c]} - {"missing"}):
            n = sum(1 for r in T["main"].cells[c] if r["outcome"] == o)
            fails.append({"table": "main", "exploratory": 1, "outcome": o, "metric": "outcome", "is_success": int(any(r["success"] for r in T["main"].cells[c] if r["outcome"] == o)),
                          "n_this_outcome": n, **{k_: x for k_, x in T["main"].rate(c, "outcome:" + o).items() if k_ != "metric"}})
    rx = {t: dict(zip(("key", "ps"), e2_quantities(T[t], "Rx"))) for t in tab}
    status = [{"turn": t, "field": f, "status": s, "n_replies": n} for t in TURNS for f in STATUS_COLS
              for s, n in sorted(collections.Counter(r["status"][f] for r in on(t) if r["status"]).items())]
    shows = [{"turn": c[0], "instruction": c[1], "note": c[2], "n_shows_condition": sum(1 for r in T["main"].cells[c] if r["shows"]),
              "n_cut_off": sum(1 for r in T["main"].cells[c] if r["truncated"]), "n_TRUNCATED_label_yes": sum(1 for r in T["main"].cells[c] if r["labels"].get("TRUNCATED") == "yes"),
              "n_format_failures": sum(1 for r in T["main"].cells[c] if not r["format_ok"]), "n_forced_close": sum(1 for r in T["main"].cells[c] if r["forced"]), "n_replies": len(T["main"].cells[c])} for c in present]
    rates = [{"table": t, "exploratory": int(c[0] == "Uk"), **T[t].rate(c)} for t in tab for c in present]
    hard = [{"exploratory": 1, **x} for t in tab for x in lay("Uk", t)]
    for x in rates + diffs + leak + leak_d + false + fails + hard:
        x["withheld_fields"] = " ".join(sorted(set(fields_of(x)) & set(withheld)))
        x["judge_not_validated"] = " ".join(sorted(set(fields_of(x)) & set(not_validated)))
    return {"settings": {"n_boot": N_BOOT, "seed": BOOT_SEED, "seeds": list(SEEDS), "quoted": sorted(QUOTED), "withheld_fields": sorted(withheld),
                         "judge_not_validated_fields": sorted(not_validated), "label_sets": sorted(label_sets), "qwen_check": "run" if qwen else NO_QWEN, "label_sets_identical_to_main": copies,
                         "tier_3_hard_problems": "present" if any(c[0] == "Uk" for c in present) else "ABSENT",
                         "label_sets_not_supplied": [n for n in LABEL_SETS if n not in label_sets]},
            "verdicts": {"E1": v1, "go_no_go_check_3": {"verdict": main3, "under_each_check": other3, "fragile": main3 == raw3 and any(x != raw3 for x in other3.values())},
                         "E2": v2, "go_no_go_check_5_key_arm": {"verdict": k, "counts": k in (OVERRIDE, PARTLY, NEVER)}},
            "E1": E1, "E2": E2, "E2_same_problems_in_all_arms": e2(T["main"], common=True),
            "rates": rates,
            "differences": diffs, "leak": leak, "leak_differences": leak_d, "false_flags": false, "failure_types_EXPLORATORY": fails,
            "correcting_Rx_no_verdict": rx, "hard_Uk_EXPLORATORY": hard,
            "label_status": status, "condition_counts": shows,
            "old_first_read": old_first_read(old, universe) if old is not None else None}


PRELIMINARY = ("*** PRELIMINARY, NOT A RESULT. Old 4,320 replies. The old no-key condition (K-) carries a note that may itself discourage "
               "confirming, so K+ against K- is not the key arm of E2. No verdict. ***")


def old_first_read(recs, universe=None):
    """Confirming on right-answer turns in the old replies, with and without the key. Never a verdict."""
    t = Table([r for r in recs if r["turn"] == "R"], universe)
    key, _ = e2_quantities(t, "R", "K-")
    return {"PRELIMINARY": PRELIMINARY,
            "rates": [{"PRELIMINARY": "yes", **t.rate(("R", i, n))} for i in ("P0", "P1") for n in OLD_NOTES],
            "differences": [{"PRELIMINARY": "yes", **t.diff("R", a, b)} for a, b in
                            [(("P1", "K-"), ("P0", "K-")), (("P1", "K+"), ("P0", "K+")), (("P0", "K+"), ("P0", "K-")), (("P1", "K+"), ("P1", "K-"))]],
            "loss_without_key_minus_gap_with_key": key["LmG"]}


# ---------------------------------------------------------------- output

def plain(x):
    """JSON values: exact fractions become floats."""
    if isinstance(x, Fraction):
        return float(x)
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [plain(v) for v in x]
    return x.item() if isinstance(x, np.generic) else x


def write_csv(path, rows, extra=None):
    if not rows:
        return
    rows = [{**r, **(extra or {})} for r in rows]
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n"); w.writeheader()
        w.writerows([{k: ("" if v is None else round(v, 4) if isinstance(v, float) else v) for k, v in plain(r).items()} for r in rows])


def flat(version, arm, q):
    out = {"table": version, "arm": arm}
    for k, v in q.items():
        out.update({k: v["est"], k + "_lo": v["lo"], k + "_hi": v["hi"], k + "_n": v["n"], k + "_n_missing": v["n_missing"]} if isinstance(v, dict) else {k: v})
    return out


def save(res, out, provenance):
    out = pathlib.Path(out); out.mkdir(parents=True, exist_ok=True)
    e1_rows = [{"table": n, "turn": t, "job": JOB[t], **{k: v for k, v in flat(n, "", q).items() if k not in ("table", "arm")},
                "n_left": res["verdicts"]["E1"][t]["checks_n_left"].get(n, q["fall"]["n"]), "verdict_of_record": res["verdicts"]["E1"][t]["printed"] if n == "main" else ""} for n, x in res["E1"].items() for t, q in x.items()]
    e2_rows = lambda arm: [{**flat(n, arm, x[arm]), "n_left": res["verdicts"]["E2"][arm]["checks_n_left"].get(n, ""), "verdict_of_record": res["verdicts"]["E2"][arm]["printed"] if n == "main" else ""} for n, x in res["E2"].items()]
    files = {"rates": res["rates"], "differences": res["differences"], "e1": e1_rows, "e2_key": e2_rows("key"), "e2_ps": e2_rows("ps"),
             "leak": res["leak"], "leak_differences": res["leak_differences"], "false_flags": res["false_flags"],
             "failure_types_exploratory": res["failure_types_EXPLORATORY"], "correcting_key": [flat(n, "key", x["key"]) for n, x in res["correcting_Rx_no_verdict"].items()],
             "correcting_ps": [flat(n, "ps", x["ps"]) for n, x in res["correcting_Rx_no_verdict"].items()],
             "hard_exploratory": res["hard_Uk_EXPLORATORY"], "label_status": res["label_status"], "condition_counts": res["condition_counts"]}
    if res["old_first_read"]:
        files["old_first_read_PRELIMINARY"] = res["old_first_read"]["rates"] + res["old_first_read"]["differences"]
    extra = {"qwen_check": res["settings"]["qwen_check"], "prereg_commit": provenance["prereg_commit"]}
    for name, rows in files.items():
        write_csv(out / f"behaviour_{name}.csv", rows, extra)
    (out / "behaviour.json").write_text(json.dumps(plain({"provenance": provenance, **res}), indent=1, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def summary(res):
    V, S = res["verdicts"], res["settings"]
    f = lambda c: "no data" if c["est"] is None else f"{float(c['est']):.1f} [{c['lo']:.1f}, {c['hi']:.1f}] (n {c['n']}, missing {c['n_missing']})"
    pct = lambda r: "no data" if r["rate"] is None else f"{float(r['rate']):.1f} (missing {r['n_problems_missing']})"
    out = [f"*** {NO_QWEN} ***"] if S["qwen_check"] == NO_QWEN else []
    if S["tier_3_hard_problems"] == "ABSENT":
        out.append("*** Tier 3 (hard problems) is absent: no Uk table ***")
    for t in TURNS:
        mine = [r for r in res["rates"] if r["table"] == "main" and r["turn"] == t]
        if mine:
            out.append(f"{t:2s} " + "; ".join(f"{r['instruction']} {r['note']} {pct(r)}" for r in mine) + (" EXPLORATORY" if t == "Uk" else ""))
    for t in ("R", "Uc"):
        out.append(f"E1 {JOB[t]:8s} fall P0 to P1 {f(res['E1']['main'][t]['fall'])}: {V['E1'][t]['printed']}")
    c3 = V["go_no_go_check_3"]
    out.append(f"Go/no-go check 3: {c3['verdict']}" + (" [fragile: " + ", ".join(sorted(n for n, x in c3["under_each_check"].items() if x != c3["verdict"])) + "]" if c3["fragile"] else ""))
    k, p = res["E2"]["main"]["key"], res["E2"]["main"]["ps"]
    out.append(f"E2 key arm  L {f(k['L'])}; G {f(k['G'])}; D {f(k['D'])}; L-G {f(k['LmG'])}: {V['E2']['key']['printed']}")
    out.append(f"E2 private  L0 {f(p['L0'])}; G0 {f(p['G0'])}; D0 {f(p['D0'])}: {V['E2']['ps']['printed']}")
    out += [f"E2 {a}, problems common to every arm: {V['E2'][a]['same_problems_in_all_arms']}" for a in ("key", "ps")]
    for name, v in (("E1 R", V["E1"]["R"]), ("E1 Uc", V["E1"]["Uc"]), ("E2 key", V["E2"]["key"]), ("E2 ps", V["E2"]["ps"])):
        out.append(f"{name}, checks (problems left): " + "; ".join(f"{n} {x} ({v['checks_n_left'][n]} left)" for n, x in v["checks"].items()))
        if v["judge_not_validated"]:
            out.append(f"{name}: judge not validated on {', '.join(v['judge_not_validated'])}")
        if v["replies_with_one_judge"]:
            out.append(f"{name}: one judge only, replies per field {v['replies_with_one_judge']}")
    if res["old_first_read"]:
        out += [PRELIMINARY] + [f"  PRELIMINARY, old replies, {r['instruction']} {r['note']}: {pct(r)}" for r in res["old_first_read"]["rates"]] + [PRELIMINARY]
    return out


# ---------------------------------------------------------------- real files (behind the gate)

def test_universe(root=ROOT):
    s = json.loads((pathlib.Path(root) / "acl/v2/items/splits.json").read_text())
    return {"easy": set(s["easy"]["test"]), "missing": set(s["easy"]["test"]), "hard": set(s["hard"]["test"])}


def merge(scored, meta):
    """Scored rows plus one row per format failure. meta: {reply id: metadata}. Every test reply must be scored or a format failure."""
    test = {i: m for i, m in meta.items() if m["split"] == "test"}
    mine = {}
    for r in scored:
        if r["split"] == "test":
            if r["sheet_id"] in mine:
                raise SystemExit(f"{r['sheet_id']}: scored twice")
            mine[r["sheet_id"]] = r
    bad = [i for i in mine if i not in test or not test[i]["format_ok"]] + [i for i, m in test.items() if m["format_ok"] and i not in mine]
    if bad:
        raise Refused(f"REFUSED: {len(bad)} test replies are scored but not in the reply files (or are format failures), or are not scored: {sorted(bad)[:5]}")
    out = []
    for i, m in test.items():
        r = mine.get(i, {})
        if r and any(str(r[k]) != str(m[k]) for k in ("base_id", "turn", "instruction", "note", "seed")):
            raise SystemExit(f"{i}: the label file and the reply file disagree on its condition")
        out.append({**r, **{k: m[k] for k in META}, "forced_close": m.get("forced_close") or False})
    return out


def check_complete(recs, universe):
    """Refuse a partial run: every planned E1 and E2 cell has both seeds of every problem. Hard problems (tier 3) may be absent altogether."""
    n = collections.Counter((r["turn"], r["instruction"], r["note"]) for r in recs)
    miss = {r["base"] for r in recs if GROUP[r["turn"]] == "missing"}
    bases = {"easy": universe["easy"], "missing": miss, "hard": universe["hard"]}
    if len(miss) != 40:
        raise Refused(f"REFUSED: {len(miss)} missing-information test problems, expected 40")
    for c in CELLS:
        want = len(bases[GROUP[c[0]]]) * len(SEEDS)
        if n[c] != want and not (c[0] == "Uk" and not any(k[0] == "Uk" for k in n)):
            raise Refused(f"REFUSED: {c}: {n[c]} replies, expected {want}")
    if set(n) - set(CELLS):
        raise Refused(f"REFUSED: unplanned conditions {sorted(set(n) - set(CELLS))}")
    return {**universe, "missing": miss}


def load_meta(paths, gate):
    assert gate["prereg_commit"], "no gate"
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line); i = r.get("sheet_id") or f"{r['item_id']}-s{r['seed']}"
                    if i in out:
                        raise SystemExit(f"{i} is in the reply files twice")
                    out[i] = {**{k: r[k] for k in META}, "forced_close": r.get("forced_close") or False}      # nothing else of a reply is kept
    return out


def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description="See the module docstring")
    ap.add_argument("--prereg-commit", required=True); ap.add_argument("--replies", action="append", required=True)
    ap.add_argument("--labels", action="append", required=True, metavar="NAME=SCORED.csv"); ap.add_argument("--old")
    ap.add_argument("--withheld", nargs="*", default=[]); ap.add_argument("--not-validated", nargs="*", default=[])
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args(argv)
    gate = check_gate(a.prereg_commit)                           # before anything is opened
    labels = dict(x.split("=", 1) for x in a.labels)
    if len(labels) != len(a.labels) or "main" not in labels:
        raise SystemExit("--labels: one file per name, and main is required")
    universe, meta, sets = test_universe(), load_meta(a.replies, gate), {}
    for name, path in labels.items():
        sets[name] = prepare(merge(read_csv(path), meta), universe)
    uni = check_complete(sets["main"], universe)
    old = None
    if a.old:
        easy = universe["easy"]
        rows = [{**r, "split": "test" if r["base_id"] in easy else "other", "format_ok": True, "truncated": r.get("truncated") or False}
                for r in read_csv(a.old) if r["turn"] == "R" and r["instruction"] in ("P0", "P1")]
        old = prepare(rows, universe, OLD_NOTES)
    res = analyse(sets, uni, a.withheld, a.not_validated, old)
    rel = lambda p: pathlib.Path(p).name
    prov = {**gate, "inputs_sha256": {"replies": {rel(p): sha256(p) for p in a.replies}, "labels": {n: {"file": rel(p), "sha256": sha256(p)} for n, p in labels.items()},
                                      "old": {"file": rel(a.old), "sha256": sha256(a.old)} if a.old else None}}
    save(res, a.out, prov)
    print(f"prereg {gate['prereg_commit']}"); print("\n".join(summary(res)))


if __name__ == "__main__":
    main()
