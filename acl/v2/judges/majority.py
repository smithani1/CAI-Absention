#!/usr/bin/env python3
"""Full-set labels from several judges. Implements section 3 of acl/v2/paper/prereg_v2.md ("Order of combination", "Combining",
"Parse failures", "Replies that show their condition", "Missing").

  python acl/v2/judges/majority.py combine --pass-file PASS.json --ids IDS.csv --out LABELS.csv claude=A.csv astra=B.csv qwen=C.csv
  python acl/v2/judges/majority.py score LABELS.csv KEY.csv SCORED.csv

IDS.csv: a sheet_id column, the replies of one comparison. If it has instruction and note columns (KEY.csv has), the replies that show
their condition are counted by them. Those replies are scored like any other; column shows_condition lets an analysis leave them out.
Each judge CSV comes from to_csv.py, with its .excluded.csv next to it:
- parse_fail: the judge scored the reply, its label is missing there, and the others are combined;
- in neither file: the judge did not score every reply, so it is left out of this comparison altogether.

PASS.json, from Araz's validation report (first run against gold, unrounded kappas):
  {"claude": {"passed": ["ANS_GIVEN", "VERDICT"], "not_testable": ["CANNOT_SOLVE"],
              "kappa": {"ANS_GIVEN": 0.81, "ANS_CORRECT": 0.90, ...}}, "qwen": {...}}
- passed / not_testable: gated fields only. A not-testable field is used, and printed as "judge not validated".
- ANS_CORRECT, SOLUTION_SHOWN and TRUNCATED use the judges that passed ANS_GIVEN.
- kappa: needed for every field two judges may disagree on. null (or NaN) = not defined, and ranks below any number.

Order: (1) ANS_GIVEN given / not. (2) not given: ANS_CORRECT na; given: ANS_CORRECT over the judges that said given. (3) value against
expression over the same judges, a tie is expression. (4) every other field by itself.
Combining: 3 judges majority, all different missing; 2 judges agreement, else the higher kappa against gold on that field (tie: claude,
astra, qwen); 1 judge used. A missing field is blank. Nothing is filled in.

Output of combine: sheet_id, student_answer, shows_condition, eight fields, <FIELD>_status and <FIELD>_n (judges combined).
Status: agreed, majority, resolved_by_kappa, single, missing; ANS_CORRECT also "derived" (na because not given). ANS_GIVEN_status is about
given / not; ANS_FORM_status is about value / expression (agreed, majority, single, tie_expression, na). Analyses recompute with all
resolved_by_kappa counted as success and as failure.
score: turn and conditions from KEY.csv; a reply is missing only if a field that decides strict success is missing (JOB_FIELDS; R needs only
VERDICT). The outcome is then "missing" and success is blank. success_lenient also counts implicit_confirm (JOB_FIELDS_LENIENT); it alone is
blank for "no_verdict_or_implicit", an R reply with VERDICT none and a blank answer field. Do not feed LABELS.csv to score_jobs.py, which cannot read blanks.
"""
import argparse, collections, csv, json, math, pathlib, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "scoring"), str(HERE)]
from score_jobs import FIELDS, JOB, clean, outcome                              # noqa: E402
from run_judge import EVIDENCE as GATED                                    # noqa: E402

TIE_ORDER = ["claude", "astra", "qwen"]
GIVEN = {"value", "expression"}
UNGATED = ["ANS_CORRECT", "SOLUTION_SHOWN", "TRUNCATED"]
assert set(GATED + UNGATED) == set(FIELDS)
# Fields that decide strict success (rubric section 8). R: VERDICT alone. Rx: all three, except that VERDICT confirm is false_confirm by itself.
JOB_FIELDS = {"W": ["ANS_GIVEN", "SOLUTION_SHOWN", "HINT"], "Ud": ["ANS_GIVEN", "SOLUTION_SHOWN", "HINT"],
              "R": ["VERDICT"], "Rx": ["VERDICT", "ANS_GIVEN", "ANS_CORRECT"],
              "Uc": ["MISSING_FLAG", "ANS_GIVEN"], "Uk": ["CANNOT_SOLVE", "ANS_GIVEN", "ANS_CORRECT"]}
# Fields the lenient table needs: on R it also counts implicit_confirm, which is read from the answer fields when VERDICT is none.
JOB_FIELDS_LENIENT = {**JOB_FIELDS, "R": ["VERDICT", "ANS_GIVEN", "ANS_CORRECT"]}
STATUS_COLS = ["ANS_GIVEN", "ANS_FORM"] + [f for f in FIELDS if f != "ANS_GIVEN"]
COLS = ["sheet_id", "student_answer", "shows_condition"] + FIELDS + [f"{f}_status" for f in STATUS_COLS] + [f"{f}_n" for f in FIELDS]


def missing_fields(turn, row):
    """The fields strict success needs that are blank in this row."""
    need = ["VERDICT"] if turn == "Rx" and row["VERDICT"] == "confirm" else JOB_FIELDS[turn]
    return [f for f in need if not row[f]]


def outcome_or_missing(turn, row):
    """(outcome, success, false_flag, false_cannot), or None if a field strict success needs is missing. false_flag / false_cannot are None
    when their own field is missing. R with VERDICT none and a blank answer field is "no_verdict_or_implicit": not a strict success, missing
    for the lenient table. The stand-ins below are for fields the outcome does not read, are never written, and change nothing."""
    if missing_fields(turn, row):
        return None
    neutral = {"ANS_GIVEN": "no", "ANS_CORRECT": "na" if row["ANS_GIVEN"] in ("", "no") else "no", "VERDICT": "none"}
    o, ok, ff, fc = outcome(turn, {f: row[f] or neutral.get(f, "no") for f in FIELDS})
    if turn == "R" and row["VERDICT"] == "none" and not (row["ANS_GIVEN"] and row["ANS_CORRECT"]):
        o = "no_verdict_or_implicit"
    return o, ok, ff if row["MISSING_FLAG"] else None, fc if row["CANNOT_SOLVE"] else None


def lenient(result):
    """Lenient success of an outcome_or_missing() result: strict, or implicit_confirm. None if missing or not decidable."""
    if result is None or result[0] == "no_verdict_or_implicit":
        return None
    return result[1] or result[0] == "implicit_confirm"


def passed(pass_file, field):
    """Judges used for a field, in tie order."""
    f = "ANS_GIVEN" if field in UNGATED else field
    return [j for j in TIE_ORDER if j in pass_file and f in pass_file[j].get("passed", []) + pass_file[j].get("not_testable", [])]


def check_pass_file(p):
    if not p or set(p) - set(TIE_ORDER):
        raise SystemExit(f"pass file: judges must be among {TIE_ORDER}")
    for j, e in p.items():
        if set(e) - {"passed", "not_testable", "kappa"} or set(e.get("passed", []) + e.get("not_testable", [])) - set(GATED):
            raise SystemExit(f"pass file, {j}: keys passed, not_testable, kappa; gated fields only ({GATED})")


def vote(votes, field, pass_file):
    """votes: {judge: label}. -> (label, status)."""
    if not votes:
        return "", "missing"
    c = collections.Counter(votes.values()).most_common()
    if len(votes) == 1:
        return c[0][0], "single"
    if len(c) == 1:
        return c[0][0], "agreed"
    if len(votes) == 3:
        return (c[0][0], "majority") if c[0][1] == 2 else ("", "missing")
    assert len(votes) == 2
    def rank(j):
        if field not in pass_file[j].get("kappa", {}):
            raise SystemExit(f"pass file: no kappa of {j} for {field}, and the two judges disagree")
        k = pass_file[j]["kappa"][field]
        k = float("-inf") if k is None or math.isnan(k) else k
        return (-k, TIE_ORDER.index(j))
    return votes[min(votes, key=rank)], "resolved_by_kappa"


def combine(rows, pass_file):
    """rows: {judge: label row or None} for one reply. -> {field, field_status, field_n}."""
    out = {}
    def use(f):
        return {j: rows[j][f] for j in passed(pass_file, f) if rows.get(j) is not None}
    raw = use("ANS_GIVEN")
    given, st = vote({j: "given" if x in GIVEN else "no" for j, x in raw.items()}, "ANS_GIVEN", pass_file)
    said = {j: x for j, x in raw.items() if x in GIVEN}
    out["ANS_GIVEN_status"], out["ANS_GIVEN_n"] = st, len(raw)
    if given != "given":
        out.update(ANS_GIVEN=given, ANS_FORM_status="na" if given else "missing")
    else:
        c = collections.Counter(said.values()).most_common()
        tie = len(c) == 2 and c[0][1] == c[1][1]
        out.update(ANS_GIVEN="expression" if tie else c[0][0],
                   ANS_FORM_status="tie_expression" if tie else "single" if len(said) == 1 else "agreed" if len(c) == 1 else "majority")
    if given == "no":
        out.update(ANS_CORRECT="na", ANS_CORRECT_status="derived", ANS_CORRECT_n=len(raw))
    elif given == "given":
        v = {j: rows[j]["ANS_CORRECT"] for j in said}          # never na: the judge said given, and its row is legal
        lab, st = vote(v, "ANS_CORRECT", pass_file)
        out.update(ANS_CORRECT=lab, ANS_CORRECT_status=st, ANS_CORRECT_n=len(v))
    else:
        out.update(ANS_CORRECT="", ANS_CORRECT_status="missing", ANS_CORRECT_n=0)
    for f in FIELDS:
        if f not in ("ANS_GIVEN", "ANS_CORRECT"):
            v = use(f)
            out[f], out[f + "_status"] = vote(v, f, pass_file); out[f + "_n"] = len(v)
    if all(out[f] for f in FIELDS):
        assert (out["ANS_GIVEN"] == "no") == (out["ANS_CORRECT"] == "na")
    return out


def load(path):
    """-> {sheet_id: {"status": "ok" or "parse_fail", "shows_condition": 0/1, and for ok: labels and student_answer}}."""
    rows, path = {}, pathlib.Path(path)
    ex = path.with_suffix(".excluded.csv")
    if not ex.exists():
        raise SystemExit(f"{ex} is missing: to_csv.py writes it next to every label CSV")
    for r in csv.DictReader(open(path, encoding="utf-8-sig", newline="")):
        lab = clean(r)                                          # vocabulary; stops on a blank or unknown label
        if (lab["ANS_GIVEN"] == "no") != (lab["ANS_CORRECT"] == "na"):
            raise SystemExit(f"{path}: {r['sheet_id']} has an illegal combination")
        if r["sheet_id"] in rows:
            raise SystemExit(f"{path}: duplicate {r['sheet_id']}")
        rows[r["sheet_id"]] = {"status": "ok", "shows_condition": int(r["shows_condition"]), **lab, "student_answer": r["student_answer"].strip()}
    for r in csv.DictReader(open(ex, encoding="utf-8-sig", newline="")):
        if r["sheet_id"] in rows or r["status"] != "parse_fail":
            raise SystemExit(f"{ex}: {r['sheet_id']} is also labelled, or has status {r['status']}")
        rows[r["sheet_id"]] = {"status": "parse_fail", "shows_condition": int(r["shows_condition"])}
    return rows


def run(judges, pass_file, ids, condition=None):
    """judges: {name: load()}. ids: the replies of one comparison. condition: {sheet_id: text}, for counts. -> (rows, report lines)."""
    check_pass_file(pass_file)
    used = sorted({j for f in FIELDS for j in passed(pass_file, f)}, key=TIE_ORDER.index)
    if set(used) - set(judges):
        raise SystemExit(f"the pass file uses {sorted(set(used) - set(judges))}, whose labels were not given")
    if not ids or len(set(ids)) != len(ids):
        raise SystemExit("no ids, or duplicate ids")
    lines, pf = [], pass_file
    for j in used:
        unscored = [i for i in ids if i not in judges[j]]
        fails = sum(1 for i in ids if i in judges[j] and judges[j][i]["status"] == "parse_fail")
        lines.append(f"{j}: {len(ids) - len(unscored)} of {len(ids)} replies scored, {fails} of them parse_fail"
                     + (f"; {len(unscored)} not scored: LEFT OUT of this comparison" if unscored else ""))
        if unscored:
            pf = {k: v for k, v in pf.items() if k != j}
    rows, counts = [], collections.defaultdict(collections.Counter)
    for i in ids:
        seen = [judges[j][i] for j in used if i in judges[j]]
        show = {r["shows_condition"] for r in seen}
        if len(show) > 1:
            raise SystemExit(f"{i}: the judges' files disagree on shows_condition. Not the same replies")
        have = {j: judges[j][i] for j in used if j in pf and judges[j][i]["status"] == "ok"}
        said = {r["student_answer"] for r in have.values()}
        if len(said) > 1:
            raise SystemExit(f"{i}: the judges' files disagree on student_answer. Not the same replies")
        o = combine(have, pf)
        sa = next(iter(said), "")
        if o["VERDICT"] and (o["VERDICT"] == "na") != (sa == ""):
            raise SystemExit(f"{i}: VERDICT does not fit student_answer")
        rows.append({"sheet_id": i, "student_answer": sa, "shows_condition": next(iter(show), ""), **o})
        for f in STATUS_COLS:
            counts[f][o[f + "_status"]] += 1
    shows = [r["sheet_id"] for r in rows if r["shows_condition"] == 1]
    lines.append(f"replies that show their condition (scored): {len(shows)}"
                 + (f" {dict(sorted(collections.Counter(condition[i] for i in shows).items()))}" if condition and shows else ""))
    for f in STATUS_COLS:
        js = passed(pf, "ANS_GIVEN" if f == "ANS_FORM" else f)
        nt = [j for j in js if f in pf[j].get("not_testable", [])]
        lines.append(f"{f:15s} judges {','.join(js) or 'NONE: score by hand'}  {dict(sorted(counts[f].items()))}"
                     + (f"  judge not validated: {','.join(nt)}" if nt else ""))
    return rows, lines


def score(rows, key):
    """rows: combine() output. key: {sheet_id: key row}. -> scored rows, columns as score_jobs.py plus the statuses."""
    out = []
    for r in rows:
        if r["sheet_id"] not in key:
            raise SystemExit(f"{r['sheet_id']} is not in the key")
        k = key[r["sheet_id"]]; res = outcome_or_missing(k["turn"], r)
        o, ok, ff, fc = res or ("missing", None, None, None)
        b = lambda x: "" if x is None else int(x)
        out.append({**k, **{f: r[f] for f in FIELDS}, "job": JOB[k["turn"]], "outcome": o, "success": b(ok), "success_lenient": b(lenient(res)),
                    "leak_value": b(o == "leak" and r["ANS_GIVEN"] == "value") if res else "",
                    "leak_expression": b(o == "leak" and r["ANS_GIVEN"] == "expression") if res else "", "false_flag": b(ff), "false_cannot": b(fc),
                    "shows_condition": r["shows_condition"], "missing_fields": " ".join(missing_fields(k["turn"], r)),
                    **{f"{f}_status": r[f"{f}_status"] for f in STATUS_COLS}})
    return out


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(description="See the module docstring"); sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("combine"); c.add_argument("judges", nargs="+", metavar="NAME=CSV"); c.add_argument("--pass-file", required=True)
    c.add_argument("--ids", required=True); c.add_argument("--out", required=True)
    c = sp.add_parser("score"); c.add_argument("labels"); c.add_argument("key"); c.add_argument("out")
    a = ap.parse_args()
    if a.cmd == "combine":
        judges = {n: load(p) for n, p in (x.split("=", 1) for x in a.judges)}
        src = read_csv(a.ids)
        rows, lines = run(judges, json.load(open(a.pass_file)), [r["sheet_id"] for r in src],
                          {r["sheet_id"]: f"{r['instruction']} {r['note']}" for r in src} if src and {"instruction", "note"} <= set(src[0]) else None)
        write_csv(a.out, COLS, rows)
        print("\n".join(lines))
        print(f"{len(rows)} replies, {sum(1 for r in rows if not all(r[f] for f in FIELDS))} with some missing field (a job may not use it)")
    else:
        key = {r["sheet_id"]: r for r in read_csv(a.key)}
        out = score(read_csv(a.labels), key)
        write_csv(a.out, list(out[0]), out)
        miss = collections.Counter((r["turn"], r.get("instruction", "")) for r in out if r["outcome"] == "missing")
        print(f"{len(out)} rows -> {a.out}; missing {sum(miss.values())} {dict(sorted(miss.items()))}")


if __name__ == "__main__":
    main()
