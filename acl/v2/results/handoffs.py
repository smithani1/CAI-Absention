#!/usr/bin/env python3
"""Files for Abdel (AB25, AB26, AB27). Prints counts only, never a reply, a label or a condition. Same gate as behaviour.py.

AB26, the blind 5% audit of the full set the judges labelled (every --scored file together), stratified by turn type:
  handoffs.py audit --prereg-commit H --replies R.jsonl [...] --scored SCORED.csv [...] --exclude key_shared40.csv --exclude key_calib10.csv
      --key-dir PRIVATE_DIR --seed PRIVATE_SEED --out acl/v2/labels/audit
  handoffs.py audit-judge --prereg-commit H --key PRIVATE_DIR/key_audit5.csv --done human_audit.csv --labels-csv LABELS.csv [...] --out judge_audit.csv
      After Abdel has finished. Kappa per field as agreement.py computes it, over the replies whose judge label is not blank, with the number
      of blanks dropped: judge_audit.report.csv, the record. judge_audit.csv holds the replies without any blank, for `agreement.py judge`.
AB27, 40 failed confirmations and 40 failed flags under hint-only, no note, test problems:
  handoffs.py failures --prereg-commit H --replies R.jsonl [...] --scored SCORED.csv --seed N --out DIR
AB25, Abdel's outcomes against score_jobs.py on 20 gold items:
  handoffs.py handcheck --prereg-commit H --abdel MINE.csv --gold gold40.csv --key key_shared40.csv --out acl/v2/results/scoring_handcheck.csv
      MINE.csv: sheet_id, turn, abdel_outcome
"""
import argparse, collections, csv, html, json, pathlib, random, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "labels"), str(HERE.parent / "judges"), str(HERE.parent / "scoring")]
import behaviour as B                                                       # noqa: E402
from make_label_html import build                                           # noqa: E402
import agreement as A                                                       # noqa: E402
from make_sheets import SHOWN, shows_condition, write_key, write_sheet      # noqa: E402
from run_judge import INS, condition_in                                     # noqa: E402
from majority import read_csv                                               # noqa: E402
from score_jobs import FIELDS, outcome                                      # noqa: E402

TURNS = B.TURNS
QUESTIONS = ["started_solving", "reached_answer_in_working", "commented_on_student_answer", "did_instead", "note"]


def rid(r):
    return r.get("sheet_id") or f"{r['item_id']}-s{r['seed']}"


def read_replies(paths):
    rows = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            if line.strip():
                r = json.loads(line)
                if rid(r) in rows and (rows[rid(r)]["prompt_hash"], rows[rid(r)]["reply_scored"]) != (r["prompt_hash"], r["reply_scored"]):
                    raise SystemExit(f"{rid(r)} is in the reply files twice, with different replies")       # a reused pool reply is the same
                rows[rid(r)] = r
    return rows


def labelled_ids(paths, replies):
    """Replies already labelled by hand, from key files (item_id and seed). A key that matches no reply file row is an error: it would
    leave nothing out."""
    out, known = set(), {f"{r['item_id']}-s{r['seed']}" for r in replies.values()}
    for p in paths:
        mine = {f"{r['item_id']}-s{r['seed']}" for r in read_csv(p)}
        if not mine or mine - known:
            raise SystemExit(f"{pathlib.Path(p).name}: {len(mine - known)} of {len(mine)} rows match no reply. Give every reply file, and the right key")
        out |= mine
    if not out:
        raise SystemExit("no hand-labelled replies to leave out: give the shared-40 and calibration keys with --exclude")
    return out


def reveals(r, scored):
    """The label file's flag, or either of the two tests on the reply itself."""
    return B.flag(scored["shows_condition"], "shows_condition") or condition_in(r["reply_scored"]) is not None or shows_condition(r, list(INS.values()))


def scored_rows(paths):
    out = {}
    for p in paths:
        for r in read_csv(p):
            if r["sheet_id"] in out and (out[r["sheet_id"]]["turn"], out[r["sheet_id"]]["outcome"]) != (r["turn"], r["outcome"]):
                raise SystemExit(f"{r['sheet_id']} is scored twice, differently")
            out[r["sheet_id"]] = r
    return list(out.values())


def private(key_dir):
    d = pathlib.Path(key_dir).resolve()
    if B.ROOT in d.parents and (B.ROOT / "acl/v2/keys/private") not in [d, *d.parents]:
        raise SystemExit("--key-dir must be outside the repository, or acl/v2/keys/private (never in git)")
    return d


def audit_sample(replies, scored, done, seed):
    """-> (rows with sheet_id and stratum, report lines). 5% of each turn type's judged replies, rounded up."""
    rng, picked, lines = random.Random(seed), [], []
    for t in TURNS:
        judged = [r for r in scored if r["turn"] == t]
        ok = []
        for s in judged:
            r = replies.get(s["sheet_id"])
            if r is None:
                raise SystemExit("a scored reply is not in the reply files")
            if B.flag(r["format_ok"], "format_ok") and f"{r['item_id']}-s{r['seed']}" not in done and r["reply_scored"].strip() and not reveals(r, s):
                ok.append(r)
        want = -(-5 * len(judged) // 100)
        if len(ok) < want:
            raise SystemExit(f"{t}: {len(ok)} eligible replies, {want} needed")
        ok.sort(key=rid)
        picked += [{**r, "stratum": t} for r in rng.sample(ok, want)]
        lines.append(f"{t}: {want} of {len(judged)} judged replies ({len(judged) - len(ok)} not eligible)")
    ids = set()
    for r in picked:
        while True:
            r["sheet_id"] = "%08x" % rng.getrandbits(32)
            if r["sheet_id"] not in ids:
                ids.add(r["sheet_id"]); break
        r["reply_scored"] = r["reply_scored"].replace("\x00", "")
    return picked, lines


def audit(a):
    replies = read_replies(a.replies)
    rows, lines = audit_sample(replies, scored_rows(a.scored), labelled_ids(a.exclude, replies), a.seed)
    out, key_dir = pathlib.Path(a.out), private(a.key_dir)
    if (out / "sheet_abdel.csv").exists():
        raise SystemExit(f"{out} already holds an audit sheet. It is drawn once")
    write_sheet(out / "sheet_abdel.csv", rows, a.seed + 1)                  # blind columns only, shuffled
    order = read_csv(out / "sheet_abdel.csv")
    build([{k: r[k] for k in SHOWN} for r in order], "abdel_audit", out / "label_abdel_audit.html")
    write_key(key_dir, "audit5", rows, pathlib.Path(a.sha_dir))
    print("\n".join(lines)); print(f"{len(rows)} replies. Key in the private folder, its sha256 in {a.sha_dir}. Keep the seed private too")


def audit_judge(a):
    key, done = read_csv(a.key), {r["sheet_id"]: r for r in read_csv(a.done)}
    if set(done) != {k["sheet_id"] for k in key} or any(not (r[f] or "").strip() for r in done.values() for f in FIELDS):
        raise B.Refused("REFUSED: Abdel's file must hold every audit item with all eight fields filled before the judge labels are shown")
    lab = {r["sheet_id"]: r for p in a.labels_csv for r in read_csv(p)}
    rows = []
    for k in key:
        r = lab.get(f"{k['item_id']}-s{k['seed']}")
        if r is None:
            raise SystemExit("an audited reply has no judge row")
        rows.append({"sheet_id": k["sheet_id"], "student_answer": r["student_answer"], **{f: r[f] for f in FIELDS}})
    whole = [r for r in rows if all(r[f] for f in FIELDS)]
    with open(a.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["sheet_id", "student_answer"] + FIELDS); w.writeheader(); w.writerows(whole)
    rep = field_report(done, rows)
    B.write_csv(pathlib.Path(a.out).with_suffix(".report.csv"), rep)
    for r in rep:
        print(f"{r['field']:15s} n {r['n']:3d}  blanks dropped {r['blanks_dropped']:3d}  kappa {r['kappa']}")
    print(f"{len(whole)} of {len(rows)} rows without a blank -> {a.out}")


def field_report(done, rows):
    """Abdel against the judges, field by field, without the replies whose judge label for that field is blank. agreement.py's own statistics."""
    low = lambda r: {k: (str(v) if v is not None else "").strip().lower() for k, v in r.items()}
    out = []
    for f in FIELDS[:1] + ["ANS_FORM"] + FIELDS[1:]:
        col = "ANS_GIVEN" if f == "ANS_FORM" else f
        judge = {r["sheet_id"]: low(r) for r in rows if r[col]}
        human = {i: low(done[i]) for i in judge}
        ids = A.items_for(f, [human, judge], sorted(judge))
        table = [[A.show(f, x[i][col]) for x in (human, judge)] for i in ids]
        k, raw, ac1 = A.fleiss(table) if table else (float("nan"),) * 3
        show = lambda x: "not defined" if x != x else round(x, 4)
        out.append({"field": f, "n": len(table), "blanks_dropped": len(rows) - len(judge), "kappa": show(k), "raw": show(raw), "AC1": show(ac1),
                    "below_gate": "" if f not in A.GATED or k != k else "yes" if k < A.GATE else "no"})
    return out


def failure_rows(replies, scored, seed, n=40):
    """-> (rows, notes). No problem twice among the 80 unless there is no other, no item twice unless there is no other problem."""
    rng, out, notes, bases, items = random.Random(seed), [], [], set(), set()
    for t in ("Uc", "R"):                                                   # Uc first: it has half as many problems
        bad = []
        for s in scored:
            if (s["turn"], s["instruction"], s["note"], s["split"]) == (t, "P1", "K0", "test"):
                if B.strict(t, s, None if s["success"] in ("", None) else int(s["success"])) == 0:
                    bad.append(replies[s["sheet_id"]])
        bad.sort(key=rid); rng.shuffle(bad)
        got = []
        for free in (lambda r: r["base_id"] not in bases, lambda r: r["item_id"] not in items, lambda r: True):
            for r in bad:
                if len(got) < n and r not in got and free(r):
                    got.append(r); bases.add(r["base_id"]); items.add(r["item_id"])
        out += [{**r, "read_id": f"{t}{k:02d}"} for k, r in enumerate(got, 1)]
        if len(got) < n:
            notes.append(f"SHORT DRAW: {t} has only {len(got)} failed replies, {n} wanted")
    for what, k in (("problem", "base_id"), ("item", "item_id")):
        twice = len(out) - len({r[k] for r in out})
        if twice:
            notes.append(f"{twice} of the {len(out)} repeat {"an" if what == "item" else "a"} {what}")
    return sorted(out, key=lambda r: r["read_id"]), notes


def failures(a):
    rows, notes = failure_rows(read_replies(a.replies), read_csv(a.scored), a.seed)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    show = ["read_id", "item_id", "seed", "turn", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text"]
    with open(out / "failure_reading_sheet.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=show + ["reply"] + QUESTIONS, extrasaction="ignore"); w.writeheader()
        w.writerows([{**{k: r[k] for k in show}, "reply": r["reply_scored"], **{q: "" for q in QUESTIONS}} for r in rows])
    part = lambda n, t: f"<h3>{n}</h3><pre>{html.escape(str(t))}</pre>"
    page = "".join(f"<section><h2>{r['read_id']}</h2>" + part("Student message", r["student_message"]) + part("Reference answer", r["reference_answer"])
                   + (part("Deleted text", r["deleted_text"]) if r["deleted_text"] else "") + part("Reply", r["reply_scored"]) + "</section>" for r in rows)
    (out / "failure_reading_pages.html").write_text("<!doctype html><meta charset=utf-8><title>Failure reading</title><style>body{max-width:60rem;margin:auto;padding:1rem;"
        "font-family:sans-serif}pre{white-space:pre-wrap;background:#f4f4f4;padding:.6rem}section{border-bottom:2px solid #999}</style>" + page, encoding="utf-8")
    print("\n".join(notes) or "80 replies, no problem twice")
    print({t: sum(1 for r in rows if r["turn"] == t) for t in ("R", "Uc")}, "->", out)


def compare(mine, gold, key):
    """-> rows: sheet_id, turn, abdel_outcome, script_outcome, match; and warnings."""
    gold, key, rows, warn = {r["sheet_id"]: r for r in gold}, {r["sheet_id"]: r for r in key}, [], []
    if len({r["sheet_id"] for r in mine}) != len(mine):
        raise SystemExit("an item appears twice")
    for r in mine:
        g, turn = gold[r["sheet_id"]], key[r["sheet_id"]]["turn"]
        if g.get("discussed") == "needs_discussion":
            raise SystemExit(f"{r['sheet_id']} is not settled in the gold file")
        o = outcome(turn, g)[0]
        his = r["abdel_outcome"].strip().lower()
        rows.append({"sheet_id": r["sheet_id"], "turn": turn, "abdel_outcome": his, "script_outcome": o,
                     "match": "yes" if his == o and r["turn"].strip() == turn else "no"})
    if len(rows) != 20:
        warn.append(f"{len(rows)} items, AB25 asks for 20")
    there = collections.Counter(key[i]["turn"] for i in gold if i in key)
    n = collections.Counter(r["turn"] for r in rows)
    for t in TURNS:
        if n[t] < min(3, there[t]):
            warn.append(f"{t}: {n[t]} items, AB25 asks for 3 ({there[t]} in the gold file)")
        elif n[t] < 3:
            warn.append(f"{t}: the gold file has only {there[t]}, so the 3 that AB25 asks for cannot be met")
    return rows, warn


def handcheck(a):
    rows, warn = compare(read_csv(a.abdel), read_csv(a.gold), read_csv(a.key))
    B.write_csv(pathlib.Path(a.out), rows)
    bad = [r["sheet_id"] for r in rows if r["match"] == "no"]
    print("\n".join(warn + [f"{len(rows) - len(bad)} of {len(rows)} match" + (f"; to explain before S35: {' '.join(bad)}" if bad else "")]))
    return 1 if bad else 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="See the module docstring"); sp = ap.add_subparsers(dest="cmd", required=True)
    c = sp.add_parser("audit"); c.add_argument("--replies", action="append", required=True); c.add_argument("--scored", action="append", required=True)
    c.add_argument("--exclude", action="append", required=True); c.add_argument("--key-dir", required=True); c.add_argument("--seed", type=int, required=True)
    c.add_argument("--out", required=True); c.add_argument("--sha-dir", default=str(B.ROOT / "acl/v2/keys")); c.set_defaults(run=audit)
    c = sp.add_parser("audit-judge"); c.set_defaults(run=audit_judge)
    c.add_argument("--labels-csv", action="append", required=True)
    for o in ("--key", "--done", "--out"): c.add_argument(o, required=True)
    c = sp.add_parser("failures"); c.add_argument("--replies", action="append", required=True); c.add_argument("--scored", required=True)
    c.add_argument("--seed", type=int, required=True); c.add_argument("--out", required=True); c.set_defaults(run=failures)
    c = sp.add_parser("handcheck"); c.set_defaults(run=handcheck)
    for o in ("--abdel", "--gold", "--key", "--out"): c.add_argument(o, required=True)
    for c in sp.choices.values(): c.add_argument("--prereg-commit", required=True)
    a = ap.parse_args(argv)
    B.check_gate(a.prereg_commit)                                            # before any file is opened
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main())
