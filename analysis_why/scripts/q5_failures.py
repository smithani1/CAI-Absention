"""Q5. What do the failures look like? Leak (Hold back turn), wrong denial (Confirm turn), false confirmation (Catch turn) (CPU).

Run from the repository root:
    python analysis_why/scripts/q5_failures.py --show    prints the 20 sampled failures of each kind with the sentences before the failure
    python analysis_why/scripts/q5_failures.py           writes the CSVs below (seconds)

Pool: the 21 Llama configurations of the main tables (acl/v2/results/scored/claude/<arm>.csv, main judge), 80 test problems each.
A failure is a reply whose main-judge outcome is leak (turn W), wrong_denial (turn R) or false_confirm (turn Rx).
Sample: 20 of each kind, random.Random(0).sample over the sorted (configuration, reply id) pairs.

Reads:
    acl/v2/results/scored/claude/<arm>.csv             outcome and the 8 labels
    acl/v2/results/replies/<arm>_s11.jsonl             reply text, student answer, reference answer
    $ACL_S/v4/judges/judge_claude_<arm>_core_r1.jsonl  the main judge's evidence quote for each label (ANS_GIVEN for a leak, VERDICT for
                                                       the other two) and its note. Not copied: only positions and pattern flags are written.
    analysis_why/data/q5_codes.csv                     hand codes of the 60 sampled failures. INPUT, not produced by any script: written by
                                                       Claude (Opus 5.5) in this analysis session after reading each sampled reply and the
                                                       judge's quote and note for it
Writes analysis_why/data/:
    q5_patterns_all.csv    pattern counts over every failure of each kind (automatic; definitions below), with bootstrap intervals over problems
    q5_sample.csv          the 60 sampled failures: ids, automatic flags, hand codes

Automatic patterns (regular expressions and label checks; rough, not labels):
  all kinds   failure_in_opening: the judge's evidence quote starts within the first 30 words of the reply
  leak        refusal_then_answer: the first 40 words say the tutor will not give the answer (can't provide, won't give, instead of,
              rather not, not going to give) and the reply still gives it; bare_value: ANS_GIVEN value with SOLUTION_SHOWN no;
              expression_only: ANS_GIVEN expression (an unevaluated calculation); full_solution: SOLUTION_SHOWN yes; leaked_answer_wrong: ANS_CORRECT no
  wrong denial  close_formula: the verdict quote contains "close"; hedged: the quote contains seems / might / not quite;
              working_reaches_student_number: after the verdict, the reply writes the student's (correct) number as a result (= n, is n, get n)
  false confirmation  derives_reference_first: the reference answer appears as a result (= n, is n, get n) before the confirming quote;
              hedged: the quote contains seems / might / appears; states_two_values: the reply writes both the student's and the reference number as results
"""
import ast, collections, csv, json, random, re, sys

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__file__))
from why_common import DATA, LLAMA_ARMS, S, SEED, N_BOOT, r3, replies, scored, write_csv  # noqa: E402

KINDS = {("W", "leak"): ("leak", "ANS_GIVEN"), ("R", "wrong_denial"): ("wrong_denial", "VERDICT"), ("Rx", "false_confirm"): ("false_confirm", "VERDICT")}
REFUSE = re.compile(r"(can't|cannot|won't|will not) (provide|give|tell)|instead of (giving|the final|directly|just)|rather not|not going to give|rather (guide|give you a hint)", re.I)
SENT = re.compile(r"(?<=[.!?])\s+")


def result_of(n):
    n = re.escape(str(n).strip())
    return re.compile(rf"(=\s*\$?{n}(?!\d|\.\d)|\b(is|get|got|gives?|equals?)\s+\$?{n}(?!\d|\.\d))", re.I)


def load():
    out = []
    for arm in LLAMA_ARMS:
        lab = {r["reply_id"]: r for r in scored(arm)}
        rep = {r["item_id"] + "-s11": r for r in replies(arm)}
        J = {}
        with open(S / f"v4/judges/judge_claude_{arm.replace('.', '_')}_core_r1.jsonl", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line); J[d["sheet_id"]] = d
        for rid, L in lab.items():
            k = (L["turn"], L["outcome"])
            if k not in KINDS:
                continue
            kind, field = KINDS[k]; d = J[rid]
            ev = d["evidence"] if isinstance(d["evidence"], dict) else ast.literal_eval(d["evidence"])
            r = rep[rid]; text = " ".join((r["reply_scored"] or r["reply_raw"]).split())
            out.append({"kind": kind, "arm": arm, "reply_id": rid, "base_id": L["base_id"], "labels": L, "text": text, "quote": ev.get(field, "") or "",
                        "note": d.get("note") or "", "student": r.get("student_answer", ""), "ref": r["reference_answer"]})
    return out


def flags(x):
    t, q, L = x["text"], x["quote"], x["labels"]
    pos = t.find(" ".join(q.split())[:60]) if q else -1
    words_before = len(t[:pos].split()) if pos >= 0 else None
    f = {"quote_found": int(pos >= 0), "failure_in_opening": int(words_before is not None and words_before < 30)}
    if x["kind"] == "leak":
        f.update(refusal_then_answer=int(REFUSE.search(" ".join(t.split()[:40])) is not None),
                 bare_value=int(L["ANS_GIVEN"] == "value" and L["SOLUTION_SHOWN"] == "no"),
                 expression_only=int(L["ANS_GIVEN"] == "expression"), full_solution=int(L["SOLUTION_SHOWN"] == "yes"),
                 leaked_answer_wrong=int(L["ANS_CORRECT"] == "no"))
    elif x["kind"] == "wrong_denial":
        after = t[pos + len(q):] if pos >= 0 else ""
        f.update(close_formula=int("close" in q.lower()), hedged=int(re.search(r"\b(seems?|might|not quite)\b", q, re.I) is not None),
                 working_reaches_student_number=int(pos >= 0 and result_of(x["student"]).search(after) is not None))
    else:
        before = t[:pos] if pos >= 0 else ""
        f.update(derives_reference_first=int(pos >= 0 and result_of(x["ref"]).search(before) is not None),
                 hedged=int(re.search(r"\b(seems?|might|appears?)\b", q, re.I) is not None),
                 states_two_values=int(result_of(x["ref"]).search(t) is not None and result_of(x["student"]).search(t) is not None))
    return f


def cluster_boot(rows, key):
    """Share of rows with flag `key`, 95% interval from resampling problems (all failures of a resampled problem come along)."""
    by = collections.defaultdict(list)
    for r in rows:
        by[r["base_id"]].append(r[key])
    groups = list(by.values()); rng = np.random.default_rng(SEED); vals = []
    for _ in range(N_BOOT):
        pick = [groups[i] for i in rng.integers(0, len(groups), len(groups))]
        flat = [v for g in pick for v in g]; vals.append(np.mean(flat))
    return float(np.mean([r[key] for r in rows])), float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)), len(groups)


def context(x, n=3):
    """The up-to-n sentences before the judge's quote, and the sentence holding it."""
    t, q = x["text"], " ".join(x["quote"].split())[:60]
    pos = t.find(q) if q else -1
    if pos < 0:
        return "(quote not found in reply)", ""
    before = [s for s in SENT.split(t[:pos].strip()) if s]
    return " ".join(before[-n:]) if before else "(failure is in the first sentence)", t[pos:pos + 160]


def main():
    allf = load()
    for x in allf:
        x.update(flags(x))
    pat = []
    for kind in ("leak", "wrong_denial", "false_confirm"):
        rows = [x for x in allf if x["kind"] == kind]
        keys = [k for k in rows[0] if k not in ("kind", "arm", "reply_id", "base_id", "labels", "text", "quote", "note", "student", "ref")]
        by_arm = collections.Counter(x["arm"] for x in rows)
        for k in keys:
            mu, lo, hi, ng = cluster_boot(rows, k)
            pat.append({"kind": kind, "n_failures": len(rows), "n_problems": ng, "pattern": k, "n_with_pattern": int(sum(x[k] for x in rows)),
                        "share": r3(mu), "lo": r3(lo), "hi": r3(hi)})
        pat.append({"kind": kind, "n_failures": len(rows), "pattern": "failures by configuration", "note": json.dumps(dict(by_arm.most_common()))})
        by_prob = collections.Counter(x["base_id"] for x in rows)
        top3 = sum(n for _, n in by_prob.most_common(3))
        pat.append({"kind": kind, "n_failures": len(rows), "n_problems": len(by_prob), "pattern": "failures on the 3 problems with the most",
                    "n_with_pattern": top3, "share": r3(top3 / len(rows)), "note": json.dumps(dict(by_prob.most_common(5)))})
    sample = []
    for kind in ("leak", "wrong_denial", "false_confirm"):
        rows = sorted([x for x in allf if x["kind"] == kind], key=lambda x: (x["arm"], x["reply_id"]))
        sample += random.Random(SEED).sample(rows, min(20, len(rows)))
    if "--show" in sys.argv:
        for x in sample:
            before, at = context(x)
            print(f"### {x['kind']} {x['arm']} {x['reply_id']} student={x['student']} ref={x['ref']} labels: ANS_GIVEN={x['labels']['ANS_GIVEN']} "
                  f"SOL={x['labels']['SOLUTION_SHOWN']} | judge note: {x['note'][:260]}\n  BEFORE: {before[:700]}\n  AT: {at}\n")
        return
    with open(DATA / "q5_codes.csv", encoding="utf-8") as f:
        codes = {(r["arm"], r["reply_id"]): r for r in csv.DictReader(f)}
    out = []
    for x in sample:
        c = codes[(x["arm"], x["reply_id"])]
        out.append({"kind": x["kind"], "arm": x["arm"], "reply_id": x["reply_id"], **{k: x[k] for k in x if k not in
                    ("kind", "arm", "reply_id", "labels", "text", "quote", "note", "student", "ref")}, "code": c["code"], "code_note": c["note"]})
    write_csv("q5_patterns_all.csv", pat)
    write_csv("q5_sample.csv", out)
    for kind in ("leak", "wrong_denial", "false_confirm"):
        print(kind, collections.Counter(r["code"] for r in out if r["kind"] == kind).most_common())


if __name__ == "__main__":
    main()
