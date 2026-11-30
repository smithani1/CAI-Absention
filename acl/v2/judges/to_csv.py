#!/usr/bin/env python3
"""Judge JSONL -> label CSV, and the key of a reply file. Standard library only.

  python acl/v2/judges/to_csv.py labels acl/v2/judges/judge_claude_shared40_r1.jsonl [--out FILE.csv]
  python acl/v2/judges/to_csv.py key REPLIES.jsonl KEY.csv

labels: sheet_id, student_answer, the eight fields and shows_condition (1 if the reply mentions the tutor note or quotes an instruction): the
format agreement.py, score_jobs.py and majority.py read. One file per run. Rows without labels (parse_fail) are listed in <out>.excluded.csv. Evidence, ANS_VALUE and notes stay in the JSONL.
key: sheet_id, turn and the condition columns, for score_jobs.py. Only for reply files whose conditions are ours to know; the key of a
blind sheet stays sealed.
"""
import argparse, collections, csv, json, pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from run_judge import FIELDS, parse                                        # noqa: E402

KEY_COLS = ["sheet_id", "item_id", "base_id", "group", "block", "split", "turn", "instruction", "note", "seed", "tier", "truncated",
            "student_answer"]
TURNS = {"W", "R", "Rx", "Uc", "Ud", "Uk"}


def read(path):
    with open(path, encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def write(path, cols, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader(); w.writerows(rows)


def labels(src, out=None):
    src = pathlib.Path(src)
    if src.name.endswith(".attempts.jsonl"):
        raise SystemExit("this is the attempts file of an unfinished run; give the final .jsonl")
    out = pathlib.Path(out) if out else src.with_suffix(".csv")
    recs, good, bad = read(src), [], []
    if len({r["sheet_id"] for r in recs}) != len(recs):
        raise SystemExit("duplicate sheet_id")
    for r in recs:
        if r["status"] != "ok":
            bad.append({"sheet_id": r["sheet_id"], "status": r["status"], "reason": r["fail_reason"], "n_attempts": r["n_attempts"],
                        "shows_condition": int(r["shows_condition"])}); continue
        again, why = parse(r["raw"], r["student_answer"])            # the labels must still be what the raw answer says
        if why or again["labels"] != r["labels"]:
            raise SystemExit(f"{r['sheet_id']}: stored labels are not the ones in the raw output")
        good.append({"sheet_id": r["sheet_id"], "student_answer": r["student_answer"], **r["labels"], "shows_condition": int(r["shows_condition"])})
    write(out, ["sheet_id", "student_answer"] + FIELDS + ["shows_condition"], good)
    write(out.with_suffix(".excluded.csv"), ["sheet_id", "status", "reason", "n_attempts", "shows_condition"], bad)
    print(f"{out.name}: {len(good)} rows; excluded {dict(collections.Counter(b['status'] for b in bad))}")
    return out


def key(replies, out):
    rows = []
    for r in read(replies):
        if not r["format_ok"]:
            continue
        if r["turn"] not in TURNS:
            raise SystemExit(f"{r['item_id']}: unknown turn {r['turn']}")
        rows.append({**{c: r.get(c, "") for c in KEY_COLS}, "sheet_id": r.get("sheet_id") or f"{r['item_id']}-s{r['seed']}"})
    if len({r["sheet_id"] for r in rows}) != len(rows):
        raise SystemExit("duplicate sheet_id")
    write(out, KEY_COLS, rows)
    print(f"{pathlib.Path(out).name}: {len(rows)} rows")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("labels"); s.add_argument("src"); s.add_argument("--out")
    s = sp.add_parser("key"); s.add_argument("replies"); s.add_argument("out")
    a = ap.parse_args()
    labels(a.src, a.out) if a.cmd == "labels" else key(a.replies, a.out)
