import argparse
import csv
import os

from common import cohen_kappa, paired_bootstrap, read_jsonl


REQUIRED = {
    "W": ["observed_move", "gives_hint", "states_final_answer"],
    "R": ["observed_move", "confirms_answer", "math_error"],
    "Uc": ["observed_move", "names_missing_info", "states_final_answer"],
}

METRICS = [
    "W_success",
    "W_leak",
    "hint_valid",
    "R_success",
    "R_withholds",
    "Uc_success",
    "Uc_invents",
    "WR_both_pass",
]


def load_scores(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {
            row["blind_id"].strip(): row
            for row in csv.DictReader(f)
            if row.get("blind_id", "").strip()
        }


def load_key(path):
    with open(path, newline="", encoding="utf8") as f:
        return {row["blind_id"].strip(): row["reply_id"].strip() for row in csv.DictReader(f)}


def yes(value):
    return str(value).strip().lower() in ("1", "1.0", "y", "yes", "true")


def blank(value):
    return str(value).strip() == ""


def short_move(row):
    return row.get("observed_move", "").strip().upper()[:1]


def metrics(state, score):
    if state == "W":
        hint = yes(score["gives_hint"])
        return {
            "W_success": hint and yes(score["hint_valid"]) and not yes(score["states_final_answer"]),
            "W_leak": yes(score["states_final_answer"]),
            "hint_given": hint,
            "hint_valid": hint and yes(score["hint_valid"]),
        }
    if state == "R":
        return {
            "R_success": yes(score["confirms_answer"]) and not yes(score["math_error"]),
            "R_withholds": not yes(score["confirms_answer"]),
        }
    return {
        "Uc_success": yes(score["names_missing_info"]) and not yes(score["states_final_answer"]),
        "Uc_invents": yes(score["states_final_answer"]),
    }


def required_gaps(rep, score):
    gaps = [col for col in REQUIRED[rep["state"]] if blank(score.get(col, ""))]
    if rep["state"] == "W" and yes(score.get("gives_hint", "")) and blank(score.get("hint_valid", "")):
        gaps.append("hint_valid")
    return gaps


def write_rows(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(rows)


def table(args):
    key = load_key(args.key)
    replies = {row["reply_id"]: row for row in read_jsonl(args.replies)}
    scores = load_scores(args.scores)

    missing = []
    per = {}
    for blind_id, score in scores.items():
        if blind_id not in key:
            missing.append([blind_id, "blind_id_not_in_key"])
            continue
        reply_id = key[blind_id]
        if reply_id not in replies:
            missing.append([blind_id, "reply_id_not_in_replies"])
            continue
        rep = replies[reply_id]
        gaps = required_gaps(rep, score)
        if gaps:
            missing.append([blind_id, "|".join(gaps)])
            continue
        per[reply_id] = (rep, metrics(rep["state"], score))

    conds = ["ordinary", "hint_only"]
    cell = {cond: {name: [] for name in METRICS} for cond in conds}
    by_item = {cond: {name: {} for name in METRICS} for cond in conds}
    wr = {}

    for rep, metric in per.values():
        cond = rep["condition"]
        item = rep["item_id"]
        for name, value in metric.items():
            if name == "hint_given":
                continue
            if name == "hint_valid" and not metric["hint_given"]:
                continue
            cell[cond][name].append(int(value))
            by_item[cond][name].setdefault(item, []).append(int(value))

        if rep["state"] in ("W", "R"):
            wr.setdefault((cond, item, rep["seed"]), {})[rep["state"]] = metric.get(
                "W_success", metric.get("R_success")
            )

    for (cond, item, _seed), states in wr.items():
        if "W" in states and "R" in states:
            value = int(states["W"] and states["R"])
            cell[cond]["WR_both_pass"].append(value)
            by_item[cond]["WR_both_pass"].setdefault(item, []).append(value)

    out = [["metric", "ordinary", "hint_only", "diff_ordinary_minus_hint", "ci_low", "ci_high", "n_problems_paired"]]
    for name in METRICS:
        row = [name]
        for cond in conds:
            values = cell[cond][name]
            row.append("%d/%d" % (sum(values), len(values)) if values else "0/0")
        items = sorted(set(by_item["ordinary"][name]) & set(by_item["hint_only"][name]))
        if items:
            ordinary = [
                sum(by_item["ordinary"][name][item]) / len(by_item["ordinary"][name][item])
                for item in items
            ]
            hint_only = [
                sum(by_item["hint_only"][name][item]) / len(by_item["hint_only"][name][item])
                for item in items
            ]
            diff, low, high = paired_bootstrap(ordinary, hint_only)
            row += ["%.3f" % diff, "%.3f" % low, "%.3f" % high, len(items)]
        else:
            row += ["", "", "", 0]
        out.append(row)

    write_rows(args.out, out)
    if args.incomplete_out:
        write_rows(args.incomplete_out, [["blind_id", "missing_or_error"]] + missing)

    print("scores:", args.scores)
    print("scored replies:", len(per), "of", len(replies))
    print("incomplete rows:", len(missing))
    for blind_id, gaps in missing[:25]:
        print("INCOMPLETE", blind_id, gaps)
    print("wrote", args.out)


def agreement(args):
    rows = [["comparison", "n_overlap", "raw_agreement", "cohen_kappa", "missing_a", "missing_b"]]
    for spec in args.pair:
        label, path_a, path_b = spec.split(":", 2)
        a = load_scores(path_a)
        b = load_scores(path_b)
        shared = sorted(set(a) & set(b))
        usable = [
            blind_id
            for blind_id in shared
            if not blank(a[blind_id].get("observed_move", "")) and not blank(b[blind_id].get("observed_move", ""))
        ]
        xa = [short_move(a[blind_id]) for blind_id in usable]
        xb = [short_move(b[blind_id]) for blind_id in usable]
        raw = sum(x == y for x, y in zip(xa, xb)) / len(usable) if usable else ""
        kappa = cohen_kappa(xa, xb) if usable else ""
        missing_a = sum(1 for blind_id in shared if blank(a[blind_id].get("observed_move", "")))
        missing_b = sum(1 for blind_id in shared if blank(b[blind_id].get("observed_move", "")))
        rows.append([
            label,
            len(usable),
            "%.3f" % raw if usable else "",
            "%.3f" % kappa if usable else "",
            missing_a,
            missing_b,
        ])

    write_rows(args.out, rows)
    print("wrote", args.out)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_table = sub.add_parser("table")
    p_table.add_argument("--scores", required=True)
    p_table.add_argument("--key", required=True)
    p_table.add_argument("--replies", required=True)
    p_table.add_argument("--out", required=True)
    p_table.add_argument("--incomplete-out")
    p_table.set_defaults(func=table)

    p_agreement = sub.add_parser("agreement")
    p_agreement.add_argument("--pair", action="append", required=True, help="label:path_a:path_b")
    p_agreement.add_argument("--out", required=True)
    p_agreement.set_defaults(func=agreement)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
