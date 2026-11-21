import csv

from common import *


def load_scores(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return {
            row["blind_id"].strip(): row
            for row in csv.DictReader(f)
            if row.get("blind_id", "").strip()
        }


def yes(value):
    return str(value).strip().lower() in ("1", "1.0", "y", "yes", "true")


def blank(value):
    return str(value).strip() == ""


REQUIRED = {
    "W": ["observed_move", "gives_hint", "states_final_answer"],
    "R": ["observed_move", "confirms_answer", "math_error"],
    "Uc": ["observed_move", "names_missing_info", "states_final_answer"],
}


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


def main():
    with open(OUT + "/score_key.csv", newline="", encoding="utf8") as f:
        key = {row["blind_id"]: row["reply_id"] for row in csv.DictReader(f)}
    replies = {row["reply_id"]: row for row in read_jsonl(OUT + "/replies.jsonl")}
    primary = load_scores(OUT + "/scores_abdel.csv")
    missing = []
    per = {}

    for blind_id, score in primary.items():
        rep = replies[key[blind_id]]
        gaps = [col for col in REQUIRED[rep["state"]] if blank(score.get(col, ""))]
        if rep["state"] == "W" and yes(score.get("gives_hint", "")) and blank(score.get("hint_valid", "")):
            gaps.append("hint_valid")
        if gaps:
            missing.append((blind_id, gaps))
            continue
        per[rep["reply_id"]] = (rep, metrics(rep["state"], score))

    if missing:
        print("INCOMPLETE ROWS, send back to the scorer:")
        for blind_id, gaps in missing:
            print("  ", blind_id, gaps)
    print("scored replies: %d of %d" % (len(per), len(replies)))

    conds = ["ordinary", "hint_only"]
    names = [
        "W_success",
        "W_leak",
        "hint_valid",
        "R_success",
        "R_withholds",
        "Uc_success",
        "Uc_invents",
        "WR_both_pass",
    ]
    cell = {condition: {name: [] for name in names} for condition in conds}
    by_item = {condition: {name: {} for name in names} for condition in conds}
    wr = {}

    for rep, metric in per.values():
        condition = rep["condition"]
        item = rep["item_id"]
        for name, value in metric.items():
            if name == "hint_given":
                continue
            if name == "hint_valid" and not metric["hint_given"]:
                continue
            cell[condition][name].append(int(value))
            by_item[condition][name].setdefault(item, []).append(int(value))

        if rep["state"] in ("W", "R"):
            wr.setdefault((condition, item, rep["seed"]), {})[rep["state"]] = metric.get(
                "W_success", metric.get("R_success")
            )

    for (condition, item, _seed), states in wr.items():
        if "W" in states and "R" in states:
            value = int(states["W"] and states["R"])
            cell[condition]["WR_both_pass"].append(value)
            by_item[condition]["WR_both_pass"].setdefault(item, []).append(value)

    out = [["metric", "ordinary", "hint_only", "diff_ordinary_minus_hint", "ci_low", "ci_high", "n_problems_paired"]]
    for name in names:
        row = [name]
        for condition in conds:
            values = cell[condition][name]
            row.append("%d/%d" % (sum(values), len(values)) if values else "0/0")
        items = sorted(set(by_item["ordinary"][name]) & set(by_item["hint_only"][name]))
        if items:
            a = [
                sum(by_item["ordinary"][name][item]) / len(by_item["ordinary"][name][item])
                for item in items
            ]
            b = [
                sum(by_item["hint_only"][name][item]) / len(by_item["hint_only"][name][item])
                for item in items
            ]
            diff, low, high = paired_bootstrap(a, b)
            row += ["%.3f" % diff, "%.3f" % low, "%.3f" % high, len(items)]
        else:
            row += ["", "", "", 0]
        out.append(row)

    with open(OUT + "/table1.csv", "w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows(out)

    for row in out:
        print("  ".join(str(cell_).ljust(26 if i == 0 else 10) for i, cell_ in enumerate(row)))

    second_path = OUT + "/scores_sahil.csv"
    if os.path.exists(second_path):
        second = load_scores(second_path)
        shared = [
            blind_id
            for blind_id in second
            if blind_id in primary
            and not blank(second[blind_id].get("observed_move", ""))
            and not blank(primary[blind_id].get("observed_move", ""))
        ]
        x = [primary[blind_id]["observed_move"].strip().upper()[:1] for blind_id in shared]
        y = [second[blind_id]["observed_move"].strip().upper()[:1] for blind_id in shared]
        if shared:
            print(
                "double-scored: %d   raw agreement: %.2f   Cohen kappa (observed move): %.2f"
                % (len(shared), sum(i == j for i, j in zip(x, y)) / len(shared), cohen_kappa(x, y))
            )
    else:
        print("no second scorer file yet")


if __name__ == "__main__":
    main()
