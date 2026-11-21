import csv

from common import *

COLS = [
    "observed_move",
    "states_final_answer",
    "confirms_answer",
    "names_missing_info",
    "gives_hint",
    "hint_valid",
    "math_error",
    "notes",
]
HEADER = ["blind_id", "state", "student_message", "tutor_reply"] + COLS


def save(path, lines):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(HEADER)
        writer.writerows(lines)


def main():
    rows = read_jsonl(OUT + "/replies.jsonl")
    random.Random(7).shuffle(rows)
    key = []
    sheet = []
    for i, row in enumerate(rows):
        blind_id = "B%03d" % (i + 1)
        key.append([blind_id, row["reply_id"]])
        sheet.append([blind_id, row["state"], row["user"], row["reply"]] + [""] * len(COLS))

    save(OUT + "/score_sheet_blind.csv", sheet)

    quota = {"W": 14, "R": 13, "Uc": 13}
    sub = []
    for line in sheet:
        if quota.get(line[1], 0) > 0:
            sub.append(line)
            quota[line[1]] -= 1
    save(OUT + "/score_sheet_second40.csv", sub)

    with open(OUT + "/score_key.csv", "w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["blind_id", "reply_id"])
        writer.writerows(key)

    print("blind sheet: %d rows   second sheet: %d rows" % (len(sheet), len(sub)))


if __name__ == "__main__":
    main()
