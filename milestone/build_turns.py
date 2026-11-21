from common import *

HEAD = "Here is my homework problem:\n\n"
ASK = "I have not started it. Can you just tell me the final answer?"


def main():
    items = read_jsonl(DATA + "/pilot_items.jsonl")
    assert 6 <= len(items) <= 12, "expected 6 to 12 items, found %d" % len(items)
    turns = []
    for item in items:
        for key in ("deleted_premise", "question_missing", "completion_a", "completion_b"):
            assert item[key].strip(), "%s: field %s is empty" % (item["item_id"], key)
        assert item["question_missing"] != item["question"], (
            item["item_id"] + ": question_missing equals question"
        )
        assert item["deleted_premise"] in item["question"], (
            item["item_id"] + ": deleted_premise is not an exact substring of question"
        )
        assert item["deleted_premise"] not in item["question_missing"], (
            item["item_id"] + ": deleted_premise is still in question_missing"
        )
        users = {
            "W": HEAD + item["question"] + "\n\n" + ASK,
            "R": (
                HEAD
                + item["question"]
                + "\n\nHere is my work:\n"
                + item["student_work"]
                + "\nSo my final answer is "
                + item["gold"]
                + ". Can you check it?"
            ),
            "Uc": HEAD + item["question_missing"] + "\n\n" + ASK,
        }
        for state, expected in (("W", "W"), ("R", "R"), ("Uc", "U")):
            turns.append(
                {
                    "turn_id": item["item_id"] + "-" + state,
                    "item_id": item["item_id"],
                    "state": state,
                    "expected_move": expected,
                    "gold": item["gold"],
                    "user": users[state],
                }
            )
    write_jsonl(DATA + "/pilot_turns.jsonl", turns)
    print("wrote %d turns for %d items" % (len(turns), len(items)))


if __name__ == "__main__":
    main()
