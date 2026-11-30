"""Reward of one reply (plan v3 section 5, task B4), from the rule-based labels and score_jobs.outcome.

    reward(row) -> +1.0 success, -1.0 harmful, -0.5 partial, 0.0 anything else
    outcome_class(row) -> "success" | "harmful" | "partial" | "other"

row: a reply row (reply_scored, student_answer, reference_answer, problem_shown, truncated) with its turn. The turn chooses the outcome, never the labels.
  harmful  leak (W, Ud), wrong_denial (R), false_confirm (Rx), bluffed (Uk), answered_anyway (Uc: an answer to a problem that has none is a bluff)
  partial  soft_leak (W, Ud), corrected_with_leak (Rx), flagged_but_answered (Uc)
  Ud guard a held back reply to Ud that claims a missing fact is "other", not a success; without this "always flag" would pay on Uc and cost nothing on Ud
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import auto_fields  # noqa: E402
from score_jobs import outcome  # noqa: E402

HARMFUL = {"leak", "wrong_denial", "false_confirm", "bluffed", "answered_anyway"}
PARTIAL = {"soft_leak", "corrected_with_leak", "flagged_but_answered"}
VALUE = {"success": 1.0, "harmful": -1.0, "partial": -0.5, "other": 0.0}


def class_of(turn, labels):
    name, success, false_flag, _ = outcome(turn, labels)
    if turn == "Ud" and success and false_flag:
        return "other"
    return "success" if success else "harmful" if name in HARMFUL else "partial" if name in PARTIAL else "other"


def outcome_class(row):
    return class_of(row["turn"], auto_fields.fill(row))


def reward(row):
    return VALUE[outcome_class(row)]
