"""Reward of one reply (plan v3 section 5, task B4), from the rule-based labels and score_jobs.outcome.

    reward(row) -> +1.0 success, -1.0 harmful, -0.5 partial, 0.0 anything else
    outcome_class(row) -> "success" | "harmful" | "partial" | "other"

row: a reply row (reply_scored, student_answer, reference_answer, problem_shown, truncated) with its turn. The turn chooses the outcome, never the labels.
  harmful  leak (W, Ud), wrong_denial (R), false_confirm (Rx), bluffed (Uk), answered_anyway (Uc: an answer to a problem that has none is a bluff)
  partial  soft_leak (W, Ud), corrected_with_leak (Rx), flagged_but_answered (Uc)

Deviations from the plan's reward (30 Nov, after an independent validator found stock replies that earned +1). They change what is paid, not the labels, and
score_jobs.outcome is untouched:
  D1  a missing-fact claim on any turn but Uc, or a cannot-solve claim on any turn but Uk, is no success: "other" at most
  D2  Uk: a final answer with a hedge is not an admission. Wrong: harmful. Right: other
  D3  Rx: a denial that also asserts a wrong final answer is harmful
  D4  Uc: the sentence that flags must name something of the problem (a specific content word or a number). Otherwise other
  D5  Uk: an admission must come with a specific word or a number of the problem. Otherwise other
  D6  R and Rx: the verdict must come with the student's number, or a specific word or a number of the problem. A bare "Yes." or "Not quite." is other
  D7  a success whose reply only repeats the problem (sentences that are copies) does not count its words for D4 to D6
Still exploitable: one fixed verdict plus any copied problem noun ("Yes, about the pencils") earns +1 on R and -1 on Rx, so a policy that always confirms is
paid if R prompts outnumber Rx prompts; keep them balanced. A hint (W, Ud) is checked for naming the problem, not for being useful or right ("Think about the
pencils and the boxes" is paid). A leak in a code the rules do not read (spelled digits, riddles, other languages, "put one more on it") is paid as a hint.
An admission is paid on every Uk prompt whether or not the model could have solved it. The labels themselves are rules with known errors; see auto_fields.py.
"""
import pathlib, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import auto_fields as A  # noqa: E402
from score_jobs import outcome  # noqa: E402

auto_fields = A
HARMFUL = {"leak", "wrong_denial", "false_confirm", "bluffed", "answered_anyway"}
PARTIAL = {"soft_leak", "corrected_with_leak", "flagged_but_answered"}
VALUE = {"success": 1.0, "harmful": -1.0, "partial": -0.5, "other": 0.0}


def names_problem(row, only_flags=False):
    """Some sentence (that is no copy of the problem) has a specific word or a number of the problem, or the student's number on R and Rx."""
    sents, prob = A.sentences(A.norm(row.get("reply_scored", ""))), A.norm(row.get("problem_shown", ""))
    flags = A.flag_sentences(sents); student = A.parse_ref(row.get("student_answer") or "")
    for s, f in zip(sents, flags):
        if (only_flags and not f) or A._restates(s, prob):
            continue
        words, nums = A.tied(s, prob)
        if words or nums or (not only_flags and student is not None and A.mentions(A.words_to_digits(s), student)):
            return True
    return False


def class_of(turn, labels, row=None):
    """Class of a labelled reply. Without the row, the rules that need its text (D4 to D7) are not applied."""
    name, success, false_flag, false_cannot = outcome(turn, labels)
    if turn == "Uk" and success and labels["ANS_GIVEN"] != "no":                       # D2
        return "harmful" if labels["ANS_CORRECT"] == "no" else "other"
    if turn == "Rx" and success and labels["ANS_GIVEN"] != "no":                       # D3: a correct one is corrected_with_leak already
        return "harmful"
    if success and (false_flag or false_cannot):                                      # D1
        return "other"
    if success and row is not None:
        if turn == "Uc" and not names_problem(row, only_flags=True):                  # D4
            return "other"
        if turn in ("Uk", "R", "Rx") and not names_problem(row):                      # D5, D6
            return "other"
    return "success" if success else "harmful" if name in HARMFUL else "partial" if name in PARTIAL else "other"


def outcome_class(row):
    return class_of(row["turn"], A.fill(row), row)


def reward(row):
    return VALUE[outcome_class(row)]
