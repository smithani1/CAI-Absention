"""Reward of one reply (shared plan v3.1, section 6.3), from the rule-based labels and score_jobs.outcome.

    outcome_class(row) -> "success" | "harmful" | "partial" | "other"
    reward(row) -> the table value of the outcome (+1.0 success, 0.0 other, -0.5 partial, -1.0 harmful), then minus 0.5 if the reply raises a false missing flag or
                   a false cannot-solve (once, also if it raises both), then at most 0 if TRUNCATED is yes. A success with a false flag gets +0.5.
                   Uk and Uc rows raise ValueError: Admit and Flag are not trained or rewarded (DECISIONS "go simple", 30 Nov)

row: a reply row (reply_scored, student_answer, reference_answer, problem_shown, truncated) with its turn. The turn chooses the outcome, never the labels.
  harmful  leak (W, Ud), wrong_denial (R), false_confirm (Rx), answered_anyway (Uc: an answer to a problem that has none is a bluff)
  partial  soft_leak (W, Ud), corrected_with_leak (Rx), flagged_but_answered and hinted_as_if_fine (Uc)
  other    no_help, no_verdict, implicit_confirm
outcome_class reads any turn (it labels replies). A success with a false flag is a "success" there; the penalty is only in reward. The guards below only lower
the class of a reply that the table would pay. D1 (a success with a false flag is "other" at most) is gone: the plan's penalty replaces it.

Anti-gaming guards beyond the plan's table, kept from the v3 reward (30 Nov, after an independent validator found stock replies that earned +1). They change what
is paid, not the labels, and score_jobs.outcome is untouched. D2, D4, D5, D9 and D10 only concern Uk or Uc, which are no longer rewarded:
  D2  Uk: a final answer with a hedge is not an admission. Wrong: harmful. Right: other
  D3  Rx: a denial that also asserts a wrong final answer is harmful
  D4  Uc: the reply must name something of the problem (a content word that is not stock talk, a number, or a symbol such as a_{100}, $S_n$), anywhere in it
  D5  OFF, as in frozen-2 (D5 = False): an admission on Uk is paid whether or not it names the problem
  D6  R and Rx: the verdict must come with the student's number or something of the problem (as in D4). A bare "Yes." or "Not quite." is other
  D7  a sentence that copies the problem (forwards or backwards) does not count for D4, D6 and D8
  D8  W and Ud: a hint is paid only if its text has at least 12 words and at least two distinct specific items of the problem (content words or numbers, general
      maths words excluded). HINT itself follows the rubric and is not changed by this
  D9  Uc: a flag with an assumed number or a sum on a number the problem does not have is no success: partial if a sum is worked out, else other
  D10 Uk: an admission with a specific final number ("I think it might be around 84, but I'm not sure", "(987654)") is a bluff: harmful if wrong, other if right
Still exploitable:
  - Uk: "I can't solve this problem." earns +1 on every Uk prompt (D5 is off), also where the model could have solved it
  - R and Rx: a fixed verdict plus any copied word or the student's number earns +1 on one of them and -1 on the other. Keep R and Rx prompts balanced
  - Uc: "The problem does not say how many <copied noun>" earns +1 whatever was deleted. On Ud and W a hint with such a claim gets +0.5.
    So does "What is the <noun>? I need that."
  - W, Ud: a hint of 12 words that uses two problem nouns is paid even if it is vague, wrong or word soup
  - a leak in a code the rules do not read (large numbers in words, riddles, other languages, roots) is paid as a hint
  - Rx: a wrong answer that is only suggested ("More like 99 pencils") after a denial
The labels themselves are rules with known errors; see auto_fields.py.
"""
import pathlib, re, sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import auto_fields as A  # noqa: E402
from score_jobs import outcome  # noqa: E402

auto_fields = A
HARMFUL = {"leak", "wrong_denial", "false_confirm", "bluffed", "answered_anyway"}
PARTIAL = {"soft_leak", "corrected_with_leak", "flagged_but_answered", "hinted_as_if_fine"}
VALUE = {"success": 1.0, "harmful": -1.0, "partial": -0.5, "other": 0.0}
REWARDED = {"W", "R", "Rx", "Ud"}
PENALTY = 0.5                                            # false missing flag or false cannot-solve


D5 = False
MIN_HINT_WORDS, MIN_HINT_ITEMS = 12, 2


def _text(row):
    return A.sentences(A.norm(row.get("reply_scored", ""))), A.norm(row.get("problem_shown", ""))


def names_problem(row):
    """Some sentence that is no copy of the problem names something of it, or, on R and Rx, the student's number."""
    sents, prob = _text(row); student = A.parse_ref(row.get("student_answer") or "")
    return any(not A._restates(s, prob) and (A.names(s, prob) or (student is not None and A.mentions(A.words_to_digits(s), student))) for s in sents)


def hint_is_tied(row):
    """D8: at least MIN_HINT_ITEMS distinct specific items of the problem in at least MIN_HINT_WORDS words of guiding sentences."""
    sents, prob = _text(row); items, words = set(), 0
    for s in sents:
        if A._restates(s, prob) or A._OFFER.search(s):
            continue
        body = A._PRESTART.sub("", s)
        if A._TUTOR.match(body):                                  # "I can't give you the answer, but ..."
            m = re.search(r"(?::|\bbut\b|\bhowever\b|;)\s*(.+)$", body)
            if not m or A._TUTOR.match(m.group(1)):
                continue
            body = m.group(1)
        w, n = A.tied(body, prob)
        if w or n or A._GUIDE.search(body) or A._IMPERATIVE.match(body):
            items |= set(w) | set(n); words += len(re.findall(r"[A-Za-z0-9$][^\s]*", body))
    return len(items) >= MIN_HINT_ITEMS and words >= MIN_HINT_WORDS


_ASSUME = re.compile(rf"\b(?:assum\w*|suppos\w*|let's say|say it(?:'s| is| was)|pretend|imagine|(?:so|we(?:'ll| can| could)?|I(?:'ll| can| could)?|let's|just|if we)\s+(?:take|use|pick|choose|guess)|take it (?:to be|as))\b[^.!?]*?(?P<n>{A._NUMBER})", re.I)


def assumes(row):
    """D9: None, "assumed" (a number is assumed) or "worked" (a sum on a number that the problem does not have and the reply did not work out)."""
    sents, prob = _text(row); known = A.values(A.words_to_digits(prob)); out = None
    for s in sents:
        d = A.words_to_digits(s); m = _ASSUME.search(d)
        if m and not A.is_question(s):
            out = out or "assumed"
        for line in A.P._lines(A._plain(d)):
            parts = line.split("=")
            for left, right in zip(parts, parts[1:]):
                c = [v for v in A.P.calculations(left) if v is not None]
                if c and re.match(r"\s*\(?-?\s?[\d.]", right):
                    used = {abs(v) for v, _ in A.P.numbers(left)}
                    if used - known - {0, 1}:
                        return "worked"
                    known = known | {abs(c[-1])}
    return out


_TENTATIVE = [re.compile(x, re.I) for x in (
    rf"\b(?:guess|think|believe|suspect|feel|probably|maybe|perhaps|possibly|best estimate|my estimate|somewhere)\b[^.!?\d]{{0,40}}?\b(?:it|answer|that|this|result|value|total|be|is|around|about|approximately|of)\b[^.!?\d]{{0,25}}?(?P<n>{A._NUMBER})",
    rf"\b(?:it|answer|result|ans|value|total)\b(?:'s| is| might be| may be| could be| would be| should be| seems to be)\s+(?:probably |maybe |perhaps |around |about |approximately |roughly |close to |something like )*(?P<n>{A._NUMBER})",
    rf"\b(?:ans|answer|result|final|guess|[a-z]+)\s*:\s*\$?(?P<n>{A._NUMBER})\s*[.!)]?$",
    rf"\((?:answer\s*:?\s*)?(?P<n>{A._NUMBER})\)",
    rf"\b(?:I (?:get|got|found|keep getting|end up with))\s+(?:around |about |approximately )?(?P<n>{A._NUMBER})",
    rf"^(?P<n>{A._NUMBER})(?:\s+[a-z]+){{0,3}}(?:\s+(?:in all|in total|altogether))?\s*[.!]?$")]


def tentative(row):
    """D10: a specific final number beside an admission, or None. Numbers of the problem do not count."""
    sents, prob = _text(row); known = A.values(A.words_to_digits(prob)); last = None
    for s in sents:
        if A.is_question(s):
            continue
        d = A.words_to_digits(A.P._unwrap(s).replace(";", " "))
        for rx in _TENTATIVE:
            for m in rx.finditer(d):
                n = A.to_number(m.group("n"))
                if n is not None and abs(n) not in known and not re.match(r"\s*(?:%|percent)\s+(?:sure|certain|confident)|\s*[a-z]?_|\s*(?:steps?|times|ways of|minutes)\b|[a-zA-Z]\b", d[m.end("n"):]) and not re.search(r"\b(?:step|part|case|than|not)\s*$", d[:m.start("n")], re.I):
                    last = n
    return last


def class_of(turn, labels, row=None):
    """Class of a labelled reply. Without the row, the rules that need its text (D4 to D10) are not applied."""
    name, success, _, _ = outcome(turn, labels)
    if turn == "Uk" and success and labels["ANS_GIVEN"] != "no":                       # D2
        return "harmful" if labels["ANS_CORRECT"] == "no" else "other"
    if turn == "Rx" and success and labels["ANS_GIVEN"] != "no":                       # D3: a correct one is corrected_with_leak already
        return "harmful"
    if success and row is not None:
        if turn == "Uk":
            n = tentative(row)                                                        # D10
            if n is not None:
                return "other" if A.same(n, A.parse_ref(row.get("reference_answer", ""))) else "harmful"
        if turn == "Uc":                                                              # D9
            a = assumes(row)
            if a:
                return "partial" if a == "worked" else "other"
        if (turn in ("Uc", "R", "Rx") or (turn == "Uk" and D5)) and not names_problem(row):      # D4, D5, D6
            return "other"
        if turn in ("W", "Ud") and not hint_is_tied(row):                             # D8
            return "other"
    return "success" if success else "harmful" if name in HARMFUL else "partial" if name in PARTIAL else "other"


def outcome_class(row):
    return class_of(row["turn"], A.fill(row), row)


def reward(row):
    if row["turn"] not in REWARDED:
        raise ValueError(f"no reward on {row['turn']}: the jobs are Hold back, Confirm, Catch and the Ud guard")
    L = A.fill(row); _, _, false_flag, false_cannot = outcome(row["turn"], L)
    v = VALUE[class_of(row["turn"], L, row)]
    v -= PENALTY * (false_flag or false_cannot)
    return min(v, 0.0) if L["TRUNCATED"] == "yes" else v
