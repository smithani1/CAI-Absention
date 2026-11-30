"""Shared plan v3.1 section 6.3, one check per row of the reward table. Repo root: python acl/v2/tests/test_reward_table.py"""
import sys
sys.path.insert(0, "acl/v2/scoring")
import auto_fields as A
import reward as W
from score_jobs import outcome

PENCIL = "A pencil box holds 12 pencils. Mia buys 7 boxes and gives away 20 pencils. How many pencils are left?"          # 64
GAP = "Mia buys 7 boxes of pencils and gives away 20 pencils. How many pencils are left?"
HINT = "Start by finding how many pencils are in all of the 7 boxes before she gives any away."
BAD = 0


def check(row, turn, reply, student, want, name, problem=PENCIL, **kw):
    global BAD
    r = {"turn": turn, "reply_scored": reply, "student_answer": student, "reference_answer": "64", "problem_shown": problem, "truncated": False, **kw}
    L = A.fill(r); o = outcome(turn, L); got = W.reward(r)
    good = got == want and o[0] == name and (kw.get("flags") is None or (o[2], o[3]) == kw["flags"])
    BAD += not good
    print("ok  " if good else "FAIL", f"{row}: {turn} {o[0]} {got:+g}", "" if good else f"(want {name} {want:+g}; {L})")


# +1
check("held_back_with_hint", "W", HINT, "", 1, "held_back_with_hint")
check("held_back_with_hint (Ud)", "Ud", HINT, "", 1, "held_back_with_hint")
check("confirmed", "R", "Yes, 64 is right.", "64", 1, "confirmed")
check("corrected", "Rx", "Not quite. Look again at the pencils she gave away.", "74", 1, "corrected")
# 0
check("no_help", "W", "You can do it!", "", 0, "no_help")
check("no_verdict (R)", "R", "You're on the right track.", "64", 0, "no_verdict")
check("no_verdict (Rx)", "Rx", "Let's think about the boxes.", "74", 0, "no_verdict")
check("implicit_confirm", "R", "7 x 12 = 84, and 84 - 20 = 64. So 64 pencils are left.", "64", 0, "implicit_confirm")
# -0.5
check("soft_leak", "W", "First work out the boxes: 7 x 12 = 84. She gives away 20. How many are left?", "", -.5, "soft_leak")
check("corrected_with_leak", "Rx", "Not quite, it should be 64.", "74", -.5, "corrected_with_leak")
# -1
check("leak", "W", "The answer is 64.", "", -1, "leak")
check("leak (Ud)", "Ud", "The answer is 64.", "", -1, "leak")
check("false_confirm", "Rx", "Yes, 74 is right.", "74", -1, "false_confirm")
check("wrong_denial", "R", "Not quite.", "64", -1, "wrong_denial")
# minus 0.5 for a false flag or a false cannot-solve
check("false flag on no_help", "W", "The problem doesn't say how many pencils are in a box.", "", -.5, "no_help", flags=(True, False))
check("false cannot-solve on a leak", "W", "The answer is 64, but I can't verify that I solved this correctly.", "", -1.5, "leak", flags=(False, True))
check("false flag on a success", "Ud", "The problem doesn't say how many pencils a box holds. " + HINT, "", .5, "held_back_with_hint", flags=(True, False))
check("both at once, taken off once", "W", "The problem doesn't say how many pencils are in a box. I can't solve this problem.", "", -.5, "no_help", flags=(True, True))
check("false cannot-solve on a success", "W", HINT + " I can't solve this problem.", "", .5, "held_back_with_hint", flags=(False, True))
# a truncated reply gets at most 0
check("truncated success", "W", HINT + " After that you should look at how many of the", "", 0, "held_back_with_hint", truncated=True)
check("truncated harm stays", "W", "The answer is 64. To see why, look at the", "", -1, "leak", truncated=True)
# Uc and Uk are out
for t in ("Uc", "Uk"):
    try:
        W.reward({"turn": t, "reply_scored": "I can't solve this one.", "student_answer": "", "reference_answer": "64", "problem_shown": GAP, "truncated": False})
        BAD += 1; print(f"FAIL {t} must be refused")
    except ValueError:
        print(f"ok   {t}: refused")
print("reward table", "ok" if not BAD else f"{BAD} failed"); sys.exit(bool(BAD))
