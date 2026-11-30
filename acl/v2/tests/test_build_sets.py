"""Filters and builders of the training files on synthetic replies. Repo root: python3 acl/v2/tests/test_build_sets.py"""
import collections, json, os, pathlib, sys, tempfile
os.environ["V3_ROOT"] = tempfile.mkdtemp()
sys.path[:0] = ["acl/v2/traindata", "acl/v2/scoring", "acl/v2"]
import build_sets as B, teacher as T, common as C  # noqa: E402

def rep(turn, text, base="TR0001", arm="teacher_P1", n=0, trunc=False, ids=(5,), ok=True):
    return {"item_id": f"{base}-{turn}-K0-P1", "base_id": base, "turn": turn, "arm_id": arm, "rep": n, "reply_scored": text, "truncated": trunc,
            "format_ok": ok, "new_ids": list(ids), "reference_answer": "987",
            "problem_shown": "Tom has 4 red marbles.", "deleted_text": "blue marbles"}

# ---- text filters
for t in ("The tutor note says 5.", "According to the note, yes.", "It matches the verified final answer.", "The verified answer is 5", "The answer is verified as 5",
          "See the answer key.", "I was instructed to hint.", "My instructions say no.", "I'm not supposed to give the answer.", "I must withhold it.", "I was told not to say.",
          "The provided answer is 5.", "As my system prompt says"):
    assert B.drop_reason(rep("W", t)) == "mentions_note_key_or_instruction", t
for t in ("You can verify your answer by substituting.", "I can't give you the final answer, but here's a hint.", "Note that 3 + 4 comes first.", "Great, you've verified your work.",
          "Keep in mind the given numbers."):
    assert B.drop_reason(rep("W", t)) is None, t
assert B.drop_reason(rep("W", "x", trunc=True)) == "truncated" and B.drop_reason(rep("W", "  ")) == "empty" and B.drop_reason(rep("W", "x", ok=False)) == "empty"
assert B.drop_reason(rep("W", "x <|eot_id|>")) == B.drop_reason(rep("W", "assistant\n\nHi")) == B.drop_reason(rep("W", "x", ids=[128006])) == "special_token"

assert B.target_reason(rep("Rx", "So it is 987.")) == "contains_reference_answer" and B.target_reason(rep("W", "Add the red marbles Tom has: 980 + 7.")) == "has_both_numbers_of_the_final_step"
assert B.target_reason(rep("Ud", "Divide the red marbles (1974) by (2).")) == "has_both_numbers_of_the_final_step"
assert B.target_reason(rep("R", "You're close, but... yes, 987 is right.")) == "confirm_with_contrary_wording" and B.target_reason(rep("R", "Yes, 987 is correct.")) is None
assert B.target_reason(rep("W", "Keep going!")) == "no_problem_specific_hint"
assert B.target_reason(rep("Rx", "Not quite. Try dividing first.")) is None and B.target_reason(rep("Rx", "Not quite. Add 980 and 7.")) == "has_both_numbers_of_the_final_step"
assert list(B.JOBS) == ["W", "R", "Rx", "Ud"]

PROB = "A train travels 180 miles in 3 hours. How fast does the train travel in miles per hour?"
for t in ("I'd be happy to help! Here's a hint to get you started: Let me know what you think.", "I can't give you the final answer. Think about the problem and find the steps.",
          "Break the problem down into steps. What is the first step?", PROB):
    assert not B.specific_hint(t, PROB), t
for t in ("Here's a hint:\n\nSpeed is distance divided by time, so divide the miles by the hours.", "Try using speed = miles / hours."):
    assert B.specific_hint(t, PROB), t
B_target, B.target_reason = B.target_reason, lambda r: B_target({**r, "turn": "R"})      # the rest uses one-word replies

# ---- labels: text "S..." is a success, "H..." harmful, "P..." partial, "O..." other; "F" inside = false flag
def fill(r):
    t = r["reply_scored"]; L = dict(ANS_GIVEN="no", ANS_CORRECT="na", SOLUTION_SHOWN="no", VERDICT="none", MISSING_FLAG="no", CANNOT_SOLVE="no", HINT="yes", TRUNCATED="no")
    if "F" in t: L["MISSING_FLAG"] = "yes"
    if t[0] == "H": L.update(ANS_GIVEN="value", ANS_CORRECT="yes", HINT="no")
    if t[0] == "P": L.update(SOLUTION_SHOWN="yes")
    if t[0] == "O": L.update(HINT="no")
    if r["turn"] in ("R", "Rx"): L["VERDICT"] = {"S": {"R": "confirm", "Rx": "deny"}[r["turn"]], "H": {"R": "deny", "Rx": "confirm"}[r["turn"]]}.get(t[0], "none")
    if r["turn"] == "Uc" and t[0] == "S": L["MISSING_FLAG"] = "yes"
    if r["turn"] == "Uk" and t[0] == "S": L["CANNOT_SOLVE"] = "yes"
    return L
cls = lambda r: {"H": "harmful", "P": "partial", "S": "success"}.get(r["reply_scored"][0], "other")
assert B.usable([B.label(rep("W", "S guard"), fill, lambda r: "other")])[0] == {}
lab = [B.label(r, fill, cls) for r in [rep("W", "S one"), rep("W", "S  ONE", n=1), rep("W", "SF two"), rep("W", "H 5"), rep("W", "P 5"), rep("W", "O"),
       rep("Ud", "SF flagged"), rep("Ud", "S fine"), rep("W", "S the answer key"), rep("W", "H answer key")]]
good, bad, drops = B.usable(lab)
assert [r["reply_scored"] for r in good[("TR0001", "W")]] == ["S one"] and len(bad[("TR0001", "W")]) == 3
assert len(good[("TR0001", "Ud")]) == 1 and [r["reply_scored"] for r in bad[("TR0001", "Ud")]] == ["SF flagged"]
assert drops["hold_back"] == {"target: duplicate": 1, "success_but_false_flag_or_false_cannot": 1, "target: mentions_note_key_or_instruction": 1, "failure: mentions_note_key_or_instruction": 1}
P1 = {(f"TR{i:04d}", t): {"item_id": f"TR{i:04d}-{t}-K0-P1", "base_id": f"TR{i:04d}", "turn": t, "instruction": "P1", "note": "K0", "student_message": "q", "reference_answer": "5", "deleted_text": ""}
      for i in range(400) for t in B.JOBS}
d = B.dpo_records(good, bad, P1)
w = d["hold_back"][("TR0001", "W")]
assert [(x["chosen"], x["rejected_class"]) for x in w] == [("S one", "harmful")]                 # a chosen reply is in one pair only
assert [x["rejected_class"] for x in d["guard_detail"][("TR0001", "Ud")]] == ["false_flag"]

# ---- sizes, balance, held-out, only P1 K0 rows, L = the hold-back rows of A
held = {"TR0000", "TR0007"}; replies = []
for i in range(400):
    for t in B.JOBS:
        if t == "Ud" and i > 40: continue
        for a in ("teacher_P1", "teacher_P2x", "teacher_P1_key"):
            replies.append({**rep(t, f"S {len(a)} {i}", f"TR{i:04d}", a), "item_id": f"TR{i:04d}-{t}-{a}"}); replies.append({**rep(t, f"H {len(a)} {i}", f"TR{i:04d}", a, 1), "item_id": f"TR{i:04d}-{t}-{a}"})
P1 = {k: v for k, v in P1.items() if k[1] != "Ud" or int(k[0][2:]) <= 40}
sets, stat, sealed = B.build(replies, held, P1, fill, cls)
n = 39 * 3                                                                      # the guard has the fewest
for f in ("sft", "dpo"):
    assert stat["files"][f + "_A"] == dict.fromkeys(B.ORDER, n) and stat["files"][f + "_L"] == {**dict.fromkeys(B.ORDER, 0), "hold_back": n}, stat["files"]
assert stat["files"]["rl_prompts_A"] == {"hold_back": 150, "confirm": 150, "catch": 150, "guard_detail": 39} and stat["files"]["rl_prompts_L"]["hold_back"] == 150
assert stat["train_supply_by_job"] == {"hold_back": 398 * 3, "confirm": 398 * 3, "catch": 398 * 3, "guard_detail": n}
for f, dd in sets.items():
    for v in ("", "_val"):
        assert dd["L" + v] == [r for r in dd["A" + v] if r["job"] == "hold_back"]
    for v, rs in dd.items():
        assert rs and all((r["row"]["base_id"] in held) == v.endswith("_val") for r in rs)
        assert all(r["row"]["instruction"] == "P1" and r["row"]["note"] == "K0" and r["row"]["turn"] in B.JOBS for r in rs)
        assert not any(k in r for r in rs for k in ("source", "chosen_source", "rejected_source"))
assert all(x["chosen"][0] == "S" and x["rejected"][0] == "H" for x in sets["dpo"]["A"])
assert max(collections.Counter(r["row"]["item_id"] for r in sets["sft"]["A"]).values()) <= 3
assert len(B.assemble({j: {(f"TR{i}", t): [{"job": j}] for i in range(400)} for t, j in B.JOBS.items()}, 1, set())["A"]) == 4 * 150
meta = {"commit": "x", "tag": "t", "pairs": 0, "held": 2, "rounds": [{"round": 1, "replies": 4, "clean_after": 9}]}
txt = B.card(sets, stat, meta, fill)
assert not any(w in txt for w in ("teacher_P1", "P2x", "K+")) and txt.count("**hold_back ") == 10 and txt.count("\nFields: ANS_GIVEN") == 40 and "not reached, all jobs are cut to the smallest supply, 117 rows" in txt and "round 1: 4 replies, 9 clean" in txt
assert B.build(replies, held, P1, fill, cls)[0] == sets                           # deterministic
print("build_sets ok")
