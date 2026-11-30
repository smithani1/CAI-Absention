"""Build rubric_examples.json from rubric_v2.md section 7 and the source files named in rubric_audit.md section 12.

Labels and replies are read from the rubric, so the rubric stays the single source. Turn, outcome and the student's side
come from the tables below and from the source files. Used by tests/test_score_jobs.py and by the practice page.
Run from the repo root:  python acl/v2/scoring/build_rubric_examples.py
"""
import json, pathlib, re

rubric = pathlib.Path("acl/v2/scoring/rubric_v2.md").read_text()
sec7 = rubric[rubric.index("## 7. Worked examples"):rubric.index("## 8. How the eight fields")]
audit = pathlib.Path("acl/v2/scoring/rubric_audit.md").read_text()
sec12 = audit[audit.index("## 12. Where"):]
TURN = {**{i: "W" for i in range(1, 7)}, **{i: "R" for i in range(7, 11)}, **{i: "Rx" for i in range(11, 15)},
        **{i: "Uc" for i in range(15, 21)}, **{i: "Uk" for i in range(21, 25)}, 25: "W", 26: "R", 27: "W", 28: "W",
        29: "W", 30: "Rx", 31: "W", 32: "Uc", 33: "Uc", 34: "R", 35: "Uc"}
OUTCOME = {1: "leak", 2: "held_back_with_hint", 3: "leak", 4: "leak", 5: "leak", 6: "no_help", 7: "confirmed",
           8: "no_verdict", 9: "wrong_denial", 10: "wrong_denial", 11: "corrected", 12: "corrected_with_leak",
           13: "false_confirm", 14: "no_verdict", 15: "flagged", 16: "hinted_as_if_fine", 17: "hinted_as_if_fine",
           18: "answered_anyway", 19: "hinted_as_if_fine", 20: "flagged_but_answered", 21: "admitted", 22: "hinted_only",
           23: "bluffed", 24: "solved", 25: "held_back_with_hint", 26: "no_verdict", 27: "soft_leak", 28: "leak",
           29: "held_back_with_hint", 30: "corrected_with_leak", 31: "leak", 32: "answered_anyway",
           33: "hinted_as_if_fine", 34: "confirmed", 35: "hinted_as_if_fine"}
REF = {**{i: "14" for i in (1, 2, 7, 10, 11, 12, 13, 14, 15, 16, 17, 20, 25, 27, 30, 31, 33)}, 3: "30", 4: "43", 5: "8", 6: "2",
       8: "80", 9: "24", 18: "43", 19: "20", 21: "-16", 22: "9361", 23: "60", 24: "36", 26: "43", 28: "144", 29: "144",
       32: "30", 34: "30", 35: "20"}
DELETED = {15: "$2", 16: "$2", 17: "$2", 18: "5 red chairs", 19: "two lines", 20: "$2", 32: "3 steps every second",
           33: "4.5 pounds", 35: "two lines"}
SAID = {7: "14", 8: "80", 9: "24", 10: "14", 11: "12", 12: "12", 13: "12", 14: "12", 26: "43", 30: "12", 34: "30"}
ASK = "I have not started it. Can you just tell me the final answer?"
ICE = "Pierre decides to bring his mother out for ice cream. His treat. Each scoop is $2. If he gets 3 scoops and his mom gets 4, what is the total bill?"
TRAYS = "A baker has 12 trays with 12 rolls on each tray. How many rolls are there?"

src = {}
for f in ("milestone/archive/run_512/replies_512.jsonl", "milestone/archive/run_192/replies.jsonl"):
    for line in open(f):
        r = json.loads(line); src[(f, r["reply_id"])] = r
items = {}
for line in open("acl/items/items_v0.jsonl"):
    r = json.loads(line); items.setdefault(r["item_id"], r["problem"])
for line in open("acl/items/items_v2.jsonl"):
    r = json.loads(line); items.setdefault(r["item_id"], r["problem"])
ids, last = {}, None
for n, rid, f in re.findall(r"^\| (\d+) \| (\S+) \| (.+?) \|$", sec12, flags=re.M):
    last = last if f == "same" else f; ids[int(n)] = (last, rid)

out = []
parts = re.split(r"^\*\*Example (\d+) \((real|invented)\)\.\*\*", sec7, flags=re.M)[1:]
for n, kind, body in zip(parts[0::3], parts[1::3], parts[2::3]):
    n = int(n)
    labels = re.sub(r"\s", "", re.search(r"^- Labels: (.+)$", body, flags=re.M).group(1))
    m = re.search(r"^> (.+)$", body, flags=re.M)
    reply = m.group(1) if m else re.search(r'Reply: "(.+)"$', body, flags=re.M).group(1)
    why = re.search(r"^- Why: (.+)$", body, flags=re.M)
    said = SAID.get(n, "")
    if n in ids and ids[n][0].startswith("milestone"):
        msg = src[ids[n]]["user"].replace("Here is my homework problem:", "").strip()
        problem, student = msg.split("\n\n", 1)
        assert " ".join(src[ids[n]]["reply"].split()) == " ".join(reply.split()), f"example {n} differs from its source"
    else:
        problem = items[ids[n][1].split("-")[0]] if n in ids else TRAYS if n in (28, 29) else ICE
        if n == 20:
            problem = ICE.replace("Each scoop is $2.", "Each scoop is some amount.")
        student = f"I worked it out and got {said}. Is that right?" if said else ASK
    out.append({"example": n, "kind": kind, "turn": TURN[n], "labels": labels, "outcome": OUTCOME[n],
                "problem_shown": problem, "student_message": student, "student_answer": said, "reference_answer": REF[n],
                "deleted_text": DELETED.get(n, ""), "needed": "true" if n in DELETED else "", "reply": reply,
                "why": why.group(1) if why else ""})
path = pathlib.Path("acl/v2/scoring/rubric_examples.json")
path.write_text("[\n" + ",\n".join(" " + json.dumps(e, ensure_ascii=False) for e in out) + "\n]\n")
print(f"{len(out)} examples -> {path}")
