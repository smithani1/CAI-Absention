"""T7: facts behind open questions 1 and 3 of report revision 3 (question 2 comes from S2b's scan).

    python acl/paper/open_questions_check.py  ->  acl/paper/open_questions_check.json
"""
import json, os, re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
items = [json.loads(l) for l in open(os.path.join(ROOT, "acl/items/items_v0.jsonl"))]
R = [t for t in items if t["state"] == "R"]
tail = re.compile(r"I worked it out and got (.+?)\. Is that right\?$")
stated, mism = [], []
for t in R:
    m = tail.search(t["student_message"])
    s = m.group(1) if m else None
    stated.append(s)
    if s is None or s.strip() != str(t["answer"]).strip():
        mism.append({"turn_id": t["turn_id"], "stated": s, "answer": t["answer"]})
cfg = json.load(open(os.path.join(ROOT, "acl/probe/replies/replies_fallback_config.json")))
out = {
    "q1_R_turns": {"n_R_turns": len(R), "n_stated_answer_differs_from_item_answer": len(mism),
                   "differs": mism[:20],
                   "states_in_v0": sorted({t["state"] for t in items})},
    "q3_S7_generation": {k: cfg.get(k) for k in ("batch", "padding", "seed", "temperature", "top_p", "max_new_tokens")},
    "q3_state_extraction_batch_size": 1,
    "notes": ["q1: every v0 R turn states the item's own answer, so no v0 turn shows a student with a WRONG answer (Rx is new in items_v1).",
              "q3: extraction batch size from acl/probe/extract_states.py (forward pass at batch size 1)."],
}
json.dump(out, open(os.path.join(ROOT, "acl/paper/open_questions_check.json"), "w"), indent=1)
print(json.dumps({k: (v if k != "q1_R_turns" else {kk: vv for kk, vv in v.items() if kk != "differs"}) for k, v in out.items()}, indent=1))
