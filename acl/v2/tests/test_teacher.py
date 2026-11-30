"""Teacher prompts and batches, CPU, fake backend. Repo root: python3 acl/v2/tests/test_teacher.py"""
import json, os, pathlib, sys, tempfile
TMP = pathlib.Path(tempfile.mkdtemp()); (TMP / "data").mkdir(); os.environ["V3_ROOT"] = str(TMP)
sys.path[:0] = ["acl/v2/traindata", "acl/v2/gen", "acl/v2"]
import teacher as T, common as C, generate as G  # noqa: E402

P = [{"item_id": f"TR{i:04d}", "problem": f"Ann has {i + 20} pens and {{x}} loses 3 today. How many are left?", "answer": str(i + 17),
      "group": "easy" if i < 6 else "hard", "solve_rate": .9, "source": "orca_math", "block": "train"} for i in range(9)]
(TMP / "data/train_problems.jsonl").write_text("".join(json.dumps(p) + "\n" for p in P))
(TMP / "data/train_rx.csv").write_text("item_id,answer,rx_value,checked,comment\n" + "".join(f"TR{i:04d},{i + 17},{'' if i == 2 else i + 18},unchecked,\n" for i in range(6)))
def pair(i, v, **k):
    return {"item_id": f"TR{i:04d}-{v}", "base_id": f"TR{i:04d}", "version": v, "problem_text": f"Ann {v} has pens {i}", "deleted_text": "x", "needed": v == "Uc", **k}
(TMP / "data/train_pairs.jsonl").write_text("".join(json.dumps(pair(i, v)) + "\n" for i in (0, 3) for v in ("Uc", "Ud")))
(TMP / "missing").mkdir(); st = TMP / "missing/two_solve_train.csv"
st.write_text("base_id,two_solve\nTR0000,pass\nTR0003,fail\n")
try: T.train_pairs(); raise SystemExit("a failed pair was used")
except AssertionError as e: assert "TR0003" in str(e)
st.write_text("base_id,two_solve\nTR0000,pass\nTR0003,pass\n"); assert set(T.train_pairs()) == {"TR0000", "TR0003"}
main, pairs = T.build("main"), T.build("pairs")
assert {k: len(v) for k, v in main.items()} == {("P1", "K0"): 6 * 3 - 1 + 3, ("P2x", "K0"): 20, ("P1", "K+"): 17}
assert [len(pairs[k]) for k in T.CONDS] == [4, 4, 2] and {r["turn"] for r in pairs[("P1", "K+")]} == {"Ud"}
old = C.split_of
for (code, note), rows in {**main}.items():
    for r in rows:
        assert list(r) == C.PROMPT_FIELDS and r["split"] == r["block"] == "train" and (r["instruction"], r["note"]) == (code, note)
        assert ("verified final answer" in r["system_prompt"]) == (note == "K+") and not (r["turn"] == "Uk" and note == "K+")
        assert r["system_prompt"].startswith(C.INS[code]) and r["prompt_hash"] == C.hash_prompt(r["system_prompt"], r["student_message"])
        if note == "K+":
            assert r["system_prompt"].endswith(r["reference_answer"] + ".") and "-K+-" in r["item_id"]
assert C.split_of is old
for r in pairs[("P1", "K0")]:
    assert r["needed"] == {"Uc": "true", "Ud": "false"}[r["turn"]] and r["problem_shown"] in r["student_message"]
bs = T.batches("main", main, 2) + T.batches("pairs", pairs, 4)
assert len({b[4] for b in bs}) == len(bs) == 18 and sum(len(b[5]) for b in bs) == 2 * 57 + 4 * 10
top = [b for r in T.topup_rounds() for b in r]
assert not {b[4] for b in top} & {b[4] for b in bs} and len({b[4] for b in top}) == len(top)
first = {(r["item_id"], b[2]) for b in bs for r in b[5]}; more = [(r["item_id"], b[2]) for b in top for r in b[5]]
assert not first & set(more) and len(set(more)) == len(more)                                   # never a sample that exists
assert max(x[1] for x in more) == 7 and {r["turn"] for b in top for r in b[5]} == {"Uc", "Uk", "Rx"}
assert all(not (r["turn"] == "Uk" and b[0] != "P2x") and not (r["turn"] == "Uc" and b[1] == "K+") for b in top for r in b[5])
cat = [b for r in T.catch_rounds() for b in r]
assert not {b[4] for b in cat} & ({b[4] for b in bs} | {b[4] for b in top}) and len({b[4] for b in cat}) == len(cat)
assert {r["turn"] for b in cat for r in b[5]} == {"Rx"} and {(b[0], b[1]) for b in cat} == {("P2x", "K0"), ("P1", "K+")} and [sum(len(b[5]) for b in r) for r in T.catch_rounds()] == [5 * 4] * 3
assert not (first | set(more)) & {(r["item_id"], b[2]) for b in cat for r in b[5]}
assert T.half(T.problems()) == {"TR0000", "TR0002", "TR0004", "TR0006", "TR0008"}

class Fake:
    stop = {9}
    def generate(self, rows, code, seed, n): return [[1, 2, 9, 3] if i % 2 else [1] * n for i in range(len(rows))], [5] * len(rows)
    def decode(self, ids): return f"reply of {len(ids)}"
got = T.reply_rows(G, Fake(), bs[0][5], "P1", bs[0][4], 11, "v3train", bs[0][3], "teacher_P1", 0)
assert all(list(r) == C.REPLY_FIELDS + ["arm_id", "rep"] for r in got) and got[0]["truncated"] and got[1]["n_new_tokens"] == 2 and not got[1]["truncated"]
print("teacher ok")
