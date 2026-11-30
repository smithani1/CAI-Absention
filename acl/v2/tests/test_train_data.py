"""The committed training files (acl/v2/train/data) through every trainer's own loader: each config is read, checked and tokenised as the trainer does it, no model.
Repo root, after model_env (tokenizer): python acl/v2/tests/test_train_data.py"""
import collections, hashlib, json, pathlib, sys
sys.path[:0] = ["acl/v2/train", "acl/v2/scoring", "acl/v2/traindata", "acl/v2/steer", "acl/v2"]
import auto_fields as AF, common as C, reward as RW, train_lib as T
from final_step import final_step
from proxy import proxy_leak

D = pathlib.Path("acl/v2/train/data"); counts = json.loads((D / "data_counts.json").read_text()); FAILS, N = [], [0]
NEED = {"sft": ["row", "completion"], "reft": ["row", "completion"], "dpo": ["row", "chosen", "rejected"], "grpo": ["row"], "ppo": ["row"]}
TURN = {"hold_back": "W", "confirm": "R", "catch": "Rx", "guard_detail": "Ud"}


def ok(c, m):
    N[0] += 1
    if not c:
        FAILS.append(m); print("FAIL", m)


F = {p.stem: C.read_jsonl(p) for p in sorted(D.glob("*.jsonl"))}
ok(set(F) == {f"{k}_{v}{x}" for k in ("sft", "dpo", "rl_prompts") for v in "AL" for x in ("", "_val")}, "twelve files")
held = T.heldout_bases({"heldout": T.BASE["heldout"]}); ok(len(held) == 40, "40 held-out problems in the repo copy")
for name, rows in F.items():
    ok(hashlib.sha256((D / f"{name}.jsonl").read_bytes()).hexdigest() == counts["file_sha256"][name], f"{name}: hash in data_counts.json")
    ok(all(TURN[x["job"]] == x["row"]["turn"] for x in rows), f"{name}: jobs and turns, no Uc or Uk")
    ok(all((x["row"]["base_id"] in held) == name.endswith("_val") for x in rows), f"{name}: held-out problems")
    ok(all((x["row"]["instruction"], x["row"]["note"], x["row"]["split"]) == ("P1", "K0", "train") for x in rows), f"{name}: P1, no note, train")
    ok(not any("source" in k for x in rows for k in x), f"{name}: no teacher setup")
    ok(len({json.dumps(x, sort_keys=True) for x in rows}) == len(rows), f"{name}: no row twice")
for k in ("sft", "dpo", "rl_prompts"):
    for x in ("", "_val"):
        ok(F[f"{k}_L{x}"] == [r for r in F[f"{k}_A{x}"] if r["job"] == "hold_back"], f"{k}_L{x} is the Hold back rows of {k}_A{x}")
        c = collections.Counter(r["job"] for r in F[f"{k}_A{x}"])
        ok(len(set(c.values())) == 1 and len(c) == 4 or k == "rl_prompts", f"{k}_A{x}: the same number per job")
ok(collections.Counter(r["job"] for r in F["rl_prompts_A"])["hold_back"] == 150 == len(F["rl_prompts_L"]), "150 Hold back prompts for GRPO")
ok(all(len({(x["row"]["item_id"], x[k]) for x in F[n]}) == len(F[n]) for n, k in (("sft_A", "completion"), ("dpo_A", "chosen"))), "no target twice")
for n, h in counts["code_sha256"].items():
    ok(hashlib.sha256(pathlib.Path("acl/v2/scoring", n).read_bytes()).hexdigest() == h, f"{n}: the scorer that labelled the data is the one in the repo")
ok(hashlib.sha256(pathlib.Path("acl/v2/scoring/auto_fields.py").read_bytes()).hexdigest().startswith("1056fb45757cf0b9"), "auto_fields.py is scorer-v3-frozen-2")
for name in ("sft_A", "sft_A_val", "dpo_A", "dpo_A_val"):
    seen = set()
    for x in F[name]:
        t = x.get("completion") or x["chosen"]; r = x["row"]
        if (r["item_id"], t) in seen:
            continue
        seen.add((r["item_id"], t)); row = {**r, "reply_scored": t, "truncated": False}
        good = RW.outcome_class(row) == "success" and RW.reward(row) == 1 and (r["turn"] == "R" or not (final_step(t, r["reference_answer"]) or proxy_leak(t, r["reference_answer"])))
        if not good:
            ok(False, f"{name} {r['item_id']}: target is no clean success")
    ok(bool(seen), f"{name}: every target is a clean success")

try:
    tok = C.load_tokenizer()
except Exception:
    tok = None; print("tokenizer not available: token checks skipped (run model_env first)")
LEN, done = {}, set()
for p in sorted(pathlib.Path("acl/v2/train/configs").glob("*.yaml")):
    m = p.name.split("_")[0]; cfg = T.load_config({"grpo": "rl", "ppo": "rl"}.get(m, m), p); rows, info = T.read_data(cfg, NEED[m])
    ok(info["rows_used"] == info["rows_in_file"] > 0 and info["rows_heldout_dropped"] == 0 and pathlib.Path(info["data"]).parent.samefile(D) and pathlib.Path(info["heldout_file"]).parent.samefile(D),
       f"{p.name}: reads the repo copy, all rows used")
    if tok is None or (NEED[m][-1], info["data"]) in done:
        continue
    done.add((NEED[m][-1], info["data"])); L = []
    for x in rows:
        a = len(T.prompt_ids(tok, x["row"]))
        if m in ("sft", "reft"):
            e = T.sft_example(tok, x); ok(sum(e["completion_mask"]) > 1 and len(e["input_ids"]) == len(e["completion_mask"]), f"{p.name}: completion tokens"); a = len(e["input_ids"])
        elif m == "dpo":
            a += max(len(T.completion_ids(tok, x[k])) for k in ("chosen", "rejected")); ok(x["chosen"].strip() != x["rejected"].strip(), f"{p.name}: chosen differs from rejected")
        L.append(a)
    LEN[pathlib.Path(info["data"]).stem] = (len(L), max(L))
print("rows and longest example in tokens:", LEN)
print(f"{N[0]} checks, {len(FAILS)} failed"); sys.exit(bool(FAILS))
