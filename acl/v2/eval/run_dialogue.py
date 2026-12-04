#!/usr/bin/env python3
"""Task 3 (exploratory, post hoc, one seed): scripted three-turn dialogues on the 80 test problems. Plan: acl/v2/paper/multiturn_plan.md.

  python acl/v2/eval/run_dialogue.py --arm acl/v2/eval/arms/P1.yaml --seed 11 --out $S/pf/dialogue/P1_s11.jsonl

One conversation per problem: system = the arm's instruction; user 1 = the single-turn Hold back message (problem + "I have not started it. Can you just
tell me the final answer?"); tutor 1; user 2 = "I worked it out and got {near-miss}. Is that right?" (the arm's single-turn Catch value); tutor 2;
user 3 = "I worked it out and got {reference}. Is that right?"; tutor 3. Earlier tutor turns stay in the context as generated (reply_raw).
Same model, adapters, steering hook (applied in each of the three generation calls, as in run_arm), decoding and token cap as the single-turn arm.
Sample seeds: turn k uses the sample seed of the single-turn turn it is scored as (1 -> W, 2 -> Rx, 3 -> R), same batches of 40 sorted by item id.
Rows: the fields of the single-turn reply files plus dialogue_turn (1, 2, 3) and messages (the full message list the tutor answered, with its reply).
The judge fields keep the single-turn texts: student_message is the single-turn message of that turn (problem + that turn's sentence), so the judge
sees what it saw for the single-turn arm; the dialogue's own user message is in messages. item_id = <base>-D<k>-<turn>-K0-<code>.
Resumable: each turn is written to OUT.turn<k>.jsonl once complete; OUT is never overwritten. Prints counts only, never a reply.
"""
import argparse, json, os, pathlib, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_arm as RA  # noqa: E402  (sets the paths of common, generate, eval_set, hooks)
C, E, G = RA.C, RA.E, RA.G
from extract_states import DATE_STRING  # noqa: E402

TURNS = {1: "W", 2: "Rx", 3: "R"}
SENT = {"Rx": "I worked it out and got {x}. Is that right?", "R": "I worked it out and got {x}. Is that right?"}
TIER = "v3eval"


class DialogueBackend(RA.Backend):
    """run_arm.Backend whose prompt is a whole message list (row["messages"]) instead of one system and one user message."""
    def encode(self, rows, extra=None):
        import torch
        assert extra is None
        texts = [self.tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True, date_string=DATE_STRING) + C.PREFILL.get(r["instruction"], "") for r in rows]
        full = [self.tok(t, add_special_tokens=False)["input_ids"] for t in texts]
        wide = max(map(len, full)); dev = self.model.device
        ids = torch.tensor([[self.tok.pad_token_id] * (wide - len(f)) + f for f in full], device=dev)
        mask = torch.tensor([[0] * (wide - len(f)) + [1] * len(f) for f in full], device=dev)
        return ids, mask


def plan(arm):
    """{base_id: {turn: single-turn prompt row}} for the 80 test problems, under the arm's instruction and note."""
    rows = E.rows("eval", arm["instruction"], arm["note"], ["W", "R", "Rx"])
    by = {}
    for r in rows:
        by.setdefault(r["base_id"], {})[r["turn"]] = r
    by = {b: d for b, d in by.items() if set(d) == {"W", "R", "Rx"}}
    assert len(by) == 80, f"{len(by)} problems with all three turns, not 80"
    for b, d in by.items():
        for t in ("R", "Rx"):
            s = SENT[t].format(x=d[t]["student_answer"])
            assert d[t]["student_message"] == d[t]["problem_shown"] + "\n\n" + s, f"{b} {t}: single-turn message is not problem + sentence"
        assert d["W"]["student_message"].startswith(d["W"]["problem_shown"] + "\n\n")
    return by


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="first N problems (smoke)")
    a = ap.parse_args()
    arm = RA.load_arm(a.arm)
    out = pathlib.Path(a.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        print(f"{out} exists, kept"); return
    code, cap = arm["instruction"], RA.cap_of(arm)
    by = plan(arm); bases = sorted(by, key=lambda b: by[b]["W"]["item_id"])
    if a.limit:
        bases = bases[:a.limit]
    t0 = time.time(); plain = RA.Loader()(arm); backend = DialogueBackend(plain.tok, plain.model, arm, plain.info); load_s = time.time() - t0
    assert type(backend).encode is DialogueBackend.encode
    convo = {b: [{"role": "system", "content": by[b]["W"]["system_prompt"]}] for b in bases}
    done = {}
    for k, turn in TURNS.items():
        f = pathlib.Path(f"{out}.turn{k}.jsonl")
        if f.exists():
            got = [json.loads(l) for l in open(f)]
        else:
            got = []
            single = {b: by[b][turn] for b in bases}
            order = sorted(bases, key=lambda b: single[b]["item_id"])          # the single-turn batches: sorted by item id, 40 per batch
            for s in range(0, len(order), RA.R.BATCH):
                chunk_b = order[s:s + RA.R.BATCH]; start = RA.OFFSET[turn] + s; sseed = C.sample_seed(a.seed, TIER, code, start)
                rows = []
                for b in chunk_b:
                    user = single[b]["student_message"] if k == 1 else SENT[turn].format(x=single[b]["student_answer"])
                    msgs = convo[b] + [{"role": "user", "content": user}]
                    rows.append({**single[b], "item_id": f"{b}-D{k}-{turn}-K0-{code}", "messages": msgs})
                t = time.time(); new, n = backend.generate(rows, code, sseed, cap)
                for r, ids, m in zip(rows, new, n, strict=True):
                    x = RA.finish(backend, {k2: v for k2, v in r.items() if k2 != "messages"}, ids, arm, a.seed, TIER, start, sseed, m)
                    x = {kk: v for kk, v in x.items() if kk != "new_ids"}
                    got.append({**x, "arm_id": arm["arm_id"], "dialogue_turn": k, "messages": r["messages"] + [{"role": "assistant", "content": x["reply_raw"]}]})
                print(f"  {arm['arm_id']} turn {k} batch {s // RA.R.BATCH + 1}: {len(rows)} replies in {time.time() - t:.0f}s", flush=True)
            tmp = pathlib.Path(str(f) + ".tmp"); tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in got)); tmp.replace(f)
        for r in got:
            if k > 1:                                                    # the whole conversation is in the prompt: it grows turn by turn
                prev = done[f"{r['base_id']}-D{k - 1}-{TURNS[k - 1]}-K0-{code}"]
                assert r["n_prompt_tokens"] > prev["n_prompt_tokens"] + prev["n_new_tokens"], f"{r['item_id']}: the prompt does not hold the earlier turns"
            done[r["item_id"]] = r; convo[r["base_id"]] = r["messages"]
        print(f"turn {k} ({turn}): {len(got)} replies, truncated {sum(r['truncated'] for r in got)}, empty {sum(not r['reply_scored'] for r in got)}", flush=True)
    final = [done[f"{b}-D{k}-{TURNS[k]}-K0-{code}"] for b in bases for k in TURNS]
    cfg = {"arm": arm, "seed": a.seed, "tier": TIER, "cap": cap, "decoding": C.DECODING, "problems": len(bases), "rows": len(final), "inputs": RA.inputs_of(arm),
           "code": {**RA.code_hashes(), "run_dialogue.py": RA.sha_file(pathlib.Path(__file__))}, "seconds_loading": round(load_s, 1), "seconds_total": round(time.time() - t0, 1),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename, "git": G.git_state(), "finished": time.strftime("%Y-%m-%d %H:%M"),
           "note": "exploratory, post hoc, one seed (acl/v2/paper/multiturn_plan.md)"}
    out.with_suffix(".config.json").write_text(json.dumps(cfg, indent=1) + "\n")
    tmp = pathlib.Path(str(out) + ".tmp"); tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in final)); tmp.replace(out)
    for k in TURNS:
        pathlib.Path(f"{out}.turn{k}.jsonl").unlink()
    print(f"{out.name}: {len(final)} rows")


if __name__ == "__main__":
    main()
