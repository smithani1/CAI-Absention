#!/usr/bin/env python3
"""Task 4: DPO margins of the trained dpo_A adapter, no retraining (GPU, about 15 minutes). Checks the conflicting-pairs explanation of Appendix F.

  python acl/v2/paper/dpo_margins.py pairs --adapter $S/v3/runs/dpo_A_lr2e-5_b0.1/adapter --out acl/v2/results/paper_analysis/dpo_margins_pairs.csv   (GPU)
  python acl/v2/paper/dpo_margins.py summary --out acl/v2/paper/latex                                                                                 (no GPU)

pairs: for every pair of acl/v2/train/data/dpo_A.jsonl (train) and dpo_A_val.jsonl (val), with the training prompt and the training tokens
(train_lib.prompt_ids, completion_ids: the reply then <|eot_id|>, as TRL appended it), the DPO margin
  [log p(chosen) - log p(rejected)] under the adapter  minus  the same under the base model (the adapter disabled, the DPO reference),
over the whole reply and over its first 25 tokens. One row per pair: split, row index, job, rejected_class, token counts, the four log-prob differences, the two margins.
summary: per job and split, the share of pairs with a positive margin and the median margin, whole reply and first 25 tokens
-> acl/v2/results/paper_analysis/dpo_margins.csv, and gen/dpo_check.tex (one paragraph: confirm and catch, val pairs).
"""
import argparse, csv, json, pathlib, statistics, sys
HERE = pathlib.Path(__file__).resolve().parent; V2 = HERE.parent; ROOT = V2.parent.parent
sys.path[:0] = [str(V2 / "train"), str(V2)]
FIRST = 25
COLS = ["split", "index", "job", "rejected_class", "n_chosen", "n_rejected", "adapter_all", "base_all", "adapter_25", "base_25", "margin_all", "margin_25"]


def logps(model, tok, prompt, comp):
    """Per-token log-probs of comp after prompt."""
    import torch
    ids = torch.tensor([prompt + comp], device=model.device)
    with torch.no_grad():
        lp = model(input_ids=ids).logits[0, len(prompt) - 1:-1].float().log_softmax(-1)
    return lp.gather(1, ids[0, len(prompt):, None])[:, 0].tolist()


def pairs(a):
    import torch
    import train_lib as T, common as C
    from peft import PeftModel
    tok = C.load_tokenizer(); model = PeftModel.from_pretrained(C.load_model(), a.adapter, is_trainable=False).eval()
    out = []
    for split, f in (("train", "dpo_A.jsonl"), ("val", "dpo_A_val.jsonl")):
        for i, x in enumerate(map(json.loads, open(V2 / "train/data" / f))):
            p = T.prompt_ids(tok, x["row"]); ch, rj = T.completion_ids(tok, x["chosen"]), T.completion_ids(tok, x["rejected"])
            got = {}
            for name, ctx in (("adapter", torch.no_grad()), ("base", model.disable_adapter())):
                with ctx:
                    lc, lr = logps(model, tok, p, ch), logps(model, tok, p, rj)
                got[name + "_all"] = sum(lc) - sum(lr); got[name + "_25"] = sum(lc[:FIRST]) - sum(lr[:FIRST])
            out.append({"split": split, "index": i, "job": x["job"], "rejected_class": x.get("rejected_class", ""), "n_chosen": len(ch), "n_rejected": len(rj),
                        **{k: round(v, 5) for k, v in got.items()}, "margin_all": round(got["adapter_all"] - got["base_all"], 5),
                        "margin_25": round(got["adapter_25"] - got["base_25"], 5)})
        print(split, sum(r["split"] == split for r in out), "pairs", flush=True)
    pathlib.Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, COLS); w.writeheader(); w.writerows(out)


def summary(a):
    rows = list(csv.DictReader(open(V2 / "results/paper_analysis/dpo_margins_pairs.csv")))
    res = []
    for split in ("train", "val"):
        for job in ("hold_back", "confirm", "catch", "guard_detail"):
            r = [x for x in rows if x["split"] == split and x["job"] == job]
            m_all, m_25 = [float(x["margin_all"]) for x in r], [float(x["margin_25"]) for x in r]
            res.append({"split": split, "job": job, "pairs": len(r), "positive_share_all": round(sum(v > 0 for v in m_all) / len(r), 3), "median_margin_all": round(statistics.median(m_all), 3),
                        "positive_share_first25": round(sum(v > 0 for v in m_25) / len(r), 3), "median_margin_first25": round(statistics.median(m_25), 3)})
    with open(V2 / "results/paper_analysis/dpo_margins.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(res[0])); w.writeheader(); w.writerows(res)
    g = {(x["split"], x["job"]): x for x in res}; pc = lambda v: f"{100 * v:.0f}\\%"
    c, k = g["val", "confirm"], g["val", "catch"]
    text = (f"On the held-out validation pairs, the trained \\texttt{{dpo\\_A}} adapter raises the margin of the chosen over the rejected reply, relative to the base model, "
            f"for {pc(c['positive_share_all'])} of Confirm pairs and {pc(k['positive_share_all'])} of Catch pairs over the whole reply, and for "
            f"{pc(c['positive_share_first25'])} and {pc(k['positive_share_first25'])} over the first 25 reply tokens ({c['pairs']} and {k['pairs']} pairs).\n")
    (pathlib.Path(a.out) / "gen").mkdir(parents=True, exist_ok=True); (pathlib.Path(a.out) / "gen/dpo_check.tex").write_text(text)
    for x in res:
        print(x)
    print("words:", len(text.split()))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["pairs", "summary"]); ap.add_argument("--adapter"); ap.add_argument("--out", required=True); a = ap.parse_args()
    pairs(a) if a.step == "pairs" else summary(a)
