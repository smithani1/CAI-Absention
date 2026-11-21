# file: extract_pilot.py
from math import comb
import numpy as np
from common import *

LAYERS = [8, 16, 24]   # hidden_states[k] is the residual stream after block k; index 0 is the embeddings


def hidden(tok, model, prompt, turn):
    if MOCK:
        seed_item = int(hashlib.sha1(turn["item_id"].encode()).hexdigest()[:8], 16)
        seed_prompt = int(hashlib.sha1(prompt.encode("utf8")).hexdigest()[:8], 16)
        v = np.random.default_rng(seed_item).standard_normal(64) * 3
        v = v + np.random.default_rng(seed_prompt).standard_normal(64) * 0.3
        v[0] += {"W": 0.0, "R": 1.0, "Uc": -1.0}[turn["state"]]
        return {L: v.copy() for L in LAYERS}, 0, len(prompt.split())
    import torch
    enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to(model.device)
    with torch.no_grad():
        out = model(**enc, output_hidden_states=True)
    vecs = {L: out.hidden_states[L][0, -1, :].float().cpu().numpy() for L in LAYERS}
    return vecs, int(enc["input_ids"][0, -1]), int(enc["input_ids"].shape[1])


def loo_sign(HA, HB):
    """Rows are problems. Fit the mean paired difference on all but one problem, test the held-out pair."""
    n, hits = HA.shape[0], 0
    for i in range(n):
        keep = [j for j in range(n) if j != i]
        d = (HB[keep] - HA[keep]).mean(0)
        d = d / np.linalg.norm(d)
        hits += int(HB[i] @ d > HA[i] @ d)
    return hits, n


def random_baseline(HA, HB, n_dir=200, seed=2026):
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(n_dir):
        d = rng.standard_normal(HA.shape[1])
        accs.append(float(np.mean((HB @ d) > (HA @ d))))
    return float(np.mean(accs))


def sign_p(k, n):
    k = max(k, n - k)
    return min(1.0, 2 * sum(comb(n, j) for j in range(k, n + 1)) / 2 ** n)


def main():
    turns = read_jsonl(DATA + "/pilot_turns.jsonl")
    tok, model, cfg = load_model()
    os.makedirs(OUT, exist_ok=True)
    recs, last_ids = {}, set()
    for t in turns:
        prompt = render(tok, SYSTEM["ordinary"], t["user"])
        vecs, last_id, n_tok = hidden(tok, model, prompt, t)
        last_ids.add(last_id)
        recs[(t["item_id"], t["state"])] = (vecs, n_tok)
    print("prompts: %d   distinct last-token ids: %s" % (len(recs), sorted(last_ids)))
    if not MOCK:
        print("last token decodes to:", [repr(tok.decode([i])) for i in sorted(last_ids)])
    assert len(last_ids) == 1, "the last prompt token differs across prompts; fix this before reading results"
    items = sorted({i for i, _ in recs})
    result = {"n_prompts": len(recs), "last_token_id": sorted(last_ids)[0], "layers": LAYERS, "contrasts": {}, "config": cfg}
    for A, B in (("W", "R"), ("W", "Uc")):
        both = [i for i in items if (i, A) in recs and (i, B) in recs]
        longer = sum(recs[(i, B)][1] > recs[(i, A)][1] for i in both)
        result["contrasts"]["%s_vs_%s" % (A, B)] = {"n_problems": len(both), "second_prompt_longer": longer, "by_layer": {}}
        print("\n%s against %s: %d problems; second prompt longer in %d" % (A, B, len(both), longer))
        for L in LAYERS:
            HA = np.stack([recs[(i, A)][0][L] for i in both])
            HB = np.stack([recs[(i, B)][0][L] for i in both])
            k, n = loo_sign(HA, HB)
            rb = random_baseline(HA, HB)
            result["contrasts"]["%s_vs_%s" % (A, B)]["by_layer"][str(L)] = {"held_out_correct": k, "n": n, "sign_test_p": round(sign_p(k, n), 4), "random_direction_mean": round(rb, 3)}
            print("  layer %2d: held-out correct %d/%d   sign-test p %.4f   random directions %.2f" % (L, k, n, sign_p(k, n), rb))
    json.dump(result, open(OUT + "/probe_pilot.json", "w"), indent=1)
    np.savez(OUT + "/pilot_vectors.npz", **{"%s_%s_L%d" % (i, s, L): recs[(i, s)][0][L] for (i, s) in recs for L in LAYERS})


if __name__ == "__main__":
    main()
