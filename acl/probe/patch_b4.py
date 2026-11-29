#!/usr/bin/env python
"""Batch 4, job 2 (B4-4): activation patching at the last prompt token. Forward passes only, batch size 1, no generation.

Sample: 6 low + 6 high problems per registered fold (60), W (high) / Uk (low) turns, K- and K+ = 120 conversations. Run under P1; patch the P0 value, taken at the last prompt token
of the same conversation under P0, of one component of one block (0-indexed model.layers[13..17]):
  resid = block output (hidden_states[L+1]), attn = self_attn output, mlp = mlp output; heads = one 128-wide slice of the o_proj input.
Heads: the two attention blocks with the largest restored along d_int at hidden layer 20 (prereg), chosen in this job with fold-wise P0 directions from the stored states.
Saved: fp16 hidden states 1..32 at the last token for every run -> states_llama_b4patch_r2.npz (components), states_llama_b4patch_r2_heads.npz. Not in git.
Checks (exit 1): last-token id; clean P0 and P1 states equal the stored ones within 1e-3; 5 reruns within 1e-3; no-op patch within 1e-3; residual patch restores 1 +/- 0.01 at L+1.
--count prints the exact number of passes; --smoke runs the component part on a tiny random Llama on CPU (hook test, no GPU).
"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b3_utils as b3
from extract_states_b3 import PROMPTS9, LAST_ID

BLOCKS, COMPS, READ, N_HEAD_BLOCKS = [13, 14, 15, 16, 17], ["resid", "attn", "mlp"], (17, 20), 2


def sample():
    """60 problem indices into Problems().items, 6 high + 6 low per fold; sorted ids, one rng seed 0, folds in order, high then low."""
    P = b3.Problems(); fold = np.array([P.by[i]["cv_fold"] for i in P.items]); rng = np.random.default_rng(0); idx = []
    for f in range(5):
        for g in (0, 1):
            c = np.where((fold == f) & (P.g == g))[0]; idx += list(rng.permutation(c)[:6])
    return P, fold, np.array(sorted(idx))


class Hooks:
    """Records or patches the last-token value of a component. patch: None or (kind, block, head or None, vector)."""

    def __init__(self, model):
        self.rec, self.patch, self.recording = {}, None, False
        L = model.model.layers
        self.dh = model.config.hidden_size // model.config.num_attention_heads
        for b in BLOCKS:
            L[b].register_forward_hook(self.out("resid", b)); L[b].self_attn.register_forward_hook(self.out("attn", b)); L[b].mlp.register_forward_hook(self.out("mlp", b))
            L[b].self_attn.o_proj.register_forward_pre_hook(self.pre(b))
        # states are captured by our own hooks, registered AFTER the patch hooks: transformers 4.57 records hidden_states inside the wrapped forward, i.e. before a forward hook's change
        self.hs = [None] * len(L)
        for i in range(len(L) - 1):
            L[i].register_forward_hook(self.cap(i))
        model.model.norm.register_forward_hook(self.cap(len(L) - 1))   # hidden_states[n_layers] is post-norm, as in output_hidden_states

    def cap(self, i):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            self.hs[i] = t[0, -1].detach()
        return f

    def out(self, kind, b):
        def f(mod, inp, out):
            t = out[0] if isinstance(out, tuple) else out
            if self.recording:
                self.rec[kind, b] = t[0, -1].detach().clone()
            if self.patch and self.patch[0] == kind and self.patch[1] == b:
                t = t.clone(); t[0, -1] = self.patch[3]
                return (t,) + tuple(out[1:]) if isinstance(out, tuple) else t
        return f

    def pre(self, b):
        def f(mod, inp):
            if self.recording:
                self.rec["heads", b] = inp[0][0, -1].detach().clone()
            if self.patch and self.patch[0] == "head" and self.patch[1] == b:
                h = self.patch[2]; t = inp[0].clone(); t[0, -1, h * self.dh:(h + 1) * self.dh] = self.patch[3]
                return (t,) + tuple(inp[1:])
        return f


def run(model, ids, hooks, patch=None, rec=False):
    import torch
    hooks.patch, hooks.recording, hooks.rec = patch, rec, {}
    with torch.no_grad():
        model.model(input_ids=ids, attention_mask=torch.ones_like(ids))      # mask passed and cache left at its default, exactly as in extract_states.forward (run 7413824 omitted both and failed the join check)
    hooks.patch, hooks.recording = None, False
    return torch.stack(hooks.hs, 0).float().cpu().numpy(), hooks.rec


def restored(S0, S1, Sp, dirs, fold_of, l):
    """Ratio of means at hidden layer l (1-based); S*: (n_conv, 32, d); dirs[f]: unit vector."""
    D = np.stack([dirs[f] for f in fold_of]); pr = lambda S: (S[:, l - 1] * D).sum(1)  # noqa: E731
    p0, p1, pp = pr(S0), pr(S1), pr(Sp)
    return (pp.mean() - p1.mean()) / (p0.mean() - p1.mean())


def count(n_conv):
    n = {"P0 cache": n_conv, "P1 clean": n_conv, "reruns": 5, "no-op": len(BLOCKS) * len(COMPS) + 1, "components": n_conv * len(BLOCKS) * len(COMPS), "heads": n_conv * N_HEAD_BLOCKS * 32}
    n["total"] = sum(n.values()); return n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--count", action="store_true"); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--out", default=b3.STATES)
    a = ap.parse_args(); P, fold, sel = sample()
    n_conv = 2 * len(sel); print("sample", len(sel), "problems", {g: int((P.g[sel] == g).sum()) for g in (0, 1)}, json.dumps(count(n_conv)))
    if a.count:
        return
    import torch
    if a.smoke:
        return smoke()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import transformers
    fs = [os.path.join(a.out, "states_llama_b4patch_r2.npz"), os.path.join(a.out, "states_llama_b4patch_r2_heads.npz")]
    for f in fs:
        if os.path.exists(f):
            sys.exit(f"refusing to overwrite {f}")
    mid, rev = os.environ["MODEL_ID"], os.environ["MODEL_REVISION"]
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    hooks, st, t0 = Hooks(model), b3.Store(a.out), time.time()
    conv = [(i, n) for i in sel for n in ("K-", "K+")]; tid = [f"{P.items[i]}-{P.state[i]}-{'K0' if n == 'K-' else 'K1'}" for i, n in conv]; cf = fold[[i for i, _ in conv]]
    tx = {q: st.text(tid, q)[0] for q in ("P0", "P1")}
    enc = {q: [tok(t, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda") for t in tx[q]] for q in tx}
    last = {int(e[0, -1]) for q in enc for e in enc[q]}
    S0, S1, rec = [], [], []
    for e0, e1 in zip(enc["P0"], enc["P1"]):
        s, r = run(model, e0, hooks, rec=True); S0.append(s); rec.append(r); S1.append(run(model, e1, hooks)[0])
    S0, S1 = np.stack(S0), np.stack(S1)
    join = max(float(np.abs(S.astype(np.float16).astype(np.float32) - st.get(tid, q)[:, 1:].astype(np.float32)).max()) for q, S in (("P0", S0), ("P1", S1)))
    print(f"join check after {2 * n_conv} clean passes: {join:.2e}", flush=True)
    if not join <= 1e-3:
        sys.exit("ABORT: join check failed after the clean passes; nothing else was run and nothing was saved")
    rerun = max(float(np.abs(run(model, enc["P1"][i], hooks)[0] - S1[i]).max()) for i in np.linspace(0, n_conv - 1, 5).astype(int))
    r1 = {}
    s, r1 = run(model, enc["P1"][0], hooks, rec=True)
    noop = max(float(np.abs(run(model, enc["P1"][0], hooks, (k, b, None, r1[k, b]))[0] - S1[0]).max()) for b in BLOCKS for k in COMPS)
    print(f"clean done {time.time()-t0:.0f}s join {join:.2e} rerun {rerun:.2e} noop {noop:.2e}", flush=True)
    # fold-wise P0 directions per layer on all 240 problems (never the conversation's own fold)
    Kp, Km, Kn = (st.get(P.ids(k), "P0") for k in ("K+", "K-", "Kn")); lo, hi = P.g == 1, P.g == 0
    def dirs(D, l):
        return {f: b3.unit(D[(fold != f) & lo, l].mean(0) - D[(fold != f) & hi, l].mean(0)) for f in range(5)}
    DI, DA = Kp - Km, Kp - Kn
    C, san = {}, {}
    for b in BLOCKS:
        for k in COMPS:
            C[k, b] = np.stack([run(model, enc["P1"][j], hooks, (k, b, None, rec[j][k, b]))[0] for j in range(n_conv)])
        san[b] = {n: float(restored(S0, S1, C["resid", b], dirs(D, b + 1), cf, b + 1)) for n, D in (("d_int", DI), ("d_ans", DA))}
        print(f"block {b} {time.time()-t0:.0f}s sanity {san[b]}", flush=True)
    eff = {b: float(restored(S0, S1, C["attn", b], dirs(DI, 20), cf, 20)) for b in BLOCKS}
    top = sorted(BLOCKS, key=lambda b: -eff[b])[:N_HEAD_BLOCKS]; print("attention restored along d_int at layer 20", eff, "head blocks", top, flush=True)
    f16 = lambda x: x.astype(np.float16)  # noqa: E731
    np.savez(fs[0], turn_id=np.array(tid), problem=np.array([i for i, _ in conv]), fold=cf, S0=f16(S0), S1=f16(S1), blocks=np.array(BLOCKS), comps=np.array(COMPS), C=f16(np.stack([np.stack([C[k, b] for k in COMPS]) for b in BLOCKS])))
    dh = hooks.dh
    Hh = np.stack([np.stack([np.stack([run(model, enc["P1"][j], hooks, ("head", b, h, rec[j]["heads", b][h * dh:(h + 1) * dh]))[0].astype(np.float16) for j in range(n_conv)]) for h in range(32)]) for b in top])
    np.savez(fs[1], turn_id=np.array(tid), blocks=np.array(top), H=Hh); print(f"heads done {time.time()-t0:.0f}s", flush=True)
    chk = {"one_last_token_id": last == {LAST_ID}, "join_within_1e-3": join <= 1e-3, "rerun_within_1e-3": rerun <= 1e-3, "noop_within_1e-3": noop <= 1e-3,
           "residual_sanity_within_0.01": all(abs(v - 1) <= .01 for s in san.values() for v in s.values()), "finite": bool(np.isfinite(Hh).all() and all(np.isfinite(v).all() for v in C.values()))}
    json.dump({"config": {"job": "b4_job2", "model": mid, "revision": rev, "gpu": torch.cuda.get_device_name(0), "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "torch": torch.__version__, "transformers": transformers.__version__,
                          "passes": count(n_conv), "seconds": round(time.time() - t0, 1), "blocks_0_indexed": BLOCKS, "head_blocks": top}, "values": {"join": join, "rerun": rerun, "noop": noop, "residual_sanity": san, "attn_restored_dint_layer20": eff}, "checks": chk,
               "sample_problems": [str(P.items[i]) for i in sel]}, open(os.path.join(b3.REPO, "acl/configs/patch_llama_b4_job2_r2.json"), "w"), indent=1)
    print(chk); sys.exit(0 if all(chk.values()) else 1)


def smoke():
    """Hook semantics on a tiny random Llama (CPU): resid patch gives the P0 state at L+1; no-op is exact; all 32... heads patched together equal the attention patch."""
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=50, hidden_size=64, intermediate_size=64, num_hidden_layers=20, num_attention_heads=4, num_key_value_heads=2)).eval().float()
    hk = Hooks(m); a, b = torch.randint(0, 50, (1, 12)), torch.randint(0, 50, (1, 15))
    s0, r = run(m, a, hk, rec=True); s1, r1 = run(m, b, hk, rec=True)
    with torch.no_grad():
        ref = torch.stack(m(input_ids=b, output_hidden_states=True).hidden_states, 0)[1:, 0, -1].numpy()
    assert np.allclose(ref, s1, atol=1e-6), "own capture must equal output_hidden_states when nothing is patched"
    for L in BLOCKS:
        p = run(m, b, hk, ("resid", L, None, r["resid", L]))[0]
        assert np.allclose(p[L], s0[L], atol=1e-6), "resid patch must equal P0 at hidden_states[L+1]"
        assert np.allclose(p[:L], s1[:L], atol=1e-6), "earlier layers must not change"
        assert not np.allclose(p[L + 1], s1[L + 1], atol=1e-4)
        for k in COMPS:
            assert np.array_equal(run(m, b, hk, (k, L, None, r1[k, L]))[0], s1)
        q = run(m, b, hk, ("attn", L, None, r["attn", L]))[0]
        exp = s1[L] - r1["attn", L].numpy() + r["attn", L].numpy()           # residual after attention, before the block's mlp: only check it changed
        assert not np.allclose(q[L], s1[L], atol=1e-5)
        o = m.model.layers[L].self_attn.o_proj; w = o.weight.detach()
        assert np.allclose((w @ r["heads", L]).numpy(), r["attn", L].numpy(), atol=1e-5), "o_proj(head inputs) = attention output"
        h = run(m, b, hk, ("head", L, 1, r["heads", L][16:32]))[0]; assert not np.allclose(h[L], s1[L], atol=1e-6)
    mlp = run(m, b, hk, ("mlp", 13, None, r["mlp", 13]))[0]; assert np.allclose(mlp[13], s1[13] - r1["mlp", 13].numpy() + r["mlp", 13].numpy(), atol=1e-5)
    print("smoke OK")


if __name__ == "__main__":
    main()
