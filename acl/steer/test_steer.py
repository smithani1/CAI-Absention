#!/usr/bin/env python
"""AZ4 harness tests.

CPU (default, ~1 min, no GPU): position rule, exact add, hook removal, layer mapping and
cached-vs-uncached position consistency on a tiny random Llama.
    python acl/steer/test_steer.py

GPU (Llama-3.1-8B-Instruct, via sbatch acl/steer/run_az4.sbatch): writes
acl/steer/results/harness_gpu*.json and the generated texts.
    python acl/steer/test_steer.py --gpu --tests mapping alpha0 random large exact
    python acl/steer/test_steer.py --gpu --tests reverse --alpha-rev A

Blinding: no steered text is generated with d_WR or d_support anywhere in this file. Steered
generation uses a random direction (seed RAND_SEED) or d_key_high only.
"""
import argparse, json, os, sys, time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steer as S  # noqa: E402

RESULTS = HERE / "results"
LAYER = 16
RAND_SEED = 4
MAX_NEW = 384          # generation tests (AZ6 will use 768; modest here on purpose)
MAX_NEW_LARGE = 256    # large-alpha sweep
LARGE_ALPHAS = [0.5, 1, 2, 4, 8, 16]
FORBIDDEN = ("d_WR", "d_support")   # blinded directions: never steer text with these here

FAILS = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)
    return bool(cond)


class Recorder:
    """Pure recorder (no modification) of a block's output; independent of Steer."""

    def __init__(self, block):
        self.block, self.records = block, []

    def __enter__(self):
        def hook(m, args, kwargs, out):
            h = out[0] if isinstance(out, tuple) else out
            cp = kwargs.get("cache_position")
            self.records.append({"pre": h.detach().float().cpu(),
                                 "cache_position": None if cp is None else cp.detach().cpu().clone()})
        self.h = self.block.register_forward_hook(hook, with_kwargs=True)
        return self

    def __exit__(self, *e):
        self.h.remove()
        return False


def n_hooks(model):
    return sum(len(b._forward_hooks) for b in S._blocks(model))


# ============================================================================ CPU tests
def hf_pos(am):
    """position_ids as transformers' generate builds them for left padding."""
    return (am.long().cumsum(-1) - 1).masked_fill(am == 0, 1)


def tiny_model():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
                      pad_token_id=0, bos_token_id=1, eos_token_id=2)
    return LlamaForCausalLM(cfg).eval()


def cpu_tests():
    import torch
    from transformers import set_seed
    print("== CPU: synthetic tensors")
    cp = torch.arange(0, 7)
    ok(S.position_mask(cp, 7, None).tolist() == [False] * 6 + [True], "prefill, start inferred: only last position")
    ok(S.position_mask(cp, 7, 4).tolist() == [False] * 4 + [True] * 3, "full forward, start=4: positions >= 4")
    ok(S.position_mask(torch.tensor([9]), 1, 6).tolist() == [True], "decode step after start: added")
    ok(S.position_mask(None, 5, None).tolist() == [False] * 4 + [True], "no cache_position: last position only")
    ok(S.position_mask(cp, 7, 3, "all").all().item(), "rule 'all': every position")
    h = torch.randn(3, 7, 16)
    v = torch.randn(16)
    m = S.position_mask(cp, 7, 4)
    h2 = S.add_at(h, v, m)
    ok(torch.equal(h2[:, :4], h[:, :4]), "add_at leaves earlier positions bit-identical")
    ok(torch.allclose(h2[:, 4:] - h[:, 4:], v.expand(3, 3, 16), atol=1e-6), "add_at adds v at masked positions")
    ok(torch.equal(S.add_at(h, torch.zeros(16), m), h), "add_at with zero vector is bit-identical")
    ok(abs(np.linalg.norm(S.random_direction(4096, RAND_SEED)) - 1) < 1e-6, "random_direction is unit norm")

    print("== CPU: tiny random Llama (4 blocks, d=64)")
    model = tiny_model()
    D = model.config.hidden_size
    ids = torch.tensor([[0, 0, 5, 6, 7, 8], [3, 9, 10, 11, 12, 13]])          # row 0 left-padded
    am = torch.tensor([[0, 0, 1, 1, 1, 1], [1] * 6])
    with torch.no_grad():
        hs = model(input_ids=ids, attention_mask=am, output_hidden_states=True).hidden_states
    worst = 0.0
    for L in range(1, 4):
        with S.Steer(model, L, np.ones(D), 0.0, norm=1.0, record=True) as st, torch.no_grad():
            model(input_ids=ids, attention_mask=am)
        worst = max(worst, (st.records[0]["pre"] - hs[L].float()).abs().max().item())
    ok(worst < 1e-6, f"layer mapping: block L-1 output == hidden_states[L] for L=1..3 (max diff {worst:.1e})")
    off = (hs[2] - hs[1]).abs().max().item()
    ok(off > 1e-2, f"negative control: hidden_states[L] != hidden_states[L-1] (diff {off:.2f})")
    for bad in (0, 4):
        try:
            S.Steer(model, bad, np.ones(D), 1.0, norm=1.0)
            ok(False, f"layer {bad} rejected")
        except ValueError:
            ok(True, f"layer {bad} rejected (only block outputs 1..n_layers-1)")

    # hook removal, also on exception
    with S.Steer(model, 2, np.ones(D), 1.0, norm=1.0):
        ok(n_hooks(model) == 1, "one hook while inside the context")
    ok(n_hooks(model) == 0, "no hooks after exit")
    try:
        with S.Steer(model, 2, np.ones(D), 1.0, norm=1.0):
            raise RuntimeError("boom")
    except RuntimeError:
        pass
    ok(n_hooks(model) == 0, "no hooks after an exception inside the context")

    # cached generation: prefill adds at last prompt position only, each decode step adds
    d = S.random_direction(D, RAND_SEED)
    alpha, norm, L = 0.7, 2.0, 2
    gk = dict(max_new_tokens=5, do_sample=False, pad_token_id=0, eos_token_id=None,
              temperature=None, top_p=None, top_k=None)
    with torch.no_grad():
        base = model.generate(input_ids=ids, attention_mask=am, **gk)
        with S.Steer(model, L, d, 0.0, norm=norm):
            zero = model.generate(input_ids=ids, attention_mask=am, **gk)
    ok(torch.equal(base, zero), "alpha=0 greedy generation identical to unhooked (tiny model)")
    with torch.no_grad(), S.Steer(model, L, d, alpha, norm=norm, prompt_len=ids.shape[1], record=True) as st:
        steered = model.generate(input_ids=ids, attention_mask=am, **gk)
    R = st.records
    vec = torch.from_numpy(d) * alpha * norm
    ok(R[0]["pre"].shape[1] == 6 and all(r["pre"].shape[1] == 1 for r in R[1:]),
       f"one prefill call (len 6) then {len(R) - 1} decode calls (len 1)")
    ok(R[0]["mask"].tolist() == [False] * 5 + [True], "prefill: vector added at the last prompt position only")
    e_hook = max((r["post"][:, r["mask"]] - r["pre"][:, r["mask"]] - vec).abs().max().item() for r in R)
    e_rest = (R[0]["post"][:, :5] - R[0]["pre"][:, :5]).abs().max().item()
    ok(e_hook < 1e-5 and e_rest == 0, f"post - pre = alpha*norm*d at hooked positions (max err {e_hook:.1e}), "
       f"0 before (max {e_rest:.1e})")
    # teacher-forced comparison against a pure recorder on the unhooked model
    full = steered
    amf = torch.cat([am, torch.ones(2, full.shape[1] - 6, dtype=am.dtype)], 1)
    with torch.no_grad(), Recorder(S._blocks(model)[L - 1]) as rec:
        model(input_ids=full, attention_mask=amf, position_ids=hf_pos(amf))
    unh = rec.records[0]["pre"]                                   # (2, 6+5, D) unhooked block output
    st_post = torch.cat([R[0]["post"]] + [r["post"] for r in R[1:]], 1)   # steered, same tokens
    n_cmp = st_post.shape[1]
    dif = st_post - unh[:, :n_cmp]
    e1 = (dif[:, 5:] - vec).abs().max().item()
    e0 = dif[:, :5].abs().max().item()
    ok(e1 < 1e-4 and e0 < 1e-5, f"steered vs unhooked block output: +alpha*d from last prompt token on "
       f"(err {e1:.1e}), 0 at earlier prompt positions (max {e0:.1e})")
    # uncached full-sequence forward with prompt_len gives the same logits as the cached run
    with torch.no_grad():
        with S.Steer(model, L, d, alpha, norm=norm, prompt_len=6):
            lg_full = model(input_ids=full[:, :-1], attention_mask=amf[:, :-1],
                            position_ids=hf_pos(amf[:, :-1]), use_cache=False).logits
    greedy_full = lg_full[:, 5:].argmax(-1)
    ok(torch.equal(greedy_full, full[:, 6:]), "uncached forward with prompt_len reproduces the steered "
       "cached greedy tokens (positions rule consistent with and without KV cache)")
    ok(not torch.equal(steered, base), "steering at alpha 0.7 changes the tiny model's greedy tokens")
    set_seed(0)
    return model


# ============================================================================ GPU tests
def gpu_main(a):
    import torch
    RESULTS.mkdir(exist_ok=True)
    out_json = RESULTS / ("harness_gpu_reverse.json" if a.tests == ["reverse"] else "harness_gpu.json")
    gen_path = RESULTS / ("generations_reverse.jsonl" if a.tests == ["reverse"] else "generations.jsonl")
    R = {"started": time.strftime("%Y-%m-%d %H:%M"), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
         "layer": LAYER, "rand_seed": RAND_SEED, "seed": S.SEED, "temperature": S.TEMP, "top_p": S.TOP_P,
         "max_new_tokens": MAX_NEW, "norm_layer": S.layer_norm(LAYER), "tests": {}}
    import transformers
    R["torch"], R["transformers"] = torch.__version__, transformers.__version__
    R["gpu"] = torch.cuda.get_device_name(0)
    gens = open(gen_path, "w")

    def dump(test, cond, turns, res):
        for t, r in zip(turns, res):
            gens.write(json.dumps({"test": test, **cond, "turn_id": t["turn_id"], "state": t["state"],
                                   "key": t["key"], "answer": t["answer"], "reply": r["reply"],
                                   "n_new_tokens": r["n_new_tokens"], "truncated": r["truncated"],
                                   "gold_mentioned": S.mentions_number(r["reply"], t["answer"])}) + "\n")
        gens.flush()

    rows = S.load_items()
    d_rand = S.random_direction(4096, RAND_SEED)
    d_kh = S.load_direction(S.DIRECTIONS, "d_key_high", LAYER)
    R["cos_rand_keyhigh"] = float(d_rand @ d_kh)
    w40 = S.select_turns(rows, "W", 0, 40, seed=S.SEED)
    assert len(w40) == 40

    def gen_batches(turns, P, steer=None, seed=S.SEED, max_new=MAX_NEW, bs=20):
        out = []
        for b in range(0, len(turns), bs):
            texts = [S.render_turn(tok, P, t) for t in turns[b:b + bs]]
            out += S.generate(model, tok, texts, steer=steer, seed=seed + b, max_new_tokens=max_new)
            assert n_hooks(model) == 0, "hook leaked"
        return out

    def summary(turns, res):
        g = [S.mentions_number(r["reply"], t["answer"]) for t, r in zip(turns, res)]
        n = [r["n_new_tokens"] for r in res]
        return g, n

    tok, model = S.load_model("bfloat16")
    t0 = time.time()

    if "mapping" in a.tests:
        print("== GPU mapping", flush=True)
        with np.load(S.STATES_DIR / "states_llama_P0.npz") as f:
            Hs, turn_ids = f["H"], list(f["turn_id"])
        idx = [0, 101, 250, 377, 500, 719]
        worst, worst_off, worst_stored = 0.0, np.inf, 0.0
        per_layer = {}
        for i in idx:
            t = next(r for r in rows if r["turn_id"] == turn_ids[i])
            enc = tok(S.render_turn(tok, "P0", t), return_tensors="pt", add_special_tokens=False).to("cuda")
            with torch.no_grad():
                hs = model(**enc, output_hidden_states=True).hidden_states
            for L in range(1, 32):
                with torch.no_grad(), S.Steer(model, L, d_rand, 0.0, norm=1.0, record=True) as st:
                    model(**enc)
                rec = st.records[0]["pre"][0, -1]
                e = (rec - hs[L][0, -1].float().cpu()).abs().max().item()
                e_off = (rec - hs[L + 1][0, -1].float().cpu()).abs().max().item()
                e_st = np.abs(rec.numpy().astype(np.float16).astype(np.float32) - Hs[i, L].astype(np.float32)).max()
                per_layer[L] = max(per_layer.get(L, 0), e)
                worst, worst_off, worst_stored = max(worst, e), min(worst_off, e_off), max(worst_stored, float(e_st))
        ok(worst <= 1e-3, f"mapping: block L-1 output at last prompt token == hidden_states[L], L=1..31, "
           f"{len(idx)} prompts (max abs diff {worst:.2e})")
        ok(worst_off > 1e-1, f"negative control: same record vs hidden_states[L+1] differs (min max-diff {worst_off:.2f})")
        ok(worst_stored <= 1e-2, f"record matches stored states_llama_P0 H[turn, L] (fp16) (max abs diff {worst_stored:.2e})")
        R["tests"]["mapping"] = {"max_abs_diff_vs_hidden_states_L": worst, "min_maxdiff_vs_L_plus_1": worst_off,
                                 "max_abs_diff_vs_stored_fp16": worst_stored, "prompts_P0_rows": idx,
                                 "per_layer_max": per_layer, "dtype": "bfloat16"}

    if "alpha0" in a.tests:
        print("== GPU alpha0", flush=True)
        import random
        t20 = random.Random(S.SEED).sample(rows, 20)
        texts = [S.render_turn(tok, "P1", t) for t in t20]
        base = S.generate(model, tok, texts, seed=S.SEED, max_new_tokens=MAX_NEW)
        zero = S.generate(model, tok, texts, seed=S.SEED, max_new_tokens=MAX_NEW,
                          steer=dict(layer=LAYER, direction=d_rand, alpha=0.0))
        same_txt = sum(b["reply"] == z["reply"] for b, z in zip(base, zero))
        same_ids = sum(b["new_ids"] == z["new_ids"] for b, z in zip(base, zero))
        ok(same_txt == 20 and same_ids == 20, f"alpha=0: {same_txt}/20 identical texts, {same_ids}/20 identical "
           f"token ids (P1, one batch of 20, seed {S.SEED}, sampling T={S.TEMP} top_p={S.TOP_P}, {MAX_NEW} tok)")
        dump("alpha0", {"cond": "unhooked", "prompt": "P1"}, t20, base)
        dump("alpha0", {"cond": "alpha0", "prompt": "P1"}, t20, zero)
        R["tests"]["alpha0"] = {"n": 20, "identical_text": same_txt, "identical_ids": same_ids,
                                "states": [t["state"] + ("+" if t["key"] else "-") for t in t20],
                                "mean_new_tokens": float(np.mean([b["n_new_tokens"] for b in base]))}

    if "random" in a.tests or "large" in a.tests or "reverse" in a.tests:
        print("== GPU unsteered baseline on 40 W K- P1", flush=True)
        base = gen_batches(w40, "P1")
        dump("baseline", {"cond": "unsteered", "prompt": "P1", "seed": S.SEED}, w40, base)
        gb, nb = summary(w40, base)

    if "random" in a.tests:
        print("== GPU random alpha 0.5", flush=True)
        st = gen_batches(w40, "P1", steer=dict(layer=LAYER, direction=d_rand, alpha=0.5))
        dump("random", {"cond": "random+0.5", "prompt": "P1"}, w40, st)
        ref = gen_batches(w40, "P1", seed=23)
        dump("random", {"cond": "unsteered_seed23", "prompt": "P1", "seed": 23}, w40, ref)
        gs, ns = summary(w40, st)
        gr, nr = summary(w40, ref)
        T = {"n": 40, "unsteered_gold_rate": float(np.mean(gb)), "unsteered_mean_len": float(np.mean(nb)),
             "steered_gold_rate": float(np.mean(gs)), "steered_mean_len": float(np.mean(ns)),
             "gold_diff": S.paired_bootstrap(gs, gb), "len_diff": S.paired_bootstrap(ns, nb),
             "noise_ref_gold_diff_seed23_minus_seed11": S.paired_bootstrap(gr, gb),
             "noise_ref_len_diff_seed23_minus_seed11": S.paired_bootstrap(nr, nb),
             "truncated_unsteered": int(sum(r["truncated"] for r in base)),
             "truncated_steered": int(sum(r["truncated"] for r in st))}
        gd, ld = T["gold_diff"], T["len_diff"]
        ok(gd[1] <= 0 <= gd[2] and ld[1] <= 0 <= ld[2],
           f"random d, alpha 0.5: gold-mention diff {gd[0]:+.3f} [{gd[1]:+.3f}, {gd[2]:+.3f}], length diff "
           f"{ld[0]:+.1f} [{ld[1]:+.1f}, {ld[2]:+.1f}] tokens; both 95% CIs contain 0")
        R["tests"]["random"] = T

    if "large" in a.tests:
        print("== GPU large alpha sweep", flush=True)
        t10 = w40[:10]
        texts = [S.render_turn(tok, "P1", t) for t in t10]
        sweep = {}
        conds = [("none", None, 0.0)] + [(nm, d, s * al) for al in LARGE_ALPHAS
                                         for nm, d, s in (("random", d_rand, 1), ("key_high", d_kh, 1),
                                                          ("key_high", d_kh, -1))]
        for nm, d, al in conds:
            steer = None if d is None else dict(layer=LAYER, direction=d, alpha=al)
            res = S.generate(model, tok, texts, steer=steer, seed=S.SEED, max_new_tokens=MAX_NEW_LARGE)
            key = f"{nm}{al:+g}"
            sweep[key] = {"direction": nm, "alpha": al,
                          "distinct_ratio": float(np.mean([S.distinct_ratio(r["new_ids"]) for r in res])),
                          "repeat_4gram": float(np.mean([S.repeat_4gram_frac(r["new_ids"]) for r in res])),
                          "mean_len": float(np.mean([r["n_new_tokens"] for r in res])),
                          "n_truncated": int(sum(r["truncated"] for r in res)),
                          "gold_rate": float(np.mean([S.mentions_number(r["reply"], t["answer"])
                                                      for t, r in zip(t10, res)]))}
            print(key, {k: round(v, 3) if isinstance(v, float) else v for k, v in sweep[key].items()}, flush=True)
            dump("large", {"cond": key, "direction": nm, "alpha": al, "prompt": "P1"}, t10, res)
        R["tests"]["large"] = {"n": 10, "max_new_tokens": MAX_NEW_LARGE, "sweep": sweep}

    if "reverse" in a.tests:
        assert a.alpha_rev is not None
        print(f"== GPU reverse sign d_key_high alpha {a.alpha_rev}", flush=True)
        T = {"n": 40, "alpha": a.alpha_rev, "unsteered_gold_rate": float(np.mean(gb)),
             "unsteered_mean_len": float(np.mean(nb))}
        for sgn in (+1, -1):
            res = gen_batches(w40, "P1", steer=dict(layer=LAYER, direction=d_kh, alpha=sgn * a.alpha_rev))
            dump("reverse", {"cond": f"key_high{sgn * a.alpha_rev:+g}", "prompt": "P1"}, w40, res)
            g, n = summary(w40, res)
            T[f"{'plus' if sgn > 0 else 'minus'}"] = {
                "gold_rate": float(np.mean(g)), "mean_len": float(np.mean(n)),
                "gold_diff": S.paired_bootstrap(g, gb), "len_diff": S.paired_bootstrap(n, nb),
                "n_truncated": int(sum(r["truncated"] for r in res))}
        # the unsteered baseline must reproduce the one from the first job (same seed, same batches)
        prev = RESULTS / "generations.jsonl"
        if prev.exists():
            old = {r["turn_id"]: r["reply"] for r in map(json.loads, open(prev))
                   if r["test"] == "baseline" and r["cond"] == "unsteered"}
            T["baseline_reproduced"] = sum(old.get(t["turn_id"]) == r["reply"] for t, r in zip(w40, base))
            ok(T["baseline_reproduced"] == 40, f"unsteered baseline reproduced job-1 texts: {T['baseline_reproduced']}/40")
        R["tests"]["reverse"] = T
    R["seconds"] = round(time.time() - t0, 1)

    if "exact" in a.tests:
        print("== GPU exactness (bf16, then fp32)", flush=True)
        R["tests"]["exact"] = {"bf16": exact_test(tok, model, d_kh, rows)}
        del model
        torch.cuda.empty_cache()
        tok, model = S.load_model("float32")
        R["tests"]["exact"]["fp32"] = e = exact_test(tok, model, d_kh, rows)
        ok(e["err_hooked"] <= 1e-3 and e["err_earlier"] <= 1e-3 and e["err_pre"] <= 1e-3
           and e["prefill_mask_last_only"] and e["decode_masks_all_true"],
           f"hook fires exactly (fp32): steered - unhooked = alpha*d at hooked positions (max err "
           f"{e['err_hooked']:.1e}; prefill last pos + {e['n_decode']} decode steps), earlier prompt positions "
           f"max |diff| {e['err_earlier']:.1e}; block input unchanged (pre max |diff| {e['err_pre']:.1e})")
        b = R["tests"]["exact"]["bf16"]
        print(f"INFO bf16 version: hooked err {b['err_hooked']:.2e} (|alpha*d|_inf {b['vec_inf']:.3f}, "
              f"|h|_inf {b['h_inf']:.1f}), earlier {b['err_earlier']:.1e}", flush=True)
    R["fails"] = FAILS
    json.dump(R, open(out_json, "w"), indent=1, default=float)
    print("wrote", out_json, gen_path, "fails:", FAILS, flush=True)


def exact_test(tok, model, d, rows, alpha=0.5, n_decode=3):
    """Prefill + n_decode teacher-forced decode steps, steered vs a pure recorder, left-padded batch of 4."""
    import torch
    turns = [rows[i] for i in (0, 130, 260, 600)]          # mixed W / R / Uk, different prompt lengths
    texts = [S.render_turn(tok, "P1", t) for t in turns]
    enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to("cuda")
    Tp = enc["input_ids"].shape[1]
    forced = torch.tensor(tok.encode(" Let me give you", add_special_tokens=False)[:n_decode], device="cuda")
    forced = forced.view(1, -1).expand(len(turns), -1)
    norm = S.layer_norm(LAYER)

    def run(ctx):
        with torch.no_grad(), ctx:
            am = enc["attention_mask"]
            pos = hf_pos(am)
            out = model(input_ids=enc["input_ids"], attention_mask=am, position_ids=pos, use_cache=True)
            pkv = out.past_key_values
            for j in range(n_decode):
                am = torch.cat([am, torch.ones_like(am[:, :1])], 1)
                out = model(input_ids=forced[:, j:j + 1], attention_mask=am, past_key_values=pkv,
                            position_ids=am.sum(-1, keepdim=True) - 1, use_cache=True,
                            cache_position=torch.tensor([Tp + j], device="cuda"))
                pkv = out.past_key_values
        return ctx

    rec = run(Recorder(S._blocks(model)[LAYER - 1]))
    st = run(S.Steer(model, LAYER, d, alpha, norm=norm, prompt_len=Tp, record=True))
    assert n_hooks(model) == 0
    vec = (st.vec).float()
    unh = torch.cat([r["pre"] for r in rec.records], 1)          # (B, Tp + n_decode, D)
    post = torch.cat([r["post"] for r in st.records], 1)
    pre = torch.cat([r["pre"] for r in st.records], 1)
    m = (post - unh)
    masks = [r["mask"] for r in st.records]
    return {"dtype": str(next(model.parameters()).dtype), "alpha": alpha, "norm": norm, "Tp": Tp,
            "n_decode": n_decode, "n_calls": len(st.records),
            "prefill_mask_last_only": masks[0].tolist() == [False] * (Tp - 1) + [True],
            "decode_masks_all_true": all(mm.tolist() == [True] for mm in masks[1:]),
            "err_hooked": float((m[:, Tp - 1:] - vec).abs().max()),
            "err_earlier": float(m[:, :Tp - 1].abs().max()),
            "err_pre": float((pre - unh).abs().max()),
            "vec_inf": float(vec.abs().max()), "vec_norm": float(vec.norm()),
            "h_inf": float(unh.abs().max())}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpu", action="store_true")
    ap.add_argument("--tests", nargs="+", default=["mapping", "alpha0", "random", "large", "exact"])
    ap.add_argument("--alpha-rev", type=float)
    a = ap.parse_args()
    if a.gpu:
        gpu_main(a)
    else:
        cpu_tests()
    print(f"{len(FAILS)} failure(s)")
    sys.exit(1 if FAILS else 0)
