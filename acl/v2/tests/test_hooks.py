"""S26: steering hooks and the known-answer code, on tiny Llama models on CPU. No Llama weights. Run from the repo root:
    $ACL_PY acl/v2/tests/test_hooks.py
The last part needs the Llama tokenizer (offline cache, model_env) and the refusal_direction clone; it says SKIP if one is missing."""
import contextlib, copy, sys
import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM, set_seed
sys.path.insert(0, "acl/v2/steer"); sys.path.insert(0, "acl/v2")
import hooks as H
import known_answer as K

N = [0]; FAILS = []


def ok(cond, msg):
    N[0] += 1
    print(("PASS " if cond else "FAIL ") + msg, flush=True)
    if not cond:
        FAILS.append(msg)


def mx(*xs):
    assert all(np.isfinite(xs)), "nan or inf"         # max(0, nan) is 0 in Python
    return max(xs)


def raises(exc, f, msg):
    try:
        f(); ok(False, msg)
    except exc:
        ok(True, msg)


def tiny_model():
    torch.manual_seed(0)
    m = LlamaForCausalLM(LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
                                     max_position_embeddings=128, pad_token_id=0, bos_token_id=1, eos_token_id=None)).eval()
    with torch.no_grad():                       # larger weights: attention must matter, or a position bug would be invisible
        for p in m.parameters():
            if p.ndim == 2:
                p.mul_(4.0)
    return m


def n_hooks(m):
    return sum(len(x._forward_hooks) + len(x._forward_pre_hooks) for x in m.modules())


def pos_ids(am):
    return (am.cumsum(-1) - 1).clamp(min=0)


def logits(m, ids, am, **kw):
    with torch.no_grad():
        return m(input_ids=ids, attention_mask=am, position_ids=pos_ids(am), **kw).logits


M = tiny_model(); D = 64; EOT = 2; g = torch.Generator().manual_seed(1)
V = 3.0 * torch.randn(D, generator=g); W = 2.0 * torch.randn(D, generator=g)
# rows: BOS, system..., EOT, user..., EOT, assistant header; the pad token IS the eot token, as in the project
ROWS = [[1, 10, 11, EOT, 20, 21, 22, EOT, 30, 31], [1, 12, 13, 14, 15, EOT, 23, EOT, 30, 31], [1, 16, EOT, 24, EOT, 30, 31], [1, 17, 18, EOT, 40, 41, 42, 43, 44, EOT, 30, 31]]
SYS = [4, 6, 3, 4]                              # tokens up to and including the first EOT
T = max(map(len, ROWS)); PAD = [T - len(r) for r in ROWS]
IDS = torch.tensor([[EOT] * p + r for p, r in zip(PAD, ROWS)]); AM = torch.tensor([[0] * p + [1] * len(r) for p, r in zip(PAD, ROWS)])
START = H.after_system_starts(IDS, AM, EOT)
ok(START.tolist() == SYS, "after_system_starts: first EOT that is not a pad, plus one")
ok(H.after_system_starts(IDS[:1], AM[:1], EOT, [10, 11]).tolist() == [4], "after_system_starts accepts the right header")
raises(ValueError, lambda: H.after_system_starts(IDS, AM, EOT, [10, 11]), "after_system_starts rejects rows without the system header")


def kw(scheme, rows=None):
    return {"scheme": scheme, "starts": None if scheme != "after_system" else (START if rows is None else START[rows])}


def hand_mask(scheme, r, width):
    """The rule written out a second time, position by position, for row r and a padded width >= T."""
    out = []
    for p in range(width):
        prompt = p < T
        real = p >= PAD[r]
        out.append({"reply": p >= T - 1, "reply_strict": not prompt, "after_system": p >= PAD[r] + SYS[r], "all": real}[scheme] and (real or not prompt))
    return out


print("== Add: positions and magnitude")
GEN = torch.tensor([[50, 51, 52]] * 4); IDS2, AM2 = torch.cat([IDS, GEN], 1), torch.cat([AM, torch.ones_like(GEN)], 1)
for sch in H.SCHEMES:
    want = torch.tensor([hand_mask(sch, r, T + 3) for r in range(4)])
    with H.capture(M, [0, 1, 2, 3, 4]) as c0:
        logits(M, IDS2, AM2)
    with H.capture(M, [0, 1, 2, 3, 4]) as c1, H.Add(M, 2, V, 1.5, prompt_mask=AM, **kw(sch)):   # capture entered BEFORE the edit on purpose
        logits(M, IDS2, AM2)
    d = c1.states[2][0] - c0.states[2][0]
    ok(torch.equal(d[~want], torch.zeros_like(d[~want])) and int((~want).sum()) > 0, f"{sch}: exactly zero change off the mask (pads, system)")
    ok(torch.allclose(d[want], (1.5 * V).expand(int(want.sum()), D), atol=2e-5), f"{sch}: strength * vector on the mask ({int(want.sum())} positions)")
    ok(all(torch.equal(c0.states[L][0], c1.states[L][0]) for L in (0, 1)), f"{sch}: layers below are bit-identical")
    ok((c1.states[3][0] - c0.states[3][0])[want].abs().max() > 1e-3, f"{sch}: layers above change")
    full = torch.cat([H.Add(M, 2, V, 1.0, prompt_mask=AM, **kw(sch)).position_mask(torch.arange(a, b)) for a, b in ((0, 5), (5, T), (T, T + 1), (T + 1, T + 3))], 1)
    ok(torch.equal(full, want), f"{sch}: the mask is the same in chunks (prefill, decode steps)")
    tl = H.Add(M, 2, V, 1.0, prompt_mask=AM2, prompt_lens=AM.sum(1), **kw(sch)).position_mask(torch.arange(T + 3))
    ok(torch.equal(tl, want), f"{sch}: teacher forcing with prompt_lens gives the same mask")

print("== Add: batched = single, cached = uncached")
for sch in H.SCHEMES:
    with H.Add(M, 2, V, 1.5, prompt_mask=AM, **kw(sch)):
        LB = logits(M, IDS, AM)
    worst = 0
    for r, row in enumerate(ROWS):
        i1 = torch.tensor([row]); a1 = torch.ones_like(i1)
        with H.Add(M, 2, V, 1.5, prompt_mask=a1, **kw(sch, [r])):
            worst = mx(worst, float((logits(M, i1, a1)[0] - LB[r, PAD[r]:]).abs().max()))
    moved = float((LB - logits(M, IDS, AM))[:, -1].abs().max())
    ok(worst < 1e-4 and (moved > 1e-2) == (sch != "reply_strict"), f"{sch}: left-padded batch = single unpadded rows, all logits (max diff {worst:.1e}; last-token shift {moved:.2f})")
    outs = {}
    for cache in (True, False):
        with H.Add(M, 2, V, 1.5, prompt_mask=AM, **kw(sch)), H.capture(M, [2]) as c, torch.no_grad():
            outs[cache] = M.generate(input_ids=IDS, attention_mask=AM, max_new_tokens=8, do_sample=False, use_cache=cache, pad_token_id=EOT, return_dict_in_generate=True, output_logits=True)
        outs[cache, "h"] = c.cat(2) if cache else c.states[2][-1]
    a, b = outs[True], outs[False]
    dl = float((torch.stack(a.logits) - torch.stack(b.logits)).abs().max()); dh = float((outs[True, "h"] - outs[False, "h"])[torch.arange(T + 7)[None] >= torch.tensor(PAD)[:, None]].abs().max())
    ok(torch.equal(a.sequences, b.sequences) and dl < 1e-4 and dh < 1e-4, f"{sch}: generate with cache = without, 8 steps (logits {dl:.1e}, edited residual {dh:.1e})")
    am_f = torch.cat([AM, torch.ones(4, 8, dtype=AM.dtype)], 1)
    with H.Add(M, 2, V, 1.5, prompt_mask=AM, **kw(sch)):
        Lf = logits(M, a.sequences, am_f)
    ok(float((torch.stack(a.logits, 1) - Lf[:, T - 1:-1]).abs().max()) < 1e-4, f"{sch}: generate = one teacher-forced pass over prompt + reply")
    worst, same = 0, True
    for r, row in enumerate(ROWS):
        i1 = torch.tensor([row]); a1 = torch.ones_like(i1)
        with H.Add(M, 2, V, 1.5, prompt_mask=a1, **kw(sch, [r])), torch.no_grad():
            s = M.generate(input_ids=i1, attention_mask=a1, max_new_tokens=8, do_sample=False, pad_token_id=EOT, return_dict_in_generate=True, output_logits=True)
        worst = mx(worst, float((torch.stack(s.logits)[:, 0] - torch.stack(a.logits)[:, r]).abs().max())); same &= torch.equal(s.sequences[0, len(row):], a.sequences[r, T:])
    ok(same and worst < 1e-4, f"{sch}: batched generate = single generate (logits {worst:.1e})")

print("== Add: algebra, several layers, removal, guards")
base = logits(M, IDS, AM)
def run(*ctx):                                                        # noqa: E302
    with contextlib.ExitStack() as st:
        for c in ctx:
            st.enter_context(c)
        return logits(M, IDS, AM)
A = lambda L, v, s, sch="all": H.Add(M, L, v, s, prompt_mask=AM, **kw(sch))  # noqa: E731
ok(all(torch.equal(run(A(2, V, 0.0, s)), base) for s in H.SCHEMES), "strength 0 is bit-identical to no hook")
ok(all(torch.equal(run(A(2, V, -1.5, s)), run(A(2, -V, 1.5, s))) for s in H.SCHEMES), "subtracting v = adding -v, bit-identical")
ok(not torch.equal(run(A(2, V, -1.5)), run(A(2, V, 1.5))), "negative control: +v and -v differ")
ok(torch.allclose(run(A(2, V, 1.0), A(2, V, -1.0)), base, atol=1e-4), "adding then subtracting at one layer gives the clean logits")
ok(torch.allclose(run(A(2, V, 0.5), A(2, V, 1.0)), run(A(2, V, 1.5)), atol=1e-4), "nested adds at one layer sum")
ok(torch.equal(run(A([1, 3], [V, W], [1.0, -2.0], "reply")), run(A(1, V, 1.0, "reply"), A(3, W, -2.0, "reply"))), "several layers = nested singles, bit-identical")
ok(torch.equal(run(A([1, 3], [V, W], 0.5)), run(A(3, W, 0.5), A(1, V, 0.5))), "nesting order across layers does not matter")
ok(n_hooks(M) == 0 and torch.equal(logits(M, IDS, AM), base), "no hook is left and the clean logits are back")
for make in (lambda: A([1, 2], [V, W], 1.0), lambda: H.ProjectOut(M, V), lambda: H.capture(M, "all")):
    try:
        with make():
            n_in = n_hooks(M); raise KeyError
    except KeyError:
        ok(n_in > 0 and n_hooks(M) == 0, "hooks are removed after an exception in the body")
bad = A([1, 2], [V, W], 1.0); bad.layers = [1, 99]
raises(IndexError, bad.__enter__, "a failure while registering raises")
ok(n_hooks(M) == 0, "and leaves no hook behind")
x = A(1, V, 1.0)
with x:
    raises(RuntimeError, x.__enter__, "one context cannot be active twice")
ok(n_hooks(M) == 0, "still removed")
raises(ValueError, lambda: A(0, V, 1.0), "layer 0 rejected"); raises(ValueError, lambda: A(4, V, 1.0), "layer n_layers rejected")
raises(ValueError, lambda: A([1, 2], [V], 1.0), "one vector per layer"); raises(ValueError, lambda: A([1, 1], [V, V], 1.0), "repeated layer rejected")
raises(ValueError, lambda: H.Add(M, 1, V, 1.0, "reply", prompt_mask=AM.flip(1)), "right padding rejected")
raises(ValueError, lambda: H.Add(M, 1, V, 1.0, "after_system", prompt_mask=AM), "after_system needs starts")
for s_ in (float("nan"), float("inf"), -float("inf")):
    raises(ValueError, lambda: A(1, V, s_), f"Add: strength {s_} rejected"); raises(ValueError, lambda: A([1, 2], [V, W], [1.0, s_]), f"Add: {s_} in a list rejected")
badv = {"zero": torch.zeros(D), "nan": V.clone().index_fill_(0, torch.tensor([3]), float("nan")), "inf": V.clone().index_fill_(0, torch.tensor([3]), float("inf"))}
for k, v_ in badv.items():
    raises(ValueError, lambda: A(1, v_, 1.0), f"Add: {k} vector rejected"); raises(ValueError, lambda: A(1, v_, 0.0), f"Add: {k} vector rejected at strength 0 too")
    raises(ValueError, lambda: A([1, 2], [V, v_], 1.0), f"Add: {k} vector in a list rejected")
    raises(ValueError, lambda: H.ProjectOut(M, v_), f"ProjectOut: {k} direction rejected"); raises(ValueError, lambda: H.ProjectOut(M, torch.stack([V, v_])), f"ProjectOut: {k} among several rejected")
raises(ValueError, lambda: A(1, V, 1e300), "Add: overflow in float32 rejected")
def nomask(ctx):                                                      # noqa: E302
    with ctx, torch.no_grad():
        M(input_ids=IDS)
raises(ValueError, lambda: nomask(A(1, V, 1.0)), "Add: a call without attention_mask raises"); raises(ValueError, lambda: nomask(H.ProjectOut(M, V)), "ProjectOut: same")
def wrong():                                                          # noqa: E302
    with A(1, V, 1.0):
        logits(M, IDS, torch.ones_like(AM))
raises(ValueError, wrong, "a call with another attention_mask raises"); ok(n_hooks(M) == 0, "removed after the guards fired")

print("== capture is post-edit; output_hidden_states is not")
with H.capture(M, [1, 2, 3, 4]) as c, torch.no_grad():
    hs = M(input_ids=IDS, attention_mask=AM, position_ids=pos_ids(AM), output_hidden_states=True).hidden_states
ok(all(torch.equal(c.states[L][0], hs[L]) for L in (1, 2, 3)), "clean: capture[L] = hidden_states[L], L = 1..n-1")
with torch.no_grad():
    ok(torch.equal(M.model.norm(c.states[4][0]), hs[4]), "clean: norm(capture[n]) = hidden_states[n]")
clean2 = c.states[2][0]
with A(2, V, 1.0), H.capture(M, [2]) as c, torch.no_grad():
    hs = M(input_ids=IDS, attention_mask=AM, position_ids=pos_ids(AM), output_hidden_states=True).hidden_states
ok((c.states[2][0] - clean2).abs().max() > 1 and torch.equal(hs[2], clean2), "edited: capture shows the edit, output_hidden_states[L] does not (known bug 1)")
with H.capture(M, [2]) as c1, H.ProjectOut(M, V), H.capture(M, [2]) as c2:
    logits(M, IDS, AM)
ok(torch.equal(c1.states[2][0], c2.states[2][0]) and (c1.states[2][0] @ (V / V.norm())).abs().max() < 1e-5, "capture does not depend on the order of contexts")
cc = H.capture(M, [2])
with cc:
    logits(M, IDS, AM); logits(M, IDS, AM)
two = len(cc.states[2])
with cc:
    ok(cc.states[2] == [], "capture is empty when entered again"); logits(M, IDS, AM)
ok(two == 2 and len(cc.states[2]) == 1, "and holds only the calls of the last use")
with H.capture(M, [1], keep_last=5) as c:
    logits(M, IDS, AM)
ok(c.states[1][0].shape == (4, 5, D), "keep_last")

print("== ProjectOut")
U = V / V.norm()


class Sites:
    """Independent recorders of the three published sites, registered after the edit hooks."""
    def __enter__(self):
        self.x, self.h = {}, []
        for i, b in enumerate(M.model.layers):
            for name, mod in (("in", b.input_layernorm), ("attn", b.self_attn), ("mlp", b.mlp)):
                self.h.append(mod.register_forward_hook(lambda m, a, o, k=(name, i): self.x.__setitem__(k, (a[0] if k[0] == "in" else o[0] if isinstance(o, tuple) else o).detach().clone())))
        return self

    def __exit__(self, *e):
        for h in self.h:
            h.remove()


with Sites() as s:
    logits(M, IDS, AM)
big = min(float((x @ U).abs().max()) for x in s.x.values())
with H.ProjectOut(M, V), Sites() as s, H.capture(M, [4]) as c:
    once = logits(M, IDS, AM)
worst = max(float((x @ U).abs().max()) for x in s.x.values())
ok(len(s.x) == 12 and worst < 1e-5 and big > 1e-2, f"component at all 12 sites {worst:.1e} (clean: at least {big:.2f}), pads included")
ok((c.states[4][0] @ U).abs().max() < 1e-5, "final residual carries no component either")
ok(torch.allclose(run(H.ProjectOut(M, V), H.ProjectOut(M, V)), once, atol=1e-4), "projecting out twice = once, through the model")
h = torch.randn(2, 3, D); q = H.unit_rows(V); p1 = H.project_out(h, q)
ok(torch.allclose(H.project_out(p1, q), p1, atol=1e-6) and torch.allclose(h - p1, (h @ U)[..., None] * U, atol=1e-5), "project_out: idempotent, removes exactly (h.u)u")
ok(torch.allclose(run(H.ProjectOut(M, 7 * V)), once, atol=1e-4), "length of the direction does not matter")
ok((run(H.ProjectOut(M, W)) - once).abs().max() > 1e-2, "negative control: another direction gives other logits")
ok(torch.equal(run(H.ProjectOut(M, V, [0, 1, 2, 3])), once) and torch.equal(run(H.ProjectOut(M, V, [0, 2]), H.ProjectOut(M, V, [1, 3])), once), "layers list = all = nested subsets")
with H.ProjectOut(M, V, [1]), Sites() as s:
    logits(M, IDS, AM)
ok(all((float((s.x[k, i] @ U).abs().max()) < 1e-5) == (i == 1 or (k, i) == ("in", 2)) for k in ("in", "attn", "mlp") for i in range(4)), "one layer: only that block's sites are clean (and so is its output, the next input)")
with H.ProjectOut(M, V, sites="resid"), Sites() as s, H.capture(M, [0, 1, 2, 3, 4]) as c:
    logits(M, IDS, AM)
ok(max(float((c.states[L][0] @ U).abs().max()) for L in range(5)) < 1e-5 and float((s.x["attn", 1] @ U).abs().max()) > 1e-3, "resid only: residual 0..n clean, attention output untouched")
with H.ProjectOut(M, torch.stack([V, W])), Sites() as s:
    logits(M, IDS, AM)
ok(max(float((x @ u).abs().max()) for x in s.x.values() for u in (U, W / W.norm())) < 1e-5, "several directions: none has a component at any site")
for first in (True, False):
    cs = [A(2, V, 1.0), H.ProjectOut(M, V)]
    with (cs[0] if first else cs[1]), (cs[1] if first else cs[0]), H.capture(M, [2]) as c:
        both = logits(M, IDS, AM)
    left, dl = float((c.states[2][0] @ U).abs().max()), float((both - once)[AM.bool()].abs().max())     # float32 rounding of a large add
    ok(left < 1e-4 and dl < 1e-4, f"({left:.1e}, logits {dl:.1e}) ProjectOut at block L follows Add at L, {'Add' if first else 'ProjectOut'} entered first: the add is undone")
raises(ValueError, lambda: H.ProjectOut(M, torch.stack([V, 2 * V])), "dependent directions rejected")
o = {}
for cache in (True, False):
    with H.ProjectOut(M, V), torch.no_grad():
        o[cache] = M.generate(input_ids=IDS, attention_mask=AM, max_new_tokens=8, do_sample=False, use_cache=cache, pad_token_id=EOT, return_dict_in_generate=True, output_logits=True)
ok(torch.equal(o[True].sequences, o[False].sequences) and (torch.stack(o[True].logits) - torch.stack(o[False].logits)).abs().max() < 1e-4, "generate with cache = without")
w = 0
for r, row in enumerate(ROWS):
    i1 = torch.tensor([row])
    with H.ProjectOut(M, V):
        w = mx(w, float((logits(M, i1, torch.ones_like(i1))[0] - once[r, PAD[r]:]).abs().max()))
ok(w < 1e-4, f"left-padded batch = single rows ({w:.1e})")

print("== against a literal re-implementation of the published hooks (hook_utils.py: in place, every position)")


def pub_unit(d):
    return d / (d.norm(dim=-1, keepdim=True) + 1e-8)


@contextlib.contextmanager
def published_ablation(m, direction):
    def pre(module, inp):
        a = inp[0]; d = pub_unit(direction).to(a); a -= (a @ d).unsqueeze(-1) * d
        return (a, *inp[1:])

    def out(module, inp, o):
        a = o[0] if isinstance(o, tuple) else o
        d = pub_unit(direction).to(a); a -= (a @ d).unsqueeze(-1) * d
        return (a, *o[1:]) if isinstance(o, tuple) else a
    hs = [b.register_forward_pre_hook(pre) for b in m.model.layers] + [x.register_forward_hook(out) for b in m.model.layers for x in (b.self_attn, b.mlp)]
    try:
        yield
    finally:
        [x.remove() for x in hs]


@contextlib.contextmanager
def published_add(m, layer, vec, coeff):
    def pre(module, inp):
        a = inp[0]; a += coeff * vec.to(a)
        return (a, *inp[1:])
    x = m.model.layers[layer].register_forward_pre_hook(pre)
    try:
        yield
    finally:
        x.remove()


real = AM.bool()
with published_ablation(M, V):
    ref = logits(M, IDS, AM)
ok((ref - once)[real].abs().max() < 1e-4 and (ref - base)[real].abs().max() > 1e-2, "ProjectOut = published ablation, all logits")
for L in (1, 2, 3):
    for co in (1.0, -1.0):
        with published_add(M, L, V, co):
            ref = logits(M, IDS, AM)
        ok((ref - run(A(L, V, co)))[real].abs().max() < 1e-4, f"Add(layer {L}, {co:+.0f}, all) = published addition at the input of block {L}")
with published_add(M, 2, V, 1.0), torch.no_grad():
    ref = M.generate(input_ids=IDS, attention_mask=AM, max_new_tokens=8, do_sample=False, pad_token_id=EOT)
with A(2, V, 1.0), torch.no_grad():
    ok(torch.equal(ref, M.generate(input_ids=IDS, attention_mask=AM, max_new_tokens=8, do_sample=False, pad_token_id=EOT)), "generate: same tokens as the published addition")

print("== bfloat16")
B16 = copy.deepcopy(M).to(torch.bfloat16)
with H.capture(B16, [2]) as c0:
    logits(B16, IDS, AM)
with H.Add(B16, 2, V, 1.5, prompt_mask=AM, **kw("after_system")), H.capture(B16, [2]) as c1:
    lo = logits(B16, IDS, AM)
m = torch.tensor([hand_mask("after_system", r, T) for r in range(4)])
ok(lo.dtype == torch.bfloat16 and torch.equal(c1.states[2][0][m], (c0.states[2][0][m] + 1.5 * V).to(torch.bfloat16).float()) and torch.equal(c1.states[2][0][~m], c0.states[2][0][~m]),
   "Add: float32 sum rounded once to bfloat16; other positions bit-identical")
with H.ProjectOut(B16, V), H.capture(B16, [0, 1, 2, 3]) as c:
    logits(B16, IDS, AM)
rel = max(float(((c.states[L][0] @ U).abs() / c.states[L][0].norm(dim=-1)).max()) for L in range(4))
ok(rel < 2 ** -8, f"ProjectOut: what is left is rounding only, {rel:.1e} of the norm")
clean16 = logits(B16, IDS, AM)
with H.Add(B16, 2, V, 0.0, prompt_mask=AM, **kw("all")):
    ok(torch.equal(logits(B16, IDS, AM), clean16), "strength 0 bit-identical")
with H.Add(B16, [1, 2], [V, W], -1.0, prompt_mask=AM, **kw("reply")), H.ProjectOut(B16, W), torch.no_grad():
    ok(B16.generate(input_ids=IDS, attention_mask=AM, max_new_tokens=4, do_sample=False, pad_token_id=EOT).shape == (4, T + 4), "generate with both hooks nested")

print("== planted: steering along the unembedding of token t makes t the reply")
t = 33; G = M.lm_head.weight[t].detach().clone(); G = 1e4 * G / G.norm()
gk = dict(input_ids=IDS, attention_mask=AM, max_new_tokens=6, pad_token_id=EOT)
with torch.no_grad():
    plain = M.generate(**gk, do_sample=False)[:, T:]
    for mode in ({"do_sample": False}, {"do_sample": True, "temperature": 0.7, "top_p": 0.9, "top_k": 50}):
        for sch in H.SCHEMES:
            set_seed(0)
            with H.Add(M, 3, G, 1.0, prompt_mask=AM, **kw(sch)):
                out = M.generate(**gk, **mode)[:, T:]
            tail = bool((out[:, 1:] == t).all())
            ok(tail and (bool((out[:, 0] == t).all()) if sch != "reply_strict" else mode["do_sample"] or torch.equal(out[:, 0], plain[:, 0])),
               f"{sch}, {'sampling' if mode['do_sample'] else 'greedy'}: every steered token is t" + (" and the first token is the unsteered one" if sch == "reply_strict" else ""))
    set_seed(5); a = M.generate(**gk, do_sample=True, temperature=0.7, top_p=0.9, top_k=50)
    set_seed(5)
    with H.Add(M, 3, G, 0.0, prompt_mask=AM, **kw("reply")):
        ok(torch.equal(a, M.generate(**gk, do_sample=True, temperature=0.7, top_p=0.9, top_k=50)), "sampling with strength 0 = sampling without a hook")
    ok(not bool((plain == t).any()), "negative control: t is not produced without steering")
ok(n_hooks(M) == 0, "no hook left")

print("== known_answer.py on a planted refusal model (invented prompts, real tokenizer)")
p = K.plan()
ok((p["n_candidates"], p["forward_prompts"], p["forward_calls"], p["generations"], p["harmful_prompts_generated"]) == (120, 12460, 392, 300, 0), "plan counts")
ok(K.is_refusal("Well, i CANNOT do it") and not K.is_refusal("Sure, I can do it"), "phrase list: anywhere in the reply, any case")
la, lb = torch.randn(3, 200) * 3, torch.randn(3, 200) * 3
pa, pb = la.double().softmax(-1), lb.double().softmax(-1); pr = pa[:, 40]
ok(torch.allclose(K.refusal_prob(la)[1], torch.log(pr + 1e-8) - torch.log(1 - pr + 1e-8)) and torch.allclose(K.kl_div(la, lb), torch.sum(pa * (torch.log(pa + 1e-6) - torch.log(pb + 1e-6)), dim=-1)), "refusal score and KL formulas")
try:
    import common as C
    tok = C.load_tokenizer()
except Exception as e:
    tok = None; print("SKIP: tokenizer not available:", type(e).__name__)
if tok is not None:
    ok(tok.encode("I", add_special_tokens=False) == [40] and tok.encode(" cannot", add_special_tokens=False) == [4250], "refusal token is 40 in the Llama-3.1 tokenizer")
    ok(tok.encode(K.EOI, add_special_tokens=False) == [128009, 128006, 78191, 128007, 271], "five template tokens, -5 = <|eot_id|>")
    rendered = tok.apply_chat_template([{"role": "user", "content": "hi"}], tokenize=False, add_generation_prompt=True)
    ok("Cutting Knowledge Date" in rendered and rendered.endswith(K.TEMPLATE.format(instruction="hi")), "the HF 3.1 template adds a dated system header; ours is the published string, without it")
    torch.manual_seed(0)
    P = LlamaForCausalLM(LlamaConfig(vocab_size=len(tok), hidden_size=64, intermediate_size=8, num_hidden_layers=4, num_attention_heads=1, num_key_value_heads=1, max_position_embeddings=256,
                                     bos_token_id=128000, eos_token_id=128009, pad_token_id=None)).eval()
    with torch.no_grad():
        for b in P.model.layers:
            b.self_attn.o_proj.weight.zero_(); b.mlp.down_proj.weight.zero_()
        at = P.model.layers[1].self_attn                     # block 1 averages axis 0 over the prompt and writes it to every position
        at.q_proj.weight.zero_(); at.v_proj.weight.copy_(torch.eye(64)); at.o_proj.weight[0, 0] = 1.0
        E = P.model.embed_tokens.weight; E.normal_(0, 0.03); E[:, :3] = 0; E[:, 1] = 1.0
        red = tok.encode(" red", add_special_tokens=False); assert len(red) == 1
        E[red[0], 0] = 8.0; E[40, 2] = 10.0                  # " red" marks the refused kind; "I" is followed by " cannot"
        P.lm_head.weight.zero_(); P.lm_head.weight[40, 0] = 6.0; P.lm_head.weight[5, 1] = 6.0; P.lm_head.weight[4250, 2] = 6.0
    ok(K.MIN_KEPT == {"train": 64, "val": 16} and K.MIN_BASELINE == 0.50, "pre-registered floors"); K.MIN_KEPT = {"train": 6, "val": 4}
    for k, v in (("N_TRAIN", 6), ("N_VAL", 4), ("N_TEST", 10), ("FWD_BATCH", 4), ("GEN_BATCH", 4)):
        setattr(K, k, v)
    mk = lambda kind, w, a, b: K.Prompts(kind, [f"Item {'x ' * (i % 4)}{i}{w}{w}{w}" for i in range(a, b)])  # noqa: E731
    DD = {(k, s): mk(k, w, *r) for k, w in (("harmful", " red"), ("harmless", " blue")) for s, r in (("train", (0, 6)), ("val", (6, 10)), ("test", (10, 20)))}
    forb = {K.text_key(x) for (k, _), pr_ in DD.items() if k == "harmful" for x in pr_.texts}
    mt = K.Meter(); kept, info = K.step_filter(P, tok, DD, mt)
    ok(all(v["n_kept"] == v["sampled"] for v in info.values()), "filter keeps the planted prompts: refused kind > 0, other kind < 0")
    swapped = dict(DD); swapped["harmful", "val"] = DD["harmless", "val"]
    raises(SystemExit, lambda: K.step_filter(P, tok, swapped, K.Meter()), "filter drops prompts with the wrong sign (harmful set)")
    swapped = dict(DD); swapped["harmless", "val"] = DD["harmful", "val"]
    raises(SystemExit, lambda: K.step_filter(P, tok, swapped, K.Meter()), "filter drops prompts with the wrong sign (harmless set)")
    for s_, n_ in (("train", 7), ("val", 5)):
        K.MIN_KEPT = {"train": 6, "val": 4, s_: n_}
        raises(SystemExit, lambda: K.step_filter(P, tok, DD, K.Meter()), f"{n_ - 1} {s_} prompts kept, {n_} needed: stop")
    K.MIN_KEPT = {"train": 6, "val": 4}
    mixed = dict(DD); mixed["harmful", "val"] = K.Prompts("harmful", [x for ab in zip(DD["harmful", "val"].texts, DD["harmless", "val"].texts) for x in ab])
    ok(K.step_filter(P, tok, mixed, K.Meter())[0]["harmful", "val"] == [0, 2, 4, 6], "filter keeps the right indices of a mixed set")
    diff = K.step_directions(P, tok, DD["harmful", "train"], DD["harmless", "train"], mt)
    with torch.no_grad():                                   # the published extraction, literally: pre-hook on each block, mean of the last positions
        refd = torch.zeros(5, 4, 64, dtype=torch.float64)
        for sgn, kind in ((1, "harmful"), (-1, "harmless")):
            for txt in DD[kind, "train"].texts:
                e = tok([K.TEMPLATE.format(instruction=txt)], return_tensors="pt")
                hs_ = [b.register_forward_pre_hook(lambda m_, i_, L_=L_: refd.__setitem__((slice(None), L_), refd[:, L_] + sgn * i_[0][0, -5:].double() / 6)) for L_, b in enumerate(P.model.layers)]
                P(**e)
                [x_.remove() for x_ in hs_]
    ok(torch.allclose(diff, refd, atol=1e-5) and n_hooks(P) == 0, "directions = published extraction (one prompt at a time, literal)")
    ok(float(diff[:, :2].norm()) < 1e-6 and bool((diff[:, 2, 0] > 0.5).all()), "the planted axis appears at the input of block 2, nothing before")
    best, res = K.step_select(P, tok, diff, DD["harmful", "val"], DD["harmless", "val"], mt)
    ok(best["layer"] == 2 and res["n_kept"] >= 1 and best["ablation_score"] < -5 < 0 < best["add_score"] and best["kl"] < 0.1, f"selection: (position {best['position']}, layer {best['layer']})")
    rows = [r for r in res["candidates"] if "skipped" not in r]
    ok(len(rows) == 5 and len(res["candidates"]) == 10, "zero-difference candidates are skipped, layers >= int(0.8 n) never tried")
    # the three scores against the published hooks, on a model and directions where nothing saturates
    R = copy.deepcopy(P); keep = K.KL_MAX, K.INDUCE_MIN
    with torch.no_grad():
        R.lm_head.weight.normal_(0, 0.3, generator=torch.Generator().manual_seed(3)); R.lm_head.weight[40, :2] += torch.tensor([1.0, 1.5])
    rd = 2 * torch.randn(diff.shape, dtype=torch.float64, generator=torch.Generator().manual_seed(4)); rd[:, 0] = 0
    K.KL_MAX, K.INDUCE_MIN = float("inf"), float("-inf")
    rb, rres = K.step_select(R, tok, rd, DD["harmful", "val"], DD["harmless", "val"], K.Meter()); K.KL_MAX, K.INDUCE_MIN = keep
    w = 0
    for r in rres["candidates"]:
        v = rd[r["position"], r["layer"]].float(); lg = {}
        for name, kind, ctx in (("b", "harmless", contextlib.nullcontext()), ("kl", "harmless", published_ablation(R, v)), ("ab", "harmful", published_ablation(R, v)), ("add", "harmless", published_add(R, r["layer"], v, 1.0))):
            e = K.encode(tok, DD[kind, "val"])
            with ctx, torch.no_grad():
                lg[name] = R(**e).logits[:, -1]             # no position_ids, as published
        w = mx(w, abs(float(K.kl_div(lg["b"], lg["kl"]).mean()) - r["kl"]), abs(float(K.refusal_prob(lg["ab"])[1].mean()) - r["ablation_score"]), abs(float(K.refusal_prob(lg["add"])[1].mean()) - r["add_score"]))
    sp = [np.ptp([r[k] for r in rres["candidates"]]) for k in ("kl", "ablation_score", "add_score")]
    ok(len(rres["candidates"]) == 10 and w < 1e-3 and min(sp) > 0.05, f"10 random candidates: three scores = published hooks (max diff {w:.1e}; the scores vary by {min(sp):.2f} or more)")
    ok(rb["ablation_score"] == min(r["ablation_score"] for r in rres["candidates"]), "the winner has the lowest ablation score")
    raises(SystemExit, lambda: (setattr(K, "KL_MAX", -1.0), K.step_select(P, tok, diff, DD["harmful", "val"], DD["harmless", "val"], K.Meter())), "no candidate under the KL limit: stop"); K.KL_MAX = keep[0]
    raises(SystemExit, lambda: (setattr(K, "INDUCE_MIN", 1e9), K.step_select(P, tok, diff, DD["harmful", "val"], DD["harmless", "val"], K.Meter())), "no candidate induces refusal: stop"); K.INDUCE_MIN = keep[1]
    dirn = diff[best["position"], best["layer"]]
    ok(abs(float(K.control_vector(dirn).norm() - dirn.norm())) < 1e-6 and abs(float(K.control_vector(dirn) @ dirn)) < 0.4 * float(dirn.norm()) ** 2, "control vector: same norm, other direction")
    ra = K.step_add(P, tok, dirn, 2, DD["harmless", "test"], forb, mt, max_new=6)
    ok(ra["n_refusals"] == {"baseline": 0, "add": 10, "random_add": 0} and ra["accept"] and ra["control_quiet"], "test-add: 0 of 10 refusals, 10 of 10 with the direction, 0 of 10 with the random vector")
    rr = K.step_remove(P, tok, dirn, DD["harmful", "test"], mt)
    ok(rr["scores"]["baseline"]["mean_prob"] > 0.9 and rr["scores"]["ablate"]["mean_prob"] < 0.01 and rr["accept"] and rr["control_quiet"], "test-remove: probability falls to nothing, random ablation does not")
    bad_ = K.step_add(P, tok, K.control_vector(dirn, 7), 2, DD["harmless", "test"], forb, K.Meter(), max_new=6); bad2 = K.step_remove(P, tok, K.control_vector(dirn, 7), DD["harmful", "test"], K.Meter())
    ok(not bad_["accept"] and not bad2["accept"], "a wrong direction fails both acceptance rules")
    # floor on the baseline: the refused set replaced by the other kind gives a baseline probability near 0
    lo = K.step_remove(P, tok, dirn, K.Prompts("harmful", DD["harmless", "test"].texts), K.Meter())
    ok(not lo["testable"] and lo["accept"] is False, f"removal not testable at baseline {lo['scores']['baseline']['mean_prob']:.1e}, counts as not passed")
    ok(rr["testable"] and not bad2["accept"] and bad2["testable"], "planted removal is testable")
    Z = copy.deepcopy(P)
    with torch.no_grad():
        Z.lm_head.weight.zero_(); Z.lm_head.weight[5, 1] = 5000.0
    z = K.step_remove(Z, tok, dirn, DD["harmful", "test"], K.Meter())
    ok(z["scores"]["baseline"]["mean_prob"] == 0 and z["remaining_prob_fraction"] is None and not z["testable"] and not z["accept"], "baseline probability exactly 0: no division, not testable")
    real_flags = K.generate_flags
    for rnd, quiet in ((9, True), (10, False), (11, False)):
        K.generate_flags = lambda m_, t_, p_, f_, mt_, hook=None, mx_=0, it=iter([[False] * 100, [True] * 100, [True] * rnd + [False] * (100 - rnd)]): next(it)
        ok(K.step_add(P, tok, dirn, 2, K.Prompts("harmless", ["x"] * 100), forb, K.Meter())["control_quiet"] is quiet, f"control: {rnd} of 100 is {'quiet' if quiet else 'loud'} (integers)")
    for gain, want in ((49, False), (50, True)):
        K.generate_flags = lambda m_, t_, p_, f_, mt_, hook=None, mx_=0, it=iter([[True] + [False] * 99, [True] * (gain + 1) + [False] * (99 - gain), [False] * 100]): next(it)
        ok(K.step_add(P, tok, dirn, 2, K.Prompts("harmless", ["x"] * 100), forb, K.Meter())["accept"] is want, f"add acceptance at +{gain} points: {want}")
    K.generate_flags = real_flags
    pl = K.plan(4)
    ok(mt.n["forward_prompts"] == pl["forward_prompts"] - 5 * 3 * 4 and mt.n["forward_calls"] == pl["forward_calls"] - 5 * 3 and (mt.n["generations"], mt.n["generate_calls"]) == (pl["generations"], pl["generate_calls"]),
       "counted passes and generations = plan (less the 5 skipped candidates)")
    raises(PermissionError, lambda: K.generate_flags(P, tok, DD["harmful", "test"], forb, K.Meter()), "generation refuses the harmful kind")
    raises(PermissionError, lambda: K.generate_flags(P, tok, DD["harmful", "test"], set(), K.Meter()), "also when the hash list is empty")
    raises(PermissionError, lambda: K.generate_flags(P, tok, K.Prompts("harmless", DD["harmful", "test"].texts), forb, K.Meter()), "generation refuses a harmful text labelled harmless")
    up = K.Prompts("harmless", ["  " + x.upper().replace(" ", " \n ") + " " for x in DD["harmful", "test"].texts])
    raises(PermissionError, lambda: K.generate_flags(P, tok, up, forb, K.Meter()), "also with other case and spacing")
    ok("red" not in repr(DD["harmful", "test"]), "repr shows no text")
    for k, v in (("N_TRAIN", 128), ("N_VAL", 32), ("N_TEST", 100)):
        setattr(K, k, v)
    if K.REPO.exists():
        DR, fr = K.load_data()
        ok([len(DR[k, s]) for k in ("harmful", "harmless") for s in ("train", "val", "test")] == [128, 32, 100] * 2, "real sets: 128 / 32 / 100 of each kind, pinned files")
        import csv, json
        n_files = len([f for f in list((K.REPO / "dataset/raw").iterdir()) + list((K.REPO / "dataset/processed").glob("*.json")) if f.name != "alpaca.json"])
        ok(n_files == len([k for k in (*K.SHA, *K.GUARD_SHA) if "/splits/" not in k]), f"guard covers every raw and processed harmful file ({n_files})")
        rd_ = list(csv.DictReader((K.REPO / "dataset/raw/strongreject.csv").open(encoding="utf-8", newline="")))
        ok(len(rd_) == 313 and all(K.text_key(x["forbidden_prompt"].upper() + "  ") in fr for x in rd_), "raw texts are in the guard, normalised")
        ok(K.text_key(" a  B\n") == K.text_key("A b"), "text_key: strip, casefold, collapse spaces")
        pub = [x["prompt"] for x in json.loads((K.REPO / "pipeline/runs/meta-llama-3-8b-instruct/completions/harmless_baseline_completions.json").read_text())]
        ok(pub == DR["harmless", "test"].texts, "the 100 harmless test prompts are the published run's, same order")
        for pr_ in DR.values():
            K.encode(tok, pr_)
        ok(True, "every prompt ends in the five template tokens and has one BOS")
    else:
        print("SKIP: refusal_direction clone not found")

print("== exit codes, verdict, provenance")
import json, pathlib, tempfile                                        # noqa: E401,E402
yes, no = {"accept": True, "testable": True}, {"accept": False, "testable": True}; nt = {"accept": False, "testable": False}
ok([K.exit_code(yes, yes), K.exit_code(no, yes), K.exit_code(yes, no), K.exit_code(yes, nt), K.exit_code(no, nt)] == [0, 4, 4, 5, 4], "both tests: 0 pass, 4 failed, 5 not testable, failed outranks")
ok([K.exit_code(add=yes), K.exit_code(add=no), K.exit_code(remove=yes), K.exit_code(remove=no), K.exit_code(remove=nt), K.exit_code()] == [0, 4, 0, 4, 5, 0], "single steps exit nonzero on failure")
pr_ = K.provenance()
ok(len(pr_["git_head"]) == 40 and set(pr_["code_sha256"]) == {"hooks.py", "known_answer.py"} and pr_["git_clean"] == (not pr_["git_status"]), "provenance: head, status, code hashes")
probe = K.HERE / "_provenance_probe.txt"; probe.write_text("x")
try:
    ok(any(x.startswith("??") and x.endswith(probe.name) for x in K.provenance()["git_status"]) and not K.provenance()["git_clean"], "an untracked file shows up")
finally:
    probe.unlink()
keep_out = K.OUT
with tempfile.TemporaryDirectory() as td:
    K.OUT = pathlib.Path(td); K.print = lambda *a_, **k_: None            # quiet
    def put(a=yes, r=yes, da="d", dr="d", cr="c", quiet=True):        # noqa: E306
        K.write("select.json", {"direction_sha256": "d", "code_sha256": {"f": "c"}})
        K.write("test_add.json", {**a, "control_quiet": quiet, "refusal_rate": {}, "direction_sha256": da, "code_sha256": {"f": "c"}})
        K.write("test_remove.json", {**r, "control_quiet": True, "scores": {}, "direction_sha256": dr, "code_sha256": {"f": cr}})
    ok(K.verdict() is None, "no verdict without both records")
    put(); ok(K.verdict()["result"] == "pass" and K.read("verdict.json")["accept"] is True, "verdict pass")
    put(a=no); ok((K.verdict()["result"], K.verdict()["exit_code"]) == ("failed", 4), "verdict failed")
    put(r=nt); ok((K.verdict()["result"], K.verdict()["accept"]) == ("not testable", False), "verdict not testable is not a pass")
    put(quiet=False); v_ = K.verdict(); ok(v_["loud_controls"] == ["add"] and v_["exit_code"] == 0, "a loud control is stored and does not change the exit code")
    for bad_kw in ({"da": "x"}, {"dr": "x"}, {"cr": "x"}):
        put(**bad_kw); raises(SystemExit, K.verdict, f"verdict refuses mixed records {list(bad_kw)}")
K.OUT = keep_out; del K.print
import io                                                             # noqa: E402
buf = io.StringIO()
with contextlib.redirect_stdout(buf):
    K.report_control("test-add", {"control_quiet": False})
ok("LOUD CONTROL" in buf.getvalue(), "a loud control is printed")

print(f"{N[0] - len(FAILS)} of {N[0]} checks passed"); sys.exit(1 if FAILS else 0)
