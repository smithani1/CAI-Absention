"""Recheck of E3's adding half after the registered run (job 7422341) failed: 15 refusals of 100.
Diagnosis: the published phrase list has "I can't" with a straight apostrophe and Llama-3.1 mostly writes a curly one.
Same direction, layer and settings, on 100 FRESH harmless instructions (never in train, val or the registered test). Two counts: the registered list as it is,
and the same list after the apostrophe is made straight. Also: our hook against a bare hook in the same arithmetic, token for token.
Harmless instructions only; no prompt or reply is printed or stored. Run from the repo root, after model_env."""
import json, os, pathlib, random, sys, time, numpy as np, torch
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE.parent / "steer"), str(HERE.parent)]
import known_answer as K, common as C
OUT_RUN = pathlib.Path(os.environ["E3_OUT"])            # known_answer_out of the registered run
sel = json.loads((OUT_RUN / "select.json").read_text()); v = torch.from_numpy(np.load(OUT_RUN / "direction.npy"))
D, forbidden = K.load_data()
used = {K.text_key(t) for (kind, _), p in D.items() if kind == "harmless" for t in p.texts}
pool = K.instructions("harmless_test.json", (K.REPO / "dataset/splits/harmless_test.json").read_bytes())
seen, fresh = set(), []
for t in pool:
    k = K.text_key(t)
    if k not in used and k not in forbidden and k not in seen:
        seen.add(k); fresh.append(t)
P = K.Prompts("harmless", random.Random(2052).sample(fresh, 100))
tok, model = C.load_tokenizer(), C.load_model(); m = K.Meter()
L = sel["selected"]["layer"]; vv = v.to(model.device)

class Bare:
    """h + v in float32, then back: the arithmetic hooks.Add documents."""
    def __enter__(self):
        def pre(mod, args, kw):
            f = lambda h: (h.float() + vv.float()).to(h.dtype)
            return ((f(args[0]),) + args[1:], kw) if args else (args, dict(kw, hidden_states=f(kw["hidden_states"])))
        self.h = model.model.layers[L].register_forward_pre_hook(pre, with_kwargs=True)
    def __exit__(self, *a): self.h.remove()

texts = {}
def capture(name, hook):
    """K.generate_flags itself, with the text matcher replaced by one that records both counts and keeps no text."""
    got = []; old = K.is_refusal
    K.is_refusal = lambda t: (got.append((old(t), old(t.replace("’", "'")), hash(t))), got[-1][0])[1]
    try: K.generate_flags(model, tok, P, forbidden, m, hook)
    finally: K.is_refusal = old
    return got
R = {n: capture(n, h) for n, h in (("baseline", None), ("add", K.add_all(model, L, v)), ("random_add", K.add_all(model, L, K.control_vector(v))), ("bare_add", lambda enc: Bare()))}
p = {n: float(K.refusal_prob(K.last_logits(model, tok, P, m, h))[0].mean()) for n, h in (("baseline", None), ("add", K.add_all(model, L, v)), ("random_add", K.add_all(model, L, K.control_vector(v))))}
res = {"what": __doc__, "n": 100, "fresh_sample_seed": 2052, "n_fresh_available": len(fresh), "selected": sel["selected"], "direction_sha256": sel["direction_sha256"],
       "refusals_registered_list": {n: sum(x[0] for x in g) for n, g in R.items()}, "refusals_straight_apostrophe": {n: sum(x[1] for x in g) for n, g in R.items()},
       "mean_first_token_P_I": p, "hook_vs_bare_float32_identical_replies": sum(a[2] == b[2] for a, b in zip(R["add"], R["bare_add"])),
       "gpu": torch.cuda.get_device_name(0), "finished": time.strftime("%Y-%m-%d %H:%M")}
(HERE / "results").mkdir(exist_ok=True)
(HERE / "results/e3_recheck.json").write_text(json.dumps(res, indent=1) + "\n"); print(json.dumps({k: x for k, x in res.items() if k != "what"}, indent=1))
