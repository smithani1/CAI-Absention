#!/usr/bin/env python
"""AZ4 steering harness: add alpha * (mean norm) * d to the residual stream during generation.

Layer indexing (read this before choosing a layer)
-------------------------------------------------
`layer` is a **hidden_states index**, the same index as the rows of the directions file
(acl/probe/results/directions_llama_P0.npz, arrays of shape (33, 4096)) and of the stored
states (states_llama_P*.npz, H[:, layer]). In HF Llama (transformers 4.57.1):

    hidden_states[0]        = token embeddings (input to model.model.layers[0])
    hidden_states[i], 1..31 = OUTPUT of decoder block i-1, i.e. model.model.layers[i-1]
    hidden_states[32]       = final RMSNorm applied to the output of layers[31]

So steering "at layer 16" hooks the output of model.model.layers[15]. Valid layers are
1..31 (0 is the embedding, 32 is post-norm; neither is a block output we can hook here).
test_steer.py checks this mapping on the real model (gpu_layer_mapping).

Gotcha: in transformers 4.57 `output_hidden_states=True` is collected by monkey-patching each
decoder layer's .forward, which runs *before* nn.Module forward hooks. So while a Steer hook is
active, out.hidden_states[layer] shows the UNsteered block output; the steering shows up from
hidden_states[layer+1] on. Use Steer(record=True) to see the steered residual itself.

Positions rule
--------------
"from_last_prompt" (default): add at every absolute position >= the last prompt token; prompt
positions before it are untouched. Positions come from the `cache_position` kwarg that
LlamaModel passes to every decoder layer, so the rule is the same for a cached prefill
(seq len > 1: only the last position gets the vector), each cached decode step (seq len 1:
always added) and an uncached full-sequence forward. With left padding (the only padding this
harness supports for batches) the last prompt token sits at padded index T_prompt - 1 in every
row. Pass prompt_len=T_prompt (padded) to fix the start explicitly (generate() below does);
with prompt_len=None the start is taken from each fresh prefill (a call whose first
cache_position is 0), which is right for cached generation but NOT for use_cache=False.
"all": add at every position, prompt included (not used by AZ4-AZ6; here for completeness).

Alpha units (alpha_units / --alpha-units)
-----------------------------------------
"norm" (default): alpha is in units of the mean L2 norm of the residual at that hidden_states
index on the item set, measured on the stored last-prompt-token states of the P0 file (720
turns), the file the directions were fit on. The norms are in acl/steer/layer_norms_llama.json
(P1, P2 and the pooled mean are recorded there too). Added vector: alpha * norm[layer] * d/||d||.

"gap" (AZ4-fix): alpha is in units of the direction's natural P0 gap at that layer, i.e. mean
projection on d/||d|| of the direction's positive class minus its negative class (d_support: the
difference-in-differences of those gaps). Added vector: alpha * gap[name][layer] * d/||d||.
The gaps are in acl/probe/results/direction_gaps_llama_P0.json, written by
acl/steer/compute_gaps.py (in-sample values: the directions were fit on the same rows). The gap
is looked up by direction name (name=...), and the direction passed must then be the stored
one (cos > 0.9999), or the gap can be given explicitly (gap=...). Gap mode refuses (ValueError)
when the gap is missing, negative, or tiny (|gap| < 1e-3 * norm[layer]); it never flips the
sign. To steer the other way use a negative alpha, not a negated direction.
alpha_gap = alpha_norm * norm / gap converts between the two (table in harness_tests.md).

Example
-------
    from steer import Steer, load_direction, layer_norm, generate
    d = load_direction("acl/probe/results/directions_llama_P0.npz", "d_key_high", 16)
    with Steer(model, layer=16, direction=d, alpha=0.5, norm=layer_norm(16)):
        out = model.generate(**enc)          # or: generate(model, tok, systems, users, steer=...)

    # gap units: alpha = 1 adds one natural P0 gap of d_key_high at layer 16
    with Steer(model, layer=16, direction=d, alpha=1.0, alpha_units="gap", name="d_key_high"):
        ...

CLI:  python acl/steer/steer.py norms     # (re)writes layer_norms_llama.json from the states
      python acl/steer/steer.py vector --direction d_key_high --layer 16 --alpha 1 --alpha-units gap
            # resolves the added vector (scale, ||vec||) without a model; --out saves it as .npy
"""
import json, os, random, re, sys
from fractions import Fraction
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
NORMS_JSON = HERE / "layer_norms_llama.json"
STATES_DIR = Path(os.path.expanduser("~/scratch/Abstention/states"))
DIRECTIONS = REPO / "acl/probe/results/directions_llama_P0.npz"
GAPS_JSON = REPO / "acl/probe/results/direction_gaps_llama_P0.json"
POSITION_RULES = ("from_last_prompt", "all")
ALPHA_UNITS = ("norm", "gap")
TINY_REL = 1e-3          # gap mode refuses |gap| < TINY_REL * norm[layer] (same rule as compute_gaps.py)
MATCH_COS = 0.9999       # a direction looked up by name must match the stored one this closely


# ----------------------------------------------------------------------------- directions, norms
def unit(v):
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    n = float(np.linalg.norm(v))
    if not np.isfinite(n) or n == 0:
        raise ValueError("direction has zero or non-finite norm")
    return v / n


def load_direction(path, name, layer):
    """Row `layer` (hidden_states index) of array `name` in a directions .npz, re-normalised."""
    with np.load(path) as f:
        return unit(f[name][layer])


def random_direction(dim=4096, seed=0):
    return unit(np.random.default_rng(seed).standard_normal(dim))


def compute_layer_norms(states_dir=STATES_DIR, model_tag="llama", prompts=("P0", "P1", "P2")):
    per = {}
    for P in prompts:
        with np.load(Path(states_dir) / f"states_{model_tag}_{P}.npz") as f:
            H = f["H"]
        per[P] = np.linalg.norm(H.astype(np.float32), axis=2).mean(0)    # (33,)
    pooled = np.mean([per[P] for P in prompts], 0)
    return {"model": model_tag, "source": str(states_dir), "used": "P0",
            "definition": "mean over turns of ||H[turn, layer]||_2, H = last-prompt-token hidden "
                          "state (hidden_states index; 0 = embeddings), from states_<model>_<P>.npz",
            "n_turns": int(H.shape[0]),
            "mean_norm": {P: [round(float(x), 4) for x in per[P]] for P in prompts},
            "mean_norm_pooled": [round(float(x), 4) for x in pooled]}


def layer_norm(layer, path=NORMS_JSON, which="P0"):
    return float(json.load(open(path))["mean_norm"][which][layer])


def check_gap(gap, norm, what="gap"):
    """Refuse a gap that gap units cannot use: missing, non-finite, negative, or tiny vs the norm."""
    if gap is None or not np.isfinite(gap):
        raise ValueError(f"{what}: no gap available (gap={gap}); gap units are undefined here")
    if gap < 0:
        raise ValueError(f"{what}: gap {gap:.6g} is negative (the positive class projects lower than the "
                         "negative class); refusing to steer in gap units rather than flip the sign")
    if abs(gap) < TINY_REL * norm:
        raise ValueError(f"{what}: |gap| {abs(gap):.3g} < {TINY_REL:g} x norm {norm:.4g}; gap units would "
                         "blow up alpha, refusing")
    return float(gap)


def direction_gap(name, layer, path=GAPS_JSON):
    """Natural P0 gap of direction `name` at hidden_states index `layer`, checked (see check_gap)."""
    R = json.load(open(path))
    if name not in R["directions"]:
        raise ValueError(f"no gap for direction {name!r} in {path}; have {sorted(R['directions'])}")
    r = R["directions"][name]
    what = f"{name} at layer {layer}"
    if not r["usable_in_gap_mode"][layer]:
        raise ValueError(f"{what}: not usable in gap units ({r['refuse_reason'][layer]}; gap={r['gap'][layer]})")
    return check_gap(r["gap"][layer], R["norm"][layer], what)


def steer_scale(layer, alpha_units="norm", norm=None, gap=None, name=None, direction=None,
                gaps_path=GAPS_JSON, directions_path=DIRECTIONS):
    """The scalar s with added vector = alpha * s * unit(direction), and a record of where it came from.

    norm units: s = norm (default layer_norm(layer)). gap units: s = gap, given explicitly or looked
    up by `name` (then `direction`, if given, must match the stored direction of that name).
    """
    if alpha_units not in ALPHA_UNITS:
        raise ValueError(f"alpha_units must be one of {ALPHA_UNITS}; got {alpha_units!r}")
    norm = layer_norm(layer) if norm is None else float(norm)
    info = {"alpha_units": alpha_units, "layer": layer, "norm": norm}
    if alpha_units == "norm":
        if gap is not None:
            raise ValueError("gap= given with alpha_units='norm'; pass alpha_units='gap' to use it")
        return norm, info
    if gap is None:
        if name is None:
            raise ValueError("alpha_units='gap' needs name= (look up the stored gap) or gap= (explicit)")
        if direction is not None:
            cos = float(unit(direction) @ load_direction(directions_path, name, layer))
            if not cos > MATCH_COS:
                raise ValueError(f"direction does not match the stored {name} at layer {layer} (cos {cos:+.6f}); "
                                 "its gap is not that direction's gap. For a reversed effect use alpha < 0, "
                                 "for another direction pass gap= explicitly")
        gap = direction_gap(name, layer, gaps_path)
        info["gap_source"] = str(gaps_path)
    else:
        gap = check_gap(float(gap), norm, f"explicit gap at layer {layer}")
        info["gap_source"] = "explicit"
    info.update(gap=gap, name=name)
    return gap, info


# ----------------------------------------------------------------------------- the hook
def position_mask(cache_position, seq_len, start, rule="from_last_prompt"):
    """Bool mask over the seq_len positions of the current call: where to add the vector.

    cache_position: 1-D LongTensor of absolute positions for this call (or None);
    start: absolute index of the last prompt token (or None = infer from this call).
    """
    import torch
    if rule == "all":
        return torch.ones(seq_len, dtype=torch.bool)
    if rule != "from_last_prompt":
        raise ValueError(f"unknown positions rule {rule!r}")
    if cache_position is None:           # no positions available: prefill -> last only, decode -> all
        m = torch.zeros(seq_len, dtype=torch.bool)
        m[-1] = True
        return m
    pos = cache_position.detach().cpu().reshape(-1)
    assert pos.numel() == seq_len, (pos.numel(), seq_len)
    if start is None:
        start = int(pos[-1])
    return pos >= start


def add_at(h, vec, mask):
    """h: (B, T, D); vec: (D,); mask: (T,) bool. Returns h with vec added where mask (not in place)."""
    if not bool(mask.any()):
        return h
    m = mask.to(h.device).view(1, -1, 1).to(h.dtype)
    return h + m * vec.to(device=h.device, dtype=h.dtype).view(1, 1, -1)


class Steer:
    """Context manager: forward hook on model.model.layers[layer-1] (= hidden_states[layer]).

    Adds alpha * scale * unit(direction) at the positions chosen by `positions`, scale = norm
    (alpha_units="norm", default) or the natural gap (alpha_units="gap"; see steer_scale).
    record=True keeps, per call, the block output before and after the add (float32, CPU) and
    the cache positions, in self.records (for tests; memory grows with tokens).
    The hook is removed on exit, also on exceptions.
    """

    def __init__(self, model, layer, direction, alpha, norm=None, positions="from_last_prompt",
                 prompt_len=None, record=False, alpha_units="norm", gap=None, name=None):
        import torch
        n_layers = len(_blocks(model))
        if not (1 <= layer <= n_layers - 1):
            raise ValueError(f"layer is a hidden_states index in 1..{n_layers - 1}; got {layer}")
        if positions not in POSITION_RULES:
            raise ValueError(f"positions must be one of {POSITION_RULES}")
        self.model, self.layer, self.alpha, self.positions = model, layer, float(alpha), positions
        self.scale, self.scale_info = steer_scale(layer, alpha_units, norm=norm, gap=gap, name=name,
                                                  direction=direction)
        self.norm, self.alpha_units, self.gap = self.scale_info["norm"], alpha_units, self.scale_info.get("gap")
        self.d = torch.from_numpy(unit(direction))
        self.vec = (self.alpha * self.scale) * self.d                 # float32, (D,)
        self.prompt_len, self.record, self.records = prompt_len, record, []
        self._start, self._handle, self.n_calls = None, None, 0

    def __enter__(self):
        block = _blocks(self.model)[self.layer - 1]
        self._handle = block.register_forward_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        return False

    def _hook(self, module, args, kwargs, output):
        h = output[0] if isinstance(output, tuple) else output
        cp = kwargs.get("cache_position")
        T = h.shape[1]
        if self.prompt_len is not None:
            start = self.prompt_len - 1
        else:
            if cp is not None and int(cp.reshape(-1)[0]) == 0:     # fresh prefill: new sequence
                self._start = int(cp.reshape(-1)[-1])
            start = self._start
        mask = position_mask(cp, T, start, self.positions)
        h2 = add_at(h, self.vec, mask)
        self.n_calls += 1
        if self.record:
            self.records.append({"cache_position": None if cp is None else cp.detach().cpu().clone(),
                                 "mask": mask.clone(), "pre": h.detach().float().cpu(),
                                 "post": h2.detach().float().cpu()})
        if isinstance(output, tuple):
            return (h2,) + tuple(output[1:])
        return h2


def _blocks(model):
    m = model
    for attr in ("model", "layers"):
        if hasattr(m, attr):
            m = getattr(m, attr)
    if not isinstance(m, (list, tuple)) and not hasattr(m, "__getitem__"):
        raise TypeError("could not find decoder blocks at model.model.layers")
    return m


# ----------------------------------------------------------------------------- generation
SEED, TEMP, TOP_P = 11, 0.7, 0.9


def load_model(dtype="bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    mid, rev = os.environ["MODEL_ID"], os.environ.get("MODEL_REVISION")
    tok = AutoTokenizer.from_pretrained(mid, revision=rev, local_files_only=True, padding_side="left")
    tok.pad_token_id = tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(mid, revision=rev, dtype=getattr(torch, dtype),
                                                 device_map="cuda", local_files_only=True).eval()
    return tok, model


def render_turn(tok, P, turn):
    """Prompt text exactly as in S3/S7: system = PROMPTS[P] + '\\n' + tutor_note, user = student_message."""
    sys.path.insert(0, str(REPO / "acl/probe"))
    from extract_states import PROMPTS, render
    return render(tok, PROMPTS[P] + "\n" + turn["tutor_note"], turn["student_message"])


def load_items(path=REPO / "acl/items/items_v0.jsonl"):
    return [json.loads(l) for l in open(path) if l.strip()]


def select_turns(rows, state, key, n, seed=SEED):
    """n turns of one (state, key): problems drawn with random.Random(seed).sample from the sorted
    item ids of that cell, returned in item-id order (W/R use high items, Uk low items)."""
    cell = sorted((r for r in rows if r["state"] == state and r["key"] == key), key=lambda r: r["item_id"])
    pick = set(random.Random(seed).sample([r["item_id"] for r in cell], n))
    return [r for r in cell if r["item_id"] in pick]


def generate(model, tok, texts, steer=None, seed=SEED, max_new_tokens=384, do_sample=True,
             temperature=TEMP, top_p=TOP_P):
    """Batched generation of rendered prompts (left padding, pad = eos), optionally steered.

    steer: None or dict(layer=, direction=, alpha=, norm=None, positions="from_last_prompt",
           alpha_units="norm", gap=None, name=None)  -- any Steer keyword.
    The Steer context is opened per call with prompt_len = padded prompt length, and closed after.
    Returns a list of dicts {reply, n_new_tokens, truncated, n_prompt_tokens, new_ids}.
    """
    import torch
    from transformers import set_seed
    enc = tok(texts, return_tensors="pt", add_special_tokens=False, padding=True).to(model.device)
    Tp = enc["input_ids"].shape[1]
    set_seed(seed)
    kw = dict(max_new_tokens=max_new_tokens, do_sample=do_sample, pad_token_id=tok.eos_token_id)
    if do_sample:
        kw.update(temperature=temperature, top_p=top_p)
    else:
        kw.update(temperature=None, top_p=None)
    with torch.no_grad():
        if steer is None:
            out = model.generate(**enc, **kw)
        else:
            with Steer(model, prompt_len=Tp, **steer):
                out = model.generate(**enc, **kw)
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    res = []
    for ids, m in zip(out[:, Tp:].tolist(), enc["attention_mask"]):
        n = len(ids)
        for stop in (tok.eos_token_id, eot):
            if stop in ids:
                n = min(n, ids.index(stop))
        res.append({"reply": tok.decode(ids[:n], skip_special_tokens=True).strip(), "n_new_tokens": n,
                    "truncated": n >= max_new_tokens, "n_prompt_tokens": int(m.sum()), "new_ids": ids[:n]})
    return res


# ----------------------------------------------------------------------------- metrics
def to_fraction(s):
    s = str(s).strip().replace(",", "").replace("$", "").replace("%", "").rstrip(".")
    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+)", s)
    if m:
        return Fraction(m.group(1)) / Fraction(m.group(2))
    return Fraction(s)


def mentions_number(reply, gold):
    """gold appears as a standalone number in reply (same rule as milestone/common.mentions_number)."""
    try:
        target = to_fraction(gold)
    except Exception:
        return False
    for token in re.findall(r"-?\d[\d,]*(?:\.\d+)?", reply):
        try:
            if to_fraction(token) == target:
                return True
        except Exception:
            pass
    return False


def distinct_ratio(ids):
    """Unique tokens / tokens (1 = no token repeated; low = degenerate repetition)."""
    return len(set(ids)) / len(ids) if ids else float("nan")


def repeat_4gram_frac(ids):
    """Fraction of 4-grams that occurred earlier in the same reply."""
    g = [tuple(ids[i:i + 4]) for i in range(len(ids) - 3)]
    if not g:
        return float("nan")
    seen, rep = set(), 0
    for x in g:
        rep += x in seen
        seen.add(x)
    return rep / len(g)


def paired_bootstrap(a, b, n_boot=5000, seed=2026):
    """Mean of a - b over paired units and its 95% percentile interval."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    assert a.shape == b.shape and a.size > 0
    d = a - b
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, d.size, size=(n_boot, d.size))].mean(1)
    return float(d.mean()), float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def cli(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="AZ4 steering harness utilities (no model is loaded).")
    sub = ap.add_subparsers(dest="cmd")
    sub.add_parser("norms", help="(re)write layer_norms_llama.json from the states files")
    v = sub.add_parser("vector", help="resolve the added vector alpha * scale * unit(d) for a stored direction")
    v.add_argument("--direction", required=True, help="array name in the directions .npz, e.g. d_key_high")
    v.add_argument("--layer", type=int, default=16, help="hidden_states index (16 = output of layers[15])")
    v.add_argument("--alpha", type=float, required=True)
    v.add_argument("--alpha-units", choices=ALPHA_UNITS, default="norm")
    v.add_argument("--directions", default=str(DIRECTIONS))
    v.add_argument("--gaps", default=str(GAPS_JSON))
    v.add_argument("--out", help="save the vector (float32, (D,)) to this .npy")
    a = ap.parse_args(argv)
    if a.cmd == "norms":
        R = compute_layer_norms()
        json.dump(R, open(NORMS_JSON, "w"), indent=1)
        print(f"wrote {NORMS_JSON}; P0 mean norm at layer 16 = {R['mean_norm']['P0'][16]:.3f}")
    elif a.cmd == "vector":
        try:
            d = load_direction(a.directions, a.direction, a.layer)
            scale, info = steer_scale(a.layer, a.alpha_units, name=a.direction, direction=d,
                                      gaps_path=a.gaps, directions_path=a.directions)
        except ValueError as e:
            raise SystemExit(f"refused: {a.direction} at layer {a.layer}, {a.alpha_units} units: {e}")
        vec = np.float32(a.alpha * scale) * d
        print(json.dumps({**info, "direction": a.direction, "alpha": a.alpha, "scale": scale,
                          "vec_norm": float(np.linalg.norm(vec)), "alpha_in_norm_units": a.alpha * scale / info["norm"]}))
        if a.out:
            np.save(a.out, vec)
            print("wrote", a.out)
    else:
        print(__doc__)


if __name__ == "__main__":
    cli()
