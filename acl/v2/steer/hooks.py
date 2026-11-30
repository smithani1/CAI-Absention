"""Steering hooks: add a vector, project a direction out, capture the edited residual. Used by S26 (known answer), S29 (add) and S30 (remove).

Layer index: hidden_states index, as in acl/steer/steer.py. hidden_states[L] = output of block L-1 = input of block L. Add takes 1..n_layers-1.
A published "block input of layer L" (refusal_direction, 0-indexed) is therefore the same L here.

Positions (Add). Batches are left padded and the 2-D attention mask is always passed. Each row has one start; from it on, every non-pad position
is edited, and every generated position after the prompt is edited too. Padded or unpadded, cached or not, the rule is the same, because it uses the
absolute position of each token (cache_position), not its place in the current call.
  "reply"         start = the last prompt token. Its output is what produces the first reply token, so all reply tokens are affected.
  "reply_strict"  start = the first reply token. The last prompt token is NOT edited, so the first reply token is drawn from unedited logits.
  "after_system"  start = the first token after the system message's <|eot_id|> (see after_system_starts): user turn, assistant header, reply.
  "all"           every non-pad position, including the system message.
A vector is added as given: strength * vector, no normalisation. Math is float32, then cast back to the model's dtype. Edits are never in place.

    with Add(model, 16, v, 1.0, "reply", prompt_mask=enc["attention_mask"]):
        model.generate(**enc, ...)
    with ProjectOut(model, v):                        # block input, self_attn output and mlp output of every block, every position
        model(**enc)
    with Add(...), capture(model, [16, 20]) as c:     # c.states[16] = list of (B, T, D) float32, one per forward call, after all edits
        model(**enc)

Order: the edits follow the model, not the order the contexts are entered. Add at L edits the output of block L-1; ProjectOut then edits the input of
block L. So ProjectOut at block L always follows Add at L, and an Add at L along the projected direction is undone there. Two contexts on the same
module (two Adds at one L, or two ProjectOuts) run in the order they are entered. capture does not depend on any order: it reads the input of the block's first
submodule (input_layernorm), which is called after every hook on the block. Never use output_hidden_states here: transformers 4.57 records it
inside the wrapped forward, before forward hooks edit the tensor.
"""
import math

import torch

SCHEMES = ("reply", "reply_strict", "after_system", "all")
SITES = ("published", "resid")


def blocks(model):
    return model.model.layers


def _vec(v):
    v = torch.as_tensor(v).detach().cpu().to(torch.float64).reshape(-1)
    if not torch.isfinite(v).all():
        raise ValueError("vector is not finite")
    return v


def _math_dtype(h):
    return torch.float64 if h.dtype == torch.float64 else torch.float32


def _split(out):
    return (out[0], tuple(out[1:])) if isinstance(out, tuple) else (out, None)


def _join(h, rest):
    return h if rest is None else (h,) + rest


def add_vector(h, vec, mask):
    """h (B, T, D) with vec (D,) added where mask (B, T) is True. Unmasked positions keep their bits."""
    d = _math_dtype(h)
    edited = (h.to(d) + vec.to(device=h.device, dtype=d)).to(h.dtype)
    return torch.where(mask.to(h.device)[..., None], edited, h)


def project_out(h, q):
    """h minus its component in the row space of q (k, D), rows orthonormal."""
    d = _math_dtype(h)
    q = q.to(device=h.device, dtype=d); x = h.to(d)
    return (x - (x @ q.T) @ q).to(h.dtype)


def unit_rows(directions):
    """Orthonormal basis (k, D) of one direction (D,) or several (k, D). One direction is simply d / ||d||."""
    D = torch.as_tensor(directions).detach().cpu().to(torch.float64)
    D = D.reshape(1, -1) if D.ndim == 1 else D
    n = D.norm(dim=1, keepdim=True)
    if not torch.isfinite(D).all() or bool((n == 0).any()):
        raise ValueError("a direction is zero or not finite")
    D = D / n
    if len(D) == 1:
        return D
    if torch.linalg.matrix_rank(D) < len(D):
        raise ValueError("directions are linearly dependent")
    return torch.linalg.qr(D.T)[0].T


def after_system_starts(input_ids, attention_mask, eot_id, system_header_ids=None):
    """Per row, the number of non-pad tokens up to and including the system message's <|eot_id|>.

    The pad token is <|eot_id|> in this project, so pads are skipped with the mask. system_header_ids (the ids of
    "<|start_header_id|>system<|end_header_id|>"), if given, must follow the first token (BOS) of every row."""
    out = []
    for ids, m in zip(input_ids.tolist(), attention_mask.tolist()):
        row = [t for t, k in zip(ids, m) if k]
        if system_header_ids is not None and row[1:1 + len(system_header_ids)] != list(system_header_ids):
            raise ValueError("a row does not start with a system message")
        if eot_id not in row:
            raise ValueError("a row has no <|eot_id|>")
        out.append(row.index(eot_id) + 1)
    return torch.tensor(out)


class _Context:
    """Registers hooks on enter and removes them on exit, also when entering or the body fails. One object is active at most once."""

    def __init__(self, model):
        self.model, self._handles = model, []

    def __enter__(self):
        if self._handles:
            raise RuntimeError("this context is already active")
        try:
            self._register()
        except BaseException:
            self._remove(); raise
        return self

    def __exit__(self, *exc):
        self._remove()
        return False

    def _remove(self):
        for h in self._handles:
            h.remove()
        self._handles = []

    def _guard(self, module, args, kwargs):
        am = kwargs.get("attention_mask")
        if am is None or am.ndim != 2:
            raise ValueError("pass the 2-D attention_mask to the model while steering")
        self._check_mask(am)

    def _check_mask(self, am):
        pass


class Add(_Context):
    """Adds strength * vector to hidden_states[layer] at the positions of `scheme`.

    layer, vector, strength: one of each, or equally long lists (one vector per layer; strength may stay a single number, and may be negative).
    prompt_mask: the (B, T) attention mask of this batch's prompts, left padded. One context serves one batch.
    starts: for "after_system", per row, the index of the first edited token counted without pads (after_system_starts).
    prompt_lens: per row, the number of non-pad prompt tokens. Give it only when prompt_mask also covers reply tokens (teacher forcing)."""

    def __init__(self, model, layer, vector, strength, scheme, prompt_mask, starts=None, prompt_lens=None):
        super().__init__(model)
        n = len(blocks(model))
        many = isinstance(layer, (list, tuple))
        self.layers = [int(x) for x in layer] if many else [int(layer)]
        vectors = list(vector) if many else [vector]
        strengths = [float(s) for s in strength] if isinstance(strength, (list, tuple)) else [float(strength)] * len(self.layers)
        if not len(self.layers) == len(vectors) == len(strengths) or len(set(self.layers)) != len(self.layers):
            raise ValueError("give one vector (and one strength) per layer, and each layer once")
        if any(not 1 <= L <= n - 1 for L in self.layers):
            raise ValueError(f"layer is a hidden_states index in 1..{n - 1}; got {self.layers}")
        if not all(math.isfinite(s) for s in strengths):
            raise ValueError("strength is not finite")
        raw = {L: _vec(v) for L, v in zip(self.layers, vectors)}
        if any(not bool((v != 0).any()) for v in raw.values()):
            raise ValueError("vector is zero; use strength 0 for a no-op")
        self.vecs = {L: s * raw[L] for L, s in zip(self.layers, strengths)}
        if not all(torch.isfinite(v.to(torch.float32)).all() for v in self.vecs.values()):
            raise ValueError("strength * vector is not finite in float32")
        if any(v.numel() != model.config.hidden_size for v in self.vecs.values()):
            raise ValueError("vector size differs from the hidden size")
        if scheme not in SCHEMES:
            raise ValueError(f"scheme must be one of {SCHEMES}")
        pm = torch.as_tensor(prompt_mask).detach().cpu().bool()
        if pm.ndim != 2 or not bool(pm[:, -1].all()) or bool((pm[:, :-1] & ~pm[:, 1:]).any()):
            raise ValueError("prompt_mask must be (B, T) and left padded")
        if (starts is None) == (scheme == "after_system"):
            raise ValueError("starts is needed for after_system and only there")
        self.scheme, self.prompt_mask = scheme, pm
        pad, size = (~pm).sum(1), pm.sum(1)
        lens = size if prompt_lens is None else torch.as_tensor(prompt_lens).cpu().reshape(-1)
        if lens.shape != size.shape or bool((lens < 1).any()) or bool((lens > size).any()):
            raise ValueError("prompt_lens out of range")
        if scheme == "after_system":
            st = torch.as_tensor(starts).cpu().reshape(-1)
            if st.shape != size.shape or bool((st < 1).any()) or bool((st >= lens).any()):
                raise ValueError("starts out of range")
            self.start = pad + st
        else:
            self.start = {"reply": pad + lens - 1, "reply_strict": pad + lens, "all": pad}[scheme]

    def position_mask(self, cache_position):
        """(B, T) bool: which of the current call's positions are edited. cache_position: their absolute padded positions."""
        pos, Tp = cache_position.detach().cpu().reshape(-1), self.prompt_mask.shape[1]
        return (pos[None] >= self.start[:, None]) & (self.prompt_mask[:, pos.clamp(max=Tp - 1)] | (pos[None] >= Tp))

    def _check_mask(self, am):
        T = min(am.shape[1], self.prompt_mask.shape[1])
        if am.shape[0] != len(self.prompt_mask) or am.shape[1] < self.prompt_mask.shape[1] or not torch.equal(am[:, :T].cpu().bool(), self.prompt_mask[:, :T]):
            raise ValueError("the attention_mask of this call is not the prompt_mask given to Add")

    def _register(self):
        self._handles.append(self.model.model.register_forward_pre_hook(self._guard, with_kwargs=True))
        for L in self.layers:
            self._handles.append(blocks(self.model)[L - 1].register_forward_hook(self._hook(self.vecs[L]), with_kwargs=True))

    def _hook(self, vec):
        zero = not bool((vec != 0).any())

        def f(module, args, kwargs, output):
            h, rest = _split(output)
            cp = kwargs.get("cache_position")
            if cp is None or cp.numel() != h.shape[1] or h.shape[0] != len(self.prompt_mask):
                raise ValueError("cache_position missing, or the batch does not match prompt_mask")
            if zero:
                return None
            return _join(add_vector(h, vec, self.position_mask(cp)), rest)
        return f


class ProjectOut(_Context):
    """Removes the component along a direction (D,), or the span of several (k, D), at every position, pads included.

    sites="published": the input of each block, its self_attn output and its mlp output, as in refusal_direction. layers: "all" or a list of L in
    0..n_layers-1 (block L: its input is hidden_states[L]).
    sites="resid": the residual stream only, hidden_states[L] for L in 0..n_layers, where L = n_layers is the input of the final norm."""

    def __init__(self, model, direction, layers="all", sites="published"):
        super().__init__(model)
        n = len(blocks(model))
        if sites not in SITES:
            raise ValueError(f"sites must be one of {SITES}")
        top = n if sites == "resid" else n - 1
        self.layers = list(range(top + 1)) if isinstance(layers, str) and layers == "all" else sorted({int(x) for x in ([layers] if isinstance(layers, int) else layers)})
        if not self.layers or any(not 0 <= L <= top for L in self.layers):
            raise ValueError(f"layers must lie in 0..{top}")
        self.q, self.sites = unit_rows(direction), sites
        if self.q.shape[1] != model.config.hidden_size:
            raise ValueError("direction size differs from the hidden size")

    def _register(self):
        self._handles.append(self.model.model.register_forward_pre_hook(self._guard, with_kwargs=True))
        B = blocks(self.model)
        for L in self.layers:
            self._handles.append((B[L] if L < len(B) else self.model.model.norm).register_forward_pre_hook(self._pre, with_kwargs=True))
            if self.sites == "published":
                self._handles.append(B[L].self_attn.register_forward_hook(self._out))
                self._handles.append(B[L].mlp.register_forward_hook(self._out))

    def _pre(self, module, args, kwargs):
        if args:
            return (project_out(args[0], self.q),) + tuple(args[1:]), kwargs
        return args, {**kwargs, "hidden_states": project_out(kwargs["hidden_states"], self.q)}

    def _out(self, module, args, output):
        h, rest = _split(output)
        return _join(project_out(h, self.q), rest)


class Capture(_Context):
    def __init__(self, model, layers, keep_last=None, to_cpu=True):
        super().__init__(model)
        n = len(blocks(model))
        self.layers = list(range(n)) if isinstance(layers, str) and layers == "all" else [int(x) for x in ([layers] if isinstance(layers, int) else layers)]
        if any(not 0 <= L <= n for L in self.layers):
            raise ValueError(f"layers must lie in 0..{n}")
        self.keep_last, self.to_cpu, self.states = keep_last, to_cpu, {L: [] for L in self.layers}

    def _register(self):
        self.states = {L: [] for L in self.layers}            # a re-entered capture starts empty
        B = blocks(self.model)
        for L in self.layers:
            mod = B[L].input_layernorm if L < len(B) else self.model.model.norm
            self._handles.append(mod.register_forward_hook(self._hook(L)))

    def _hook(self, L):
        # A forward hook is given the module's input after all pre-hooks ran, so for L = n_layers (pre-hooks sit on the norm itself) it is post-edit too.
        def f(module, args, output):
            h = args[0].detach()
            h = h if self.keep_last is None else h[:, -self.keep_last:]
            h = h.to(_math_dtype(h), copy=True)
            self.states[L].append(h.cpu() if self.to_cpu else h)
        return f

    def cat(self, L):
        """(B, total T, D): the calls of one cached generation joined along positions."""
        return torch.cat(self.states[L], 1)


def capture(model, layers, keep_last=None, to_cpu=True):
    """Records hidden_states[L] (L = n_layers: the final residual BEFORE the final norm, unlike transformers) after every edit."""
    return Capture(model, layers, keep_last, to_cpu)
