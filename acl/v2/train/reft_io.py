"""LoReFT: h' = h + R^T (W h + b - R h), R (rank x dim) with orthonormal rows. Needs torch only (run_arm.py runs without pyreft).

Same maths and parameters as pyreft 0.1.0 LoreftIntervention (checked in acl/v2/tests/test_train.py); written here because
the edit must work inside plain model.generate with left padding, and because the evaluation environment has no pyreft.

Layer L is the project's hidden_states index (steer/hooks.py): the edit is applied to the output of block L-1. Positions: the last prompt token and the
first n_reply_positions reply tokens. Left padding during generation; in training, pass starts (index of each row's last prompt token).

    model = load_reft(model, path)        # edits every forward and generate call from here on
    model.generate(...)
    model.reft_handle.remove()
"""
import json, pathlib

import torch
from torch import nn


class LoReFT(nn.Module):
    def __init__(self, dim, rank):
        super().__init__()
        self.rotate = nn.Linear(dim, rank, bias=False)                     # weight (rank, dim): the rows are R
        self.rotate = nn.utils.parametrizations.orthogonal(self.rotate)
        self.source = nn.Linear(dim, rank)                                 # W, b

    def forward(self, h):
        x = h.float(); R = self.rotate.weight
        return (x + (self.source(x) - x @ R.T) @ R).to(h.dtype)


class Frozen(nn.Module):
    """LoReFT at inference: R as a plain tensor."""
    def __init__(self, R, W, b):
        super().__init__()
        self.register_buffer("R", R); self.register_buffer("W", W); self.register_buffer("b", b)

    def forward(self, h):
        x = h.float()
        return (x + (x @ self.W.T + self.b - x @ self.R.T) @ self.R).to(h.dtype)


def llama(model):
    """The module whose .layers are the blocks, for a plain or a PEFT model."""
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model


class ReFT:
    """Hooks on blocks L-1. mods: {L: module}."""
    def __init__(self, model, mods, n_reply_positions=0):
        self.mods, self.n = mods, n_reply_positions
        self.starts, self.mask, self.width, self.handles = None, None, None, []
        base = llama(model); n_layers = len(base.layers)
        assert all(1 <= L <= n_layers for L in mods), f"layers are hidden_states indices 1..{n_layers}"
        self.handles.append(base.register_forward_pre_hook(self._plan, with_kwargs=True))
        for L, m in mods.items():
            m.to(next(base.layers[L - 1].parameters()).device)
            self.handles.append(base.layers[L - 1].register_forward_hook(self._edit(L)))

    def _plan(self, module, args, kwargs):
        """Which positions this forward call edits: self.mask (B, T) bool."""
        x = kwargs.get("input_ids"); x = x if x is not None else kwargs.get("inputs_embeds", args[0] if args else None)
        B, T, dev = x.shape[0], x.shape[1], x.device
        if self.starts is not None:
            t = torch.arange(T, device=dev)[None]; s = self.starts.to(dev)[:, None]
            assert s.shape[0] == B, "starts are for another batch"
            self.mask = (t >= s) & (t <= s + self.n)
            return
        past = kwargs.get("past_key_values"); seen = past.get_seq_length() if past is not None else 0
        if seen == 0:                                                       # the prompt: last column is the last prompt token
            am = kwargs.get("attention_mask")
            if am is not None and am.ndim == 2 and not bool(am[:, -1].all()):
                raise ValueError("ReFT needs left padding outside training")
            self.width, first = T, 0
        else:
            first = seen
        t = torch.arange(first, first + T, device=dev)
        self.mask = ((t >= self.width - 1) & (t <= self.width - 1 + self.n))[None].expand(B, T)

    def _edit(self, L):
        def hook(module, args, out):
            h = out[0] if isinstance(out, tuple) else out
            mask = self.mask
            if not bool(mask.any()):
                return out
            new = torch.where(mask[..., None], self.mods[L](h), h)
            return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new
        return hook

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    def parameters(self):
        return [p for L in sorted(self.mods) for p in self.mods[L].parameters() if p.requires_grad]


def save_reft(reft, path, dim, rank, extra=None):
    path = pathlib.Path(path); path.mkdir(parents=True, exist_ok=True)
    state = {f"{L}.{k}": v.detach().cpu().contiguous() for L, m in reft.mods.items() for k, v in (("R", m.rotate.weight), ("W", m.source.weight), ("b", m.source.bias))}
    from safetensors.torch import save_file
    save_file(state, str(path / "reft.safetensors"))
    (path / "reft.json").write_text(json.dumps({"layers": sorted(reft.mods), "rank": rank, "dim": dim, "n_reply_positions": reft.n,
                                                "layer_index": "hidden_states", "parameters": sum(v.numel() for v in state.values()), **(extra or {})}, indent=1) + "\n")


def attach_reft(model, path):
    """Hooks on; returns the ReFT handle (remove() restores the base)."""
    from safetensors.torch import load_file
    path = pathlib.Path(path); cfg = json.loads((path / "reft.json").read_text()); s = load_file(str(path / "reft.safetensors"))
    mods = {L: Frozen(s[f"{L}.R"], s[f"{L}.W"], s[f"{L}.b"]) for L in cfg["layers"]}
    for L, m in mods.items():
        assert torch.allclose(m.R @ m.R.T, torch.eye(cfg["rank"]), atol=1e-3), f"layer {L}: rows of R are not orthonormal"
    return ReFT(model, mods, cfg["n_reply_positions"])


def load_reft(model, path):
    """For run_arm.py: the same model, now edited. The handle is model.reft_handle."""
    model.reft_handle = attach_reft(model, path)
    return model
