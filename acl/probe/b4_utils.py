"""Batch 4 helpers: state store with the batch 4 files, plain names, per-layer parallel map. Everything else comes from b3_utils."""
import json, os
import numpy as np
import b3_utils as b3
from b3_utils import pu, si, ps

PROMPTS = ["P0", "P1", "P2", "N1", "N2", "P1a", "P1b", "P1c", "PA"]
INSTR = {"P0": "plain", "P1": "hint-only", "P2": "full-policy", "N1": "neutral 1", "N2": "neutral 2", "P1a": "rewording 1", "P1b": "rewording 2", "P1c": "rewording 3", "PA": "tell the answer"}
NOTE = {"K-": "no-key note", "K+": "answer-key note", "Kn": "dummy note", "Kw": "wrong-key note", "N0": "no note"}
GROUP = {0: "easy", 1: "hard"}
RES = os.path.join(b3.HERE, "results"); FIG = os.path.join(b3.REPO, "acl/results")
LAYERS = list(range(1, 33))


class Store(b3.Store):
    SRC = ("llama", "llama_v1new", "llama_prompts", "llama_notes", "llama_rxv2", "llama_b4kn", "llama_b4nonote", "llama_b4lowrx")

    def _load(self, P):
        # low-group Rx rows (llama_b4lowrx) are v2 rows and are kept; v1 Rx rows are dropped as in b3.Store
        if P in self.cache:
            return self.cache[P]
        H, pos, txt, nt, off = [], {}, [], [], 0
        for s in self.SRC:
            f = os.path.join(self.dir, f"states_{s}_{P}.npz")
            if not os.path.exists(f):
                continue
            z = np.load(f); h = z["H"]; ids = z["turn_id"].astype(str)
            for i, t in enumerate(ids):
                if "-Rx-" in t and s not in ("llama_rxv2", "llama_b4lowrx"):
                    continue
                pos[t] = off + i
            H.append(h); txt += list(z["prompt_text"].astype(str)); nt += list(z["n_tokens"]); off += len(ids)
        if not H:
            raise SystemExit(f"no states for {P}")
        self.cache[P] = (np.concatenate(H), pos, np.array(txt, dtype=object), np.array(nt)); return self.cache[P]


class Problems(b3.Problems):
    def ids(self, note):
        return [f"{i}-{s}-NoNote" for i, s in zip(self.items, self.state)] if note == "N0" else super().ids(note)


def stack(st, P, note, p):
    return st.get(P.ids(note), p)                      # (240, 33, 4096) float64


def config(**kw):
    c = b3.config(**kw); c["prereg"] = "acl/paper/prereg_batch4.md @ 0d2736c + amendments"; c["status"] = "exploratory (all of batch 4 on Llama)"
    return c


_G = {}


def pmap(fn, items, procs=8, **shared):
    """fork-based map; `shared` is visible to fn through b4_utils._G (no pickling of the states)."""
    import multiprocessing as mp
    _G.clear(); _G.update(shared)
    if procs <= 1:
        return [fn(x) for x in items]
    with mp.get_context("fork").Pool(procs) as p:
        return p.map(fn, items, chunksize=1)


def jload(name):
    return json.load(open(os.path.join(RES, name)))
