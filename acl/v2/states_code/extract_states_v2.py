"""S27: hidden states of tiers 1a (P0, P1, P2x), 2 (nine codes) and 1c (P0, P1, P2x) at seed 11. Never prints a reply.

  python acl/v2/states_code/extract_states_v2.py --count                     CPU: exact passes and GB (no model, no reply file)
  python acl/v2/states_code/extract_states_v2.py --check-prompts             CPU: old no-note W prompts are the v2 K0 prompts, text for text
  python acl/v2/states_code/extract_states_v2.py --free-gb <free quota>      GPU: $ACL_STATES/v2/states_v2_{tier}_{code}.npz
Every prompt + reply token goes through the model once, batch size 1, attention mask passed. Input = prompt ids + new_ids (no stop token).
hidden_states[L], L = 0..32 (0 = embeddings; 32 = after the final norm, as in the old files). With n = number of prompt tokens, positions from 0:
  last   position n - 1, the last prompt token. Its output PREDICTS reply token 1.
  r16    mean over positions n .. n + min(16, m) - 1, the states AT reply tokens 1..16 (token k = position n + k - 1); m = reply tokens
  all    mean over positions n .. n + m - 1
An empty reply (m = 0) has NaN for r16 and all, and empty = True. Means are float32, stored float16. max_abs holds max |x| before the cast.
--mode split (default): one call on the prompt, then the reply with the key-value cache. --mode single: one call on prompt + reply. Same tokens, same cost;
see README.md (in bf16, "last" from a single call depends on the length of the reply). Finished files are checked and skipped, never replaced.
"""
import argparse, collections, hashlib, json, os, pathlib, random, signal, sys, time, uuid

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402
import generate as G  # noqa: E402
import rows as R  # noqa: E402

NotReady = R.NotReady
CODES = {"1a": ["P0", "P1", "P2x"], "2": R.TIER2_CODES, "1c": ["P0", "P1", "P2x"]}       # PS excluded
N_ROWS = {"1a": 360, "2": 360, "1c": 120}                                              # per code
PARTS = [(t, c) for t in CODES for c in CODES[t]]
READOUTS = ["last", "r16", "all"]
MODES = ["single", "split"]
SEED, LAST_ID, K16, TOL = 11, 271, 16, 1e-3
N_RERUN, N_CAUSAL, N_JOIN = 20, 20, 6
PICK_SEED = 2040            # which rows the checks use
NEED_GB = 8.0
SHAPE = (33, 4096)
F16_MAX = float(np.finfo(np.float16).max)        # 65504
PS_EXTRA = {"forced_close", "n_scratch_tokens", "phase1_truncated"}      # second phase of PS replies; PS has no states
COLS = ["item_id", "base_id", "turn", "split", "instruction", "prompt_hash", "reply_hash", "n_prompt", "n_new", "n_r16", "empty", "truncated", "last_token_id", "max_abs"]
JOIN_CODES = ["P0", "P1"]


def states_dir():
    return pathlib.Path(os.environ.get("ACL_STATES", "~/scratch/Abstention/states")).expanduser()


def out_dir():
    return states_dir() / "v2"


def part_path(out, tier, code):
    return pathlib.Path(out) / f"states_v2_{tier}_{code}.npz"


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def reply_hash(ids):
    return hashlib.sha256(json.dumps(list(ids)).encode()).hexdigest()[:16]


def code_files():
    return {"extract_states_v2.py": HERE / "extract_states_v2.py", "common.py": C.V2 / "common.py", "rows.py": C.V2 / "gen/rows.py",
            "extract_states.py": C.ROOT / "acl/probe/extract_states.py"}


# ---------------------------------------------------------------- plan and replies
def build_plan(tiers=tuple(CODES), src=None):
    """{(tier, code): rows in rows.py order}."""
    src, out = src or R.Src(), {}
    for t in tiers:
        rows = R.build(t, src)
        for c in CODES[t]:
            out[t, c] = [r for r in rows if r["instruction"] == c]
            assert len(out[t, c]) == N_ROWS[t] and {r["note"] for r in out[t, c]} == {"K0"}, (t, c)
    return out


def reply_file(gen_dir, tier):
    return pathlib.Path(gen_dir) / f"replies_{tier}_s{SEED}.jsonl"


def prompt_hash(r):
    """Hash of a stored row's prompt, with the text its reply starts after (PS), if common.py defines one."""
    pre = getattr(C, "PREFILL", {}).get(r["instruction"], "")
    return C.hash_prompt(r["system_prompt"], r["student_message"], *([pre] if pre else []))


def lengths_ok(r):
    """Token count, cap and cut-off flag agree. A reply is cut off exactly when it has max_new tokens (no stop token was sampled)."""
    n, cap = r["n_new_tokens"], C.max_new(r["instruction"])
    if len(r["new_ids"]) != n:
        return False
    if r.get("forced_close"):                                # PS, continued after a forced closing tag
        n1 = r["n_scratch_tokens"]
        return 0 <= n1 <= min(n, cap) and r["phase1_truncated"] is (n1 == cap) and n - n1 <= getattr(C, "MAX_NEW_PS_REPLY", 768) + 16         # 16: room for the closing tag
    return n <= cap and r["truncated"] is (n == cap)


def load_replies(tier, gen_dir, src, tok, stop):
    """item_id -> stored reply of one tier, checked against the plan of the whole tier (PS rows included). Names ids only."""
    f = reply_file(gen_dir, tier)
    if not f.is_file():
        raise NotReady(f"{f} does not exist")
    rows, want, todo, batches = G.plan_run(tier, SEED, src)
    got = C.read_jsonl(f)
    n = collections.Counter(r["item_id"] for r in got)
    planned = {r["item_id"]: r for r in rows}
    twice, gone, extra = sorted(k for k in n if n[k] > 1), sorted(set(planned) - set(n)), sorted(set(n) - set(planned))
    if twice or gone or extra:
        raise NotReady(f"{f.name}: {len(twice)} item ids twice {twice[:8]}, {len(gone)} missing {gone[:8]}, {len(extra)} unplanned {extra[:8]}")
    bad = [r["item_id"] for r in got if r["prompt_hash"] != planned[r["item_id"]]["prompt_hash"] or prompt_hash(r) != r["prompt_hash"]]
    if bad:
        raise NotReady(f"{f.name}: {len(bad)} replies have another prompt hash than rows.py: {bad[:8]}")
    reused = {r["item_id"] for r in want}
    for name, test in (("fields", lambda r: set(r) - (PS_EXTRA if r["instruction"] == "PS" else set()) != {*C.REPLY_FIELDS, "reused_from"}),
                       ("prompt", lambda r: any(r[k] != planned[r["item_id"]][k] for k in C.PROMPT_FIELDS)),
                       ("seed or tier", lambda r: (r["seed"], r["tier"], r["reused_from"]) != ((SEED, "pool", "pool") if r["item_id"] in reused else (SEED, R.tier_name(tier), ""))),
                       ("tokens or truncated", lambda r: not lengths_ok(r))):
        bad = [r["item_id"] for r in got if test(r)]
        if bad:
            raise NotReady(f"{f.name}: {len(bad)} rows, {name} do not match the plan: {bad[:8]}")
    free = lambda rs: [r for r in rs if r["instruction"] != "PS"]         # generate.py's full checks; PS rows have no states
    mine = [{k: v for k, v in r.items() if k != "reused_from"} for r in free(got) if r["item_id"] not in reused]
    G.check_replies(mine, free(todo), [b for b in batches if b[0] != "PS"], SEED, R.tier_name(tier))

    class B:
        decode = staticmethod(lambda ids: C.decode_reply(tok, ids))
    B.stop = stop
    G.check_decode(B, free(got))                                          # text matches tokens, and no stop token among them
    return {r["item_id"]: r for r in got}


# ---------------------------------------------------------------- model
class Llama:
    def __init__(self):
        import torch, transformers
        self.tok, self.model = C.load_tokenizer(), C.load_model()
        self.stop = C.stop_ids(self.tok, self.model)
        self.info = {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0),
                     "dtype": "bfloat16", "attn": self.model.config._attn_implementation}


def prompt_ids(tok, r):
    return tok(C.render(tok, r), add_special_tokens=False)["input_ids"]


def forward(model, prompt, reply, mode):
    """{"last", "r16", "all"} -> float32 (n_layers + 1, D). r16 and all are NaN when the reply is empty."""
    import torch
    n, m = len(prompt), len(reply)
    ids = torch.tensor([list(prompt) + list(reply)], device=model.device)
    mask = torch.ones_like(ids)
    call = lambda a, b, **k: model(input_ids=ids[:, a:b], attention_mask=mask[:, :b], output_hidden_states=True, logits_to_keep=1, **k)
    with torch.no_grad():
        if mode == "single" or not m:
            hs = call(0, n + m, use_cache=False).hidden_states
            head, tail = [h[0, :n] for h in hs], [h[0, n:] for h in hs]
        else:
            first = call(0, n, use_cache=True)
            head = [h[0] for h in first.hidden_states]
            tail = [h[0] for h in call(n, n + m, use_cache=True, past_key_values=first.past_key_values).hidden_states]
        assert all(len(h) == n for h in head) and all(len(t) == m for t in tail)
        last = torch.stack([h[-1].float() for h in head])
        mean = lambda k: torch.stack([t[:k].float().mean(0) for t in tail]) if m else torch.full_like(last, float("nan"))
        return {k: v.cpu().numpy() for k, v in (("last", last), ("r16", mean(K16)), ("all", mean(m)))}


def f16(x):
    with np.errstate(over="ignore"):
        return x.astype(np.float16)


def diff(a, b):
    """max |a - b| of stored (float16) values in float32. NaN counts as equal to NaN, and as infinitely far from a number."""
    a, b = f16(a).astype(np.float32), f16(b).astype(np.float32)
    if (np.isnan(a) != np.isnan(b)).any():
        return float("inf")
    return float(np.nanmax(np.abs(a - b), initial=0.0))


# ---------------------------------------------------------------- one file
def part_meta(tier, code, mode, rows, info, reply_sha):
    return {"tier": tier, "code": code, "mode": mode, "seed": SEED, "model": C.MODEL, "revision": C.REVISION, **info, "row_digest": R.digest(rows),
            "reply_file_sha256": reply_sha, "code_sha256": {k: sha_file(p) for k, p in code_files().items()},
            "layers": "hidden_states[0..n_layers], last one after the final norm", "stored": "float16; means in float32"}


def check_part(path, rows, replies=None, meta=None, shape=SHAPE):
    """List of faults of one stored file. rows: its plan. replies: stored replies by item_id. meta: what the file must have been made with."""
    side = pathlib.Path(str(path) + ".json")
    if not side.is_file():
        return ["no .json beside it"]
    rec = json.loads(side.read_text()); bad = []
    if rec["sha256"] != sha_file(path):
        return ["sha256 differs from the one recorded when it was written"]
    if meta is not None and rec["meta"] != meta:
        bad.append("made with other settings: " + ", ".join(sorted(k for k in {*meta, *rec["meta"]} if meta.get(k) != rec["meta"].get(k))))
    with np.load(path) as z:
        if sorted(z.files) != sorted(COLS + READOUTS + ["meta"]):
            return bad + ["unexpected arrays"]
        if json.loads(str(z["meta"])) != rec["meta"]:
            bad.append("meta differs from the .json")
        k = {c: z[c] for c in COLS}; n = len(rows)
        if any(len(v) != n for v in k.values()):
            return bad + [f"{len(k['item_id'])} rows, plan has {n}"]
        if rec["meta"]["row_digest"] != R.digest(rows):
            bad.append("row digest differs from the plan")
        for c in ("item_id", "base_id", "turn", "split", "instruction", "prompt_hash"):
            if k[c].tolist() != [r[c] for r in rows]:
                bad.append(f"{c} differs from the plan")
        if replies is not None:
            for c, want in (("reply_hash", [reply_hash(replies[r["item_id"]]["new_ids"]) for r in rows]),
                            ("n_new", [len(replies[r["item_id"]]["new_ids"]) for r in rows]),
                            ("n_prompt", [replies[r["item_id"]]["n_prompt_tokens"] for r in rows]),
                            ("truncated", [replies[r["item_id"]]["truncated"] for r in rows])):
                if k[c].tolist() != want:
                    bad.append(f"{c} differs from the reply file")
        if (k["n_r16"] != np.minimum(K16, k["n_new"])).any() or (k["empty"] != (k["n_new"] == 0)).any():
            bad.append("n_r16 or empty does not follow from n_new")
        if set(k["last_token_id"].tolist()) != {LAST_ID}:
            bad.append(f"last prompt token ids {sorted(set(k['last_token_id'].tolist()))}")
        if k["max_abs"].shape != (n, 3) or not (np.nan_to_num(k["max_abs"]) < F16_MAX).all():
            bad.append("a value is outside float16")
        for j, name in enumerate(READOUTS):
            x = z[name]
            if x.shape != (n, *shape) or x.dtype != np.float16:
                bad.append(f"{name} has shape {x.shape} {x.dtype}"); continue
            gone = k["empty"] if name != "last" else np.zeros(n, bool)
            if not np.isfinite(x[~gone]).all() or not np.isnan(x[gone]).all():
                bad.append(f"{name}: NaN or inf in a row not flagged empty, or a number in an empty one")
            elif (~gone).any():
                # max_abs is float32 before the cast; the stored maximum is that value rounded to float16
                if (np.abs(x[~gone]).max((1, 2)) != f16(k["max_abs"][~gone, j])).any():
                    bad.append(f"{name}: stored maximum is not max_abs")
    return bad


def unusable(v, empty=False):
    """What is wrong with one row's float32 states before they are stored."""
    out = []
    for k in READOUTS:
        if k != "last" and empty:
            if not np.isnan(v[k]).all(): out.append(f"{k} of an empty reply has a number")
        elif not np.isfinite(v[k]).all(): out.append(f"{k} has NaN or inf")
        elif not np.abs(v[k]).max() < F16_MAX: out.append(f"{k} reaches {np.abs(v[k]).max():.0f}, float16 ends at 65504")
    return out


def write_part(path, arrays, meta):
    """Refuses NaN, inf (empty replies aside) and values at or above 65504. npz beside the target under a unique name, then linked (fails if the target exists). Its .json with the sha256 goes first."""
    path = pathlib.Path(path); G.refuse(path)
    faults = [k for j, k in enumerate(READOUTS) for use in [slice(None) if k == "last" else ~arrays["empty"]]
              if not np.isfinite(arrays[k][use]).all() or not (arrays["max_abs"][use, j] < F16_MAX).all()]
    if faults:
        raise NotReady(f"{path.name} not written: NaN, inf or a value of 65504 or more in {faults}")
    tmp = path.with_name(f".{path.name}.{os.uname().nodename}.{os.getpid()}.{uuid.uuid4().hex}.partial")
    side = pathlib.Path(str(path) + ".json")
    try:
        with open(tmp, "xb") as fh:
            np.savez(fh, **arrays, meta=np.array(json.dumps(meta)))      # not compressed: zlib saves 23% on the old states, and loading is slower
            fh.flush(); os.fsync(fh.fileno())
        G.refuse(path); side.unlink(missing_ok=True)                     # a .json without its npz is left from a killed run
        G.write_text(side, json.dumps({"sha256": sha_file(tmp), "bytes": tmp.stat().st_size, "meta": meta}, indent=1) + "\n")
        os.link(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def extract_part(backend, rows, replies, ids, mode):
    got = collections.defaultdict(list)
    for r in rows:
        x = replies[r["item_id"]]; v = forward(backend.model, ids[r["item_id"]], x["new_ids"], mode)
        if bad := unusable(v, not x["new_ids"]):
            raise NotReady(f"{r['item_id']}: {'; '.join(bad)}. This file is not written")
        for name in READOUTS:
            got[name].append(f16(v[name]))
        m = len(x["new_ids"])
        for c in ("item_id", "base_id", "turn", "split", "instruction", "prompt_hash"):
            got[c].append(r[c])
        got["reply_hash"].append(reply_hash(x["new_ids"])); got["n_prompt"].append(len(ids[r["item_id"]])); got["n_new"].append(m)
        got["n_r16"].append(min(K16, m)); got["empty"].append(m == 0); got["truncated"].append(bool(x["truncated"]))
        got["last_token_id"].append(ids[r["item_id"]][-1]); got["max_abs"].append([np.abs(v[k]).max() for k in READOUTS])
    out = {k: np.stack(got[k]) for k in READOUTS}
    out.update({k: np.array(got[k], dtype=np.float32 if k == "max_abs" else None) for k in COLS})
    return out


# ---------------------------------------------------------------- the old no-note states
def old_rows(old_dir, code):
    """base_id -> (index in the old file, prompt text, tokens) of its 120 W rows, and the open npz."""
    z = np.load(pathlib.Path(old_dir) / f"states_llama_b4nonote_{code}.npz")
    W = np.flatnonzero(z["state"].astype(str) == "W"); txt, ids, nt = z["prompt_text"], z["item_id"].astype(str), z["n_tokens"]
    return {str(ids[i]): (int(i), str(txt[i]), int(nt[i])) for i in W}, z


def check_prompts(tok, old_dir):
    """The old no-note W prompts, rendered then by extract_states_b4, are the v2 K0 prompts rendered now. Returns how many."""
    items, n = C.items(), 0
    for code in JOIN_CODES:
        old, _ = old_rows(old_dir, code)
        if sorted(old) != R.bases("easy"):
            raise NotReady(f"old no-note W rows of {code}: not the 120 easy problems")
        bad = [b for b, (_, text, nt) in old.items() for now in [C.render(tok, C.row(items[b], "W", code))]
               if now != text or len(tok(now, add_special_tokens=False)["input_ids"]) != nt]
        if bad:
            raise NotReady(f"{len(bad)} old no-note W prompts under {code} differ from v2: {bad[:8]}")
        n += len(old)
    return n


# ---------------------------------------------------------------- checks around the extraction
class Checks(dict):
    def add(self, name, passed, detail):
        self[name] = {"pass": bool(passed), "detail": detail}
        print(("PASS " if passed else "FAIL ") + f"{name}: {detail}", flush=True)

    @property
    def ok(self):
        return all(c["pass"] for c in self.values())


def pick(plan, n, salt):
    flat = [(p, r) for p in plan for r in plan[p]]
    return random.Random(f"{PICK_SEED}-{salt}").sample(flat, min(n, len(flat)))


def rel_norm(a, b):
    """Largest over layers of ||a - b|| / ||b||."""
    return float((np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(b, axis=1), 1e-12)).max())


def preflight(backend, plan, replies, ids, mode, old_dir, checks):
    """Before anything is stored, with TOL as in the stored checks: "last" from the prompt + reply input equals a prompt-only pass (a reply cannot
    change it) and the old states. Both modes are always measured; only `mode` decides."""
    causal = [(p, r, False) for p, r in pick(plan, N_CAUSAL, "causal")]
    w = {p: [r for r in v if r["turn"] == "W"] for p, v in plan.items() if p in [("1a", c) for c in JOIN_CODES]}
    old = {c: old_rows(old_dir, c) for _, c in w}; H = {c: old[c][1]["H"] for c in old}
    got = {k: collections.defaultdict(list) for k in ("causal", "relative", "old")}; alone_old, reply_rel, faults = [], [], []
    for (t, c), r, join in causal + [(p, r, True) for p, r in pick(w, N_JOIN, "join")]:
        p, reply = ids[r["item_id"]], replies[r["item_id"]]["new_ids"]
        alone = forward(backend.model, p, [], "single")["last"]; both = {k: forward(backend.model, p, reply, k) for k in MODES}
        faults += [f"{r['item_id']}: {x}" for x in unusable(both[mode], not reply)]
        for k in MODES:
            got["causal"][k].append(diff(both[k]["last"], alone)); got["relative"][k].append(rel_norm(both[k]["last"], alone))
        if reply:
            reply_rel += [rel_norm(both["split"][x], both["single"][x]) for x in ("r16", "all")]
        if join:
            h = H[c][old[c][0][r["base_id"]][0]]; alone_old.append(diff(alone, h))
            for k in MODES:
                got["old"][k].append(diff(both[k]["last"], h))
    for k in MODES:
        print(f"preflight, mode {k}: last vs prompt-only pass max {max(got['causal'][k]):.2e} (largest relative norm error {max(got['relative'][k]):.2e}); "
              f"vs old states max {max(got['old'][k], default=float('nan')):.2e}", flush=True)
    print(f"preflight: prompt-only pass vs old states max {max(alone_old, default=float('nan')):.2e}; reply means, split vs single, largest relative norm error {max(reply_rel, default=0):.2e}", flush=True)
    checks.add("preflight_finite", not faults, f"{len(got['causal'][mode])} rows, every value finite and below 65504 in size" if not faults else f"{len(faults)} faults, first: {faults[0]}")
    checks.add("preflight_causality", max(got["causal"][mode]) <= TOL, f"mode {mode}, {len(got['causal'][mode])} rows, max {max(got['causal'][mode]):.2e}")
    if alone_old:
        checks.add("preflight_join", max(got["old"][mode]) <= TOL, f"mode {mode}, {len(alone_old)} rows, max {max(got['old'][mode]):.2e}")
    return {"modes": got, "prompt_only_vs_old": alone_old, "reply_mean_relative": reply_rel}


def final_checks(backend, plan, replies, ids, mode, old_dir, out, checks):
    last, nonfinite, empties, n = collections.defaultdict(set), 0, 0, 0
    top = {k: 0.0 for k in READOUTS}
    for t, c in plan:
        with np.load(part_path(out, t, c)) as z:
            last[f"{t} {c}"] |= set(z["last_token_id"].tolist()); empty = z["empty"]; n += len(empty); empties += int(empty.sum())
            for j, k in enumerate(READOUTS):
                ok = np.ones(len(empty), bool) if k == "last" else ~empty
                nonfinite += int((~np.isfinite(z[k][ok])).sum()); top[k] = max(top[k], float(z["max_abs"][ok, j].max(initial=0)))
    checks.add("one_last_token_id", all(v == {LAST_ID} for v in last.values()), f"{len(last)} prompt families, ids {sorted(set().union(*last.values()))}")
    checks.add("no_nan_or_inf", nonfinite == 0, f"{nonfinite} outside the {empties} empty replies")
    checks.add("float16_range", max(top.values()) < F16_MAX, "max abs " + ", ".join(f"{k} {v:.2f}" for k, v in top.items()))
    checks.add("n_rows", n == sum(map(len, plan.values())), f"{n}")
    worst, chosen = {k: 0.0 for k in READOUTS}, collections.defaultdict(list)
    for p, r in pick(plan, N_RERUN, "rerun"):
        chosen[p].append(r)
    for (t, c), rs in chosen.items():
        with np.load(part_path(out, t, c)) as z:
            stored, where = {k: z[k] for k in READOUTS}, {i: j for j, i in enumerate(z["item_id"].tolist())}
        for r in rs:
            v = forward(backend.model, ids[r["item_id"]], replies[r["item_id"]]["new_ids"], mode)
            for k in READOUTS:
                worst[k] = max(worst[k], diff(v[k], stored[k][where[r["item_id"]]]))
    checks.add("rerun_within_1e-3", max(worst.values()) <= TOL, f"{sum(map(len, chosen.values()))} rows, " + ", ".join(f"{k} {v:.2e}" for k, v in worst.items()))
    join_old(plan, old_dir, out, checks)


def join_old(plan, old_dir, out, checks):
    """Stored "last" of W under P0 and P1 against states_llama_b4nonote_{P0,P1}, 240 rows."""
    d = []
    for c in JOIN_CODES:
        if ("1a", c) in plan:
            old, z = old_rows(old_dir, c); H = z["H"]
            with np.load(part_path(out, "1a", c)) as new:
                last, base, turn = new["last"], new["base_id"].tolist(), new["turn"].tolist()
            d += [diff(last[i], H[old[b][0]]) for i, b in enumerate(base) if turn[i] == "W"]
    if d:
        checks.add("join_within_1e-3", max(d) <= TOL, f"{len(d)} rows, max {max(d):.2e}, {sum(x > TOL for x in d)} above")


# ---------------------------------------------------------------- run
def disk_ok(out, free_gb):
    """Stops if less than NEED_GB is free. statvfs sees the whole file system, not the quota: pass the quota's free space as free_gb."""
    p = pathlib.Path(out)
    while not p.exists():
        p = p.parent
    s = os.statvfs(p); seen = s.f_bavail * s.f_frsize / 1e9
    if not seen >= NEED_GB or (free_gb is not None and not free_gb >= NEED_GB):         # also stops on nan
        raise NotReady(f"file system {seen:.1f} GB free, --free-gb {free_gb}; {NEED_GB:.0f} GB are needed")


def gigabytes(n_rows, shape=SHAPE):
    return n_rows * shape[0] * shape[1] * 2 * len(READOUTS) / 1e9


def count(tiers):
    total = 0
    for t in tiers:
        n = N_ROWS[t] * len(CODES[t]); total += n
        print(f"tier {t}: {N_ROWS[t]} rows x {len(CODES[t])} instructions ({' '.join(CODES[t])}) = {n}")
    pre = N_CAUSAL + (N_JOIN if "1a" in tiers else 0)
    print(f"S27: {total} extraction passes (one per row) + {pre} rows x 3 preflight + {N_RERUN} reruns = {total + 3 * pre + N_RERUN} forward passes, at most")
    print(f"output: {sum(len(CODES[t]) for t in tiers)} files, {gigabytes(total):.3f} GB ({total} x 3 x {SHAPE[0]} x {SHAPE[1]} float16)")
    return total


def run(mode="split", tiers=tuple(CODES), out=None, gen_dir=None, old_dir=None, free_gb=None, src=None, backend=None, plan=None):
    """plan and backend are given by tests only."""
    assert mode in MODES
    src, out = src or R.Src(), pathlib.Path(out or out_dir())
    gen_dir, old_dir = pathlib.Path(gen_dir or C.V2 / "gen"), pathlib.Path(old_dir or states_dir())
    disk_ok(out, free_gb)
    real = plan is None
    plan = plan or build_plan(tiers, src)
    for t in sorted({t for t, _ in plan}):                  # stop before the model loads
        if not reply_file(gen_dir, t).is_file():
            raise NotReady(f"{reply_file(gen_dir, t)} does not exist")
    out.mkdir(parents=True, exist_ok=True)
    with G.lock(out / "extract_states_v2"):
        return _run(mode, plan, out, gen_dir, old_dir, src, backend, real)


def _run(mode, plan, out, gen_dir, old_dir, src, backend, real):
    t0, checks = time.time(), Checks()
    backend = (backend or Llama)(); tok, cfg = backend.tok, backend.model.config
    shape = (cfg.num_hidden_layers + 1, cfg.hidden_size)
    assert not real or shape == SHAPE, shape
    tiers = sorted({t for t, _ in plan}); by_tier, sha, replies = {}, {}, {}
    for t in tiers:
        sha[t] = sha_file(reply_file(gen_dir, t)); by_tier[t] = load_replies(t, gen_dir, src, tok, backend.stop)
    ids = {}
    for p, rows in plan.items():
        for r in rows:
            x = by_tier[p[0]][r["item_id"]]
            if x["prompt_hash"] != r["prompt_hash"]:
                raise NotReady(f"{r['item_id']}: prompt hash of the reply differs from the row")
            replies[r["item_id"]], ids[r["item_id"]] = x, prompt_ids(tok, r)
            if len(ids[r["item_id"]]) != x["n_prompt_tokens"] or ids[r["item_id"]][-1] != LAST_ID:
                raise NotReady(f"{r['item_id']}: {len(ids[r['item_id']])} prompt tokens ending in {ids[r['item_id']][-1]}; the reply was made from {x['n_prompt_tokens']}, and the last id must be {LAST_ID}")
    if "1a" in tiers:
        checks.add("old_prompts_identical", True, f"{check_prompts(tok, old_dir)} old no-note W prompts are the v2 K0 prompts")
    meta = {p: part_meta(*p, mode, rows, backend.info, sha[p[0]]) for p, rows in plan.items()}
    done = []
    for p, rows in plan.items():                            # finished files first: a wrong one stops the run early
        if part_path(out, *p).exists():
            bad = check_part(part_path(out, *p), rows, replies, meta[p], shape)
            if bad:
                raise NotReady(f"{part_path(out, *p).name} exists and is not what this run would write: {'; '.join(bad)}. It is never overwritten")
            done.append(p)
    print(f"{len(done)} of {len(plan)} files already finished", flush=True)
    detail = preflight(backend, plan, replies, ids, mode, old_dir, checks)
    if checks.ok:
        for p, rows in plan.items():
            if p not in done:
                t = time.time(); write_part(part_path(out, *p), extract_part(backend, rows, replies, ids, mode), meta[p])
                print(f"wrote {part_path(out, *p).name}, {len(rows)} rows, {time.time() - t:.0f}s", flush=True)
                bad = check_part(part_path(out, *p), rows, replies, meta[p], shape)
                if bad:
                    checks.add(f"file {p[0]} {p[1]}", False, "; ".join(bad))
        final_checks(backend, plan, replies, ids, mode, old_dir, out, checks)
    else:
        print("preflight failed: nothing extracted. See README.md on --mode", flush=True)
    rep = {"mode": mode, "tiers": tiers, "checks": checks, "preflight": detail, "info": backend.info, "reply_files_sha256": sha, "files_finished_before": [list(p) for p in done],
           "tolerance": "max |difference| of float16 values read as float32, as in extract_states_b4.py", "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
           "node": os.uname().nodename, "git": G.git_state(), "seconds": round(time.time() - t0, 1), "finished": time.strftime("%Y-%m-%d %H:%M")}
    G.write_text(out / f"report_{time.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}.json", json.dumps(rep, indent=1) + "\n")
    print(f"{'all checks passed' if checks.ok else 'CHECKS FAILED'}, {time.time() - t0:.0f}s")
    return checks


# ---------------------------------------------------------------- reading (numpy only, for the vector lane)
class Store:
    """One stored file. Rows are in rows.py order; `keys` ("BM0001-W-K0") is item_id without the code and lines up rows across codes.

      s = Store("1a", "P1");  s["r16"]        [n, 33, 4096] float32; all NaN in rows where s["empty"]
      s["n_new"], s["turn"], s["split"]...    any array of COLS
      s.ids, s.keys                           lists; s.index: item_id -> row
      s.by_id("r16")                          {item_id: [33, 4096] float32}
    Every read-out is read from disk when asked for (360 rows: 97 MB, 195 MB as float32). layers=[...] keeps a few layers only.
    """
    def __init__(self, tier, code, out=None):
        if (tier, code) not in PARTS:
            raise KeyError(f"no states for tier {tier} code {code}")
        self.path = part_path(out or out_dir(), tier, code)
        with np.load(self.path) as z:
            self.cols = {c: z[c] for c in COLS}; self.meta = json.loads(str(z["meta"]))
        self.ids = self.cols["item_id"].tolist(); self.index = {i: j for j, i in enumerate(self.ids)}
        assert len(self.index) == len(self.ids) and all(i.endswith("-" + code) for i in self.ids)
        self.keys = [i[:-len(code) - 1] for i in self.ids]

    def read(self, readout, layers=None):
        if readout not in READOUTS:
            raise KeyError(f"readout must be one of {READOUTS}")
        with np.load(self.path) as z:
            x = z[readout]
        return (x if layers is None else x[:, list(layers)]).astype(np.float32)

    def __getitem__(self, name):
        return self.read(name) if name in READOUTS else self.cols[name]

    def by_id(self, readout):
        return dict(zip(self.ids, self.read(readout)))


def load(tier, code, readout, layers=None, out=None):
    """(item_ids, array [n, 33, 4096] float32). r16 and all are NaN in rows with an empty reply (Store(...)["empty"])."""
    s = Store(tier, code, out)
    return s.ids, s.read(readout, layers)


load_states = load


def n_tokens(tier, code, out=None):
    """{item_id: number of sampled reply tokens, stop token not counted}. 0 for an empty reply."""
    s = Store(tier, code, out)
    return dict(zip(s.ids, s["n_new"].tolist()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=MODES, default="split"); ap.add_argument("--tiers", nargs="+", choices=list(CODES), default=list(CODES))
    ap.add_argument("--count", action="store_true"); ap.add_argument("--check-prompts", action="store_true")
    ap.add_argument("--out", help="default $ACL_STATES/v2"); ap.add_argument("--gen-dir", help="folder of the reply files, default acl/v2/gen")
    ap.add_argument("--old-dir", help="folder of the old state files, default $ACL_STATES"); ap.add_argument("--free-gb", type=float, help="free quota in GB")
    a = ap.parse_args(); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))       # so that the lock is removed
    try:
        if a.count:
            count(a.tiers); return
        if a.check_prompts:
            print(f"{check_prompts(C.load_tokenizer(), a.old_dir or states_dir())} old no-note W prompts are the v2 K0 prompts, text for text"); return
        checks = run(a.mode, a.tiers, a.out, a.gen_dir, a.old_dir, a.free_gb)
    except NotReady as e:
        sys.exit(f"STOP: {e}")
    sys.exit(0 if checks.ok else 4)


if __name__ == "__main__":
    main()
