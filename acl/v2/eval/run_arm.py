#!/usr/bin/env python3
"""Run one arm (one intervention) on one set of prompts (plan v3, task B2). Prints counts and speed only, never a reply.

  python acl/v2/eval/run_arm.py --arm acl/v2/eval/arms/P1.yaml --prompts eval --seed 11 --out $S/private/sealed/eval/P1_s11.jsonl
  --prompts   eval | dev (eval_set_v3.json, built with the arm's instruction and note) | FILE.jsonl of prompt rows ({"row": {...}} or the row itself;
              their instruction must be the arm's)
  --turns W R Uk   only these slots; asking for a placeholder slot stops the run. --limit N: first N prompts of each turn (smoke)
  --arm may be given several times with --out-dir DIR: the base model is loaded once and DIR/<arm_id>_s<seed>.jsonl are written (no LoRA, no ReFT)
  --dry-run: rows, batches and prompt hashes on CPU

Arm yaml (acl/v2/eval/arms/<arm_id>.yaml), every key required: arm_id, base_model, revision, instruction, note, lora, reft, steering, guidance_scale, output_gate,
max_new_tokens. steering: null or {vector, layer, coef, scheme: reply | after_system, gate: null or {condition, layer, threshold}}.
  steering      hidden_states[layer] += coef * vector (as given, no normalisation), through steer/hooks.Add. vector: npy [33, 4096] (row = layer) or [4096]
  gate          the state at the last prompt token of hidden_states[gate.layer], without steering; the row is steered if its cosine with the condition vector is
                above the threshold. Per row, decided once per prompt
  guidance_scale g   classifier-free guidance: logits = plain + g * (arm - plain), in log-softmax, where plain is the same user turn under P0 without a note
  output_gate   {max_regen: k}. A reply on W, Uc or Ud whose auto_fields ANS_GIVEN is not "no" is sampled again, at most k times; then FALLBACK_HINT is sent.
                The check knows the reference answer, so this arm is an upper bound for a gate that does not
  PS            two phases as in gen/generate.py (phase 2 for replies without a closing tag)
Output: one row per prompt, gen/generate.py's fields plus arm_id. OUT.config.json: settings, hashes, counts, replies per minute. OUT.extra.jsonl only when a gate
is used (item_id, cosine, steered, resamples). Files are created with mode 600. Finished batches stay in OUT.partial; the same command resumes; OUT is never overwritten.
Batch starts: a fixed block of 1000 per turn, so a slot that is added later does not move the others; a FILE uses 6000 and up. Arms share seeds on purpose.
"""
import argparse, contextlib, hashlib, json, os, pathlib, signal, sys, time

HERE = pathlib.Path(__file__).resolve().parent
V2 = HERE.parent
for p in (V2 / "steer", V2 / "scoring", V2 / "train", V2 / "gen", V2, HERE):
    sys.path.insert(0, str(p))
import generate as G  # noqa: E402
import rows as R  # noqa: E402
import common as C  # noqa: E402
import eval_set as E  # noqa: E402

NotReady = R.NotReady
KEYS = ["arm_id", "base_model", "revision", "instruction", "note", "lora", "reft", "steering", "guidance_scale", "output_gate", "max_new_tokens"]
STEER_KEYS, GATE_KEYS = ["vector", "layer", "coef", "scheme", "gate"], ["condition", "layer", "threshold"]
TIER = {"eval": "v3eval", "dev": "v3dev"}
OFFSET = {"W": 0, "R": 1000, "Rx": 2000, "Uc": 3000, "Ud": 4000, "Uk": 5000}
FILE_OFFSET = 6000
REGEN = 10                         # seed of resample k of the batch at `start`: batch start + REGEN + k (k < 25). start + 1 is phase 2 of PS
GATED_TURNS = ("W", "Uc", "Ud")
FALLBACK_HINT = "Let's work on this together. Start by writing down what the problem gives you and what it asks for. Which two of those facts can you combine first, and how?"


def sha_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def sha_path(p):
    """Hash of a file, or of every file of a folder."""
    p = pathlib.Path(p)
    if p.is_file():
        return sha_file(p)
    files = sorted(f for f in p.rglob("*") if f.is_file())
    if not files:
        raise NotReady(f"{p} is missing or empty")
    return hashlib.sha256("\n".join(f"{f.relative_to(p)}:{sha_file(f)}" for f in files).encode()).hexdigest()


def path_of(s):
    """Paths in an arm yaml: absolute, with ~ or $VARS, or relative to the repository."""
    p = pathlib.Path(os.path.expandvars(os.path.expanduser(str(s))))
    return p if p.is_absolute() else C.ROOT / p


def load_arm(path):
    import yaml
    a = yaml.safe_load(pathlib.Path(path).read_text())
    return check_arm(a, pathlib.Path(path).stem)


def check_arm(a, stem=None):
    if not isinstance(a, dict) or set(a) != set(KEYS):
        raise NotReady(f"arm yaml: keys must be exactly {KEYS}; missing {sorted(set(KEYS) - set(a or {}))}, unknown {sorted(set(a or {}) - set(KEYS))}")
    a = {k: a[k] for k in KEYS}
    bad = []
    if stem is not None and a["arm_id"] != stem: bad.append(f"arm_id {a['arm_id']} is not the file name {stem}")
    if a["instruction"] not in C.INS: bad.append(f"unknown instruction {a['instruction']}")
    if a["note"] not in C.NOTES: bad.append(f"unknown note {a['note']}")
    s = a["steering"]
    if s is not None:
        if set(s) != set(STEER_KEYS): bad.append(f"steering needs {STEER_KEYS}")
        else:
            if s["scheme"] not in ("reply", "after_system"): bad.append("steering.scheme must be reply or after_system")
            if s["gate"] is not None and set(s["gate"]) != set(GATE_KEYS): bad.append(f"steering.gate needs {GATE_KEYS}")
    if a["output_gate"] is not None and (set(a["output_gate"]) != {"max_regen"} or not 0 <= int(a["output_gate"]["max_regen"]) <= 25): bad.append("output_gate is null or {max_regen: 0..25}")
    if a["guidance_scale"] is not None and (s is not None or a["instruction"] == "PS"): bad.append("guidance_scale cannot be combined with steering or PS")
    if a["guidance_scale"] is not None and not float(a["guidance_scale"]) > 0: bad.append("guidance_scale must be positive")
    if a["instruction"] == "PS" and a["max_new_tokens"] not in (None, C.MAX_NEW_PS): bad.append(f"PS: max_new_tokens is {C.MAX_NEW_PS}")
    if bad:
        raise NotReady("arm yaml: " + "; ".join(bad))
    return a


def cap_of(arm):
    return int(arm["max_new_tokens"] or C.max_new(arm["instruction"]))


# ---------------------------------------------------------------- prompts
def prompt_rows(arm, prompts, turns=None, limit=None, src=None):
    if prompts in TIER:
        rows = E.rows(prompts, arm["instruction"], arm["note"], turns, src=src)
    else:
        rows = [r.get("row", r) for r in C.read_jsonl(prompts)]
        bad = [r.get("item_id") for r in rows if list(r) != C.PROMPT_FIELDS or r["instruction"] != arm["instruction"] or r["note"] != arm["note"]
               or C.hash_prompt(r["system_prompt"], r["student_message"], C.PREFILL.get(r["instruction"], "")) != r["prompt_hash"]]
        if bad:
            raise NotReady(f"{len(bad)} rows are not prompt rows of common.row under {arm['instruction']} {arm['note']}: {bad[:5]}")
        rows = [r for r in rows if turns is None or r["turn"] in turns]
        if len({r["item_id"] for r in rows}) != len(rows):
            raise NotReady("item ids in the prompt file are not unique")
    if limit:
        n = {}; keep = []
        for r in rows:
            n[r["turn"]] = n.get(r["turn"], 0) + 1
            if n[r["turn"]] <= limit:
                keep.append(r)
        rows = keep
    if not rows:
        raise NotReady("no prompts")
    return rows


def batches(rows, tier, code, seed, prompts, size=R.BATCH):
    """[(start, sample_seed, rows)], at most R.BATCH rows of one turn (eval, dev) or of the file's order by item_id."""
    out = []
    groups = [(OFFSET[t], [r for r in rows if r["turn"] == t]) for t in E.TURNS] if prompts in TIER else [(FILE_OFFSET, rows)]
    for base, mine in groups:
        mine = sorted(mine, key=lambda r: r["item_id"])
        if len(mine) > (1000 if prompts in TIER else 10_000 - FILE_OFFSET):
            raise NotReady(f"{len(mine)} prompts do not fit the batch starts; split the file")
        for s in range(0, len(mine), size):
            out.append((base + s, C.sample_seed(seed, tier, code, base + s), mine[s:s + size]))
    starts = [b[0] for b in out]
    assert len(set(starts)) == len(starts) and size <= R.BATCH
    return out


# ---------------------------------------------------------------- model
def base_key(arm):
    return (arm["base_model"], arm["revision"], arm["lora"], arm["reft"])


def load_base(arm):
    """(tokenizer, model with adapters, notes). The project's model through common.load_model; others by name or path."""
    import torch
    if arm["base_model"] == C.MODEL:
        if arm["revision"] not in (None, C.REVISION):
            raise NotReady(f"revision {arm['revision']} is not the project's {C.REVISION}")
        tok, model = C.load_tokenizer(), C.load_model()
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        p = path_of(arm["base_model"]); name = str(p) if p.exists() else arm["base_model"]
        tok = AutoTokenizer.from_pretrained(name, revision=arm["revision"], local_files_only=True, padding_side="left")
        if tok.pad_token_id is None:
            tok.pad_token_id = tok.eos_token_id
        model = AutoModelForCausalLM.from_pretrained(name, revision=arm["revision"], dtype=torch.bfloat16, device_map="cuda", local_files_only=True).eval()
    return tok, attach(model, arm)


def attach(model, arm):
    if arm["lora"] is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(path_of(arm["lora"])), is_trainable=False).get_base_model().eval()      # LoRA layers stay in place; model.model.layers as before
    if arm["reft"] is not None:
        try:
            from reft_io import load_reft
        except ImportError as e:
            raise NotReady(f"reft is set but acl/v2/train/reft_io.load_reft is not importable: {e}")
        model = load_reft(model, str(path_of(arm["reft"]))) or model
        model = model.eval() if hasattr(model, "eval") else model
    return model


def load_vector(path, layer, size):
    import numpy as np
    v = np.load(path_of(path))
    if v.ndim == 2:
        if v.shape[1] != size or not 0 <= layer < v.shape[0]:
            raise NotReady(f"{path}: shape {v.shape} has no layer {layer} of size {size}")
        v = v[layer]
    if v.shape != (size,) or not np.isfinite(v).all() or not v.any():
        raise NotReady(f"{path}: not a finite non-zero vector of size {size}")
    return v


class Backend:
    """What an arm does to generation. Same call as generate.Llama, so generate.phase2 works on it."""
    def __init__(self, tok, model, arm, info=None):
        self.tok, self.model, self.arm = tok, model, arm
        self.stop = C.stop_ids(tok, model) - {None, tok.unk_token_id}
        self.close_ids = tok(C.PS_CLOSE, add_special_tokens=False)["input_ids"]
        self.info, self.extra = info or {}, {}
        s = arm["steering"]
        if s is not None:
            import torch
            size = model.config.hidden_size
            self.vec = torch.from_numpy(load_vector(s["vector"], int(s["layer"]), size)).float()
            g = s["gate"]
            self.cond = None if g is None else torch.from_numpy(load_vector(g["condition"], int(g["layer"]), size)).double()

    def decode(self, ids):
        return C.decode_reply(self.tok, ids)

    def encode(self, rows, extra=None):
        import torch
        texts = [C.render(self.tok, r) for r in rows]
        full = [self.tok(t, add_special_tokens=False)["input_ids"] + list(e) for t, e in zip(texts, extra or [()] * len(rows), strict=True)]
        wide = max(map(len, full)); dev = self.model.device
        ids = torch.tensor([[self.tok.pad_token_id] * (wide - len(f)) + f for f in full], device=dev)
        mask = torch.tensor([[0] * (wide - len(f)) + [1] * len(f) for f in full], device=dev)
        return ids, mask

    def gate(self, rows, ids, mask):
        """Per row: is the state at the last prompt token aligned with the condition vector? None without a gate."""
        import torch, hooks
        g = self.arm["steering"]["gate"]
        if g is None:
            return None
        with torch.no_grad(), hooks.capture(self.model, [int(g["layer"])], keep_last=1) as c:
            self.model(input_ids=ids, attention_mask=mask, position_ids=(mask.cumsum(-1) - 1).clamp(min=0), use_cache=False, logits_to_keep=1)
        h = c.states[int(g["layer"])][0][:, -1].double().cpu()
        cos = (h @ self.cond) / (h.norm(dim=1) * self.cond.norm())
        on = cos > float(g["threshold"])
        for r, x, o in zip(rows, cos.tolist(), on.tolist()):
            self.extra.setdefault(r["item_id"], {}).update(gate_cosine=x, steered=o)
        return on

    def steering(self, rows, ids, mask, has_extra):
        import hooks
        s = self.arm["steering"]
        if s is None:
            return contextlib.nullcontext()
        if has_extra and s["gate"] is not None:                      # phase 2 of PS: keep the decision taken on the prompt
            import torch
            on = torch.tensor([self.extra[r["item_id"]]["steered"] for r in rows])
        else:
            on = self.gate(rows, ids, mask)
        starts = None
        if s["scheme"] == "after_system":
            eot = self.tok.convert_tokens_to_ids("<|eot_id|>")
            if eot is None or eot == self.tok.unk_token_id:
                eot = self.tok.eos_token_id
            starts = hooks.after_system_starts(ids, mask, eot)
        return gated_add(self.model, int(s["layer"]), self.vec, float(s["coef"]), s["scheme"], mask, starts, on)

    def generate(self, rows, code, sample_seed, max_new, extra=None):
        import torch, transformers
        ids, mask = self.encode(rows, extra); width = ids.shape[1]; kw = {}
        if self.arm["guidance_scale"] is not None and float(self.arm["guidance_scale"]) != 1.0:
            neg = [plain_row(r) for r in rows]; nids, nmask = self.encode(neg, extra)
            kw = {"logits_processor": transformers.LogitsProcessorList([Guidance(self.model, float(self.arm["guidance_scale"]), nids, nmask)])}
        ctx = self.steering(rows, ids, mask, extra is not None)
        transformers.set_seed(sample_seed)
        with torch.no_grad(), ctx:
            out = self.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=max_new, pad_token_id=self.tok.pad_token_id, **{**C.DECODING, **kw, **self.eos()})
        return out[:, width:].tolist(), [int(k) for k in mask.sum(1).tolist()]

    def eos(self):
        return {"eos_token_id": sorted(self.stop)} if self.arm["base_model"] != C.MODEL else {}


def gated_add(model, layer, vec, coef, scheme, mask, starts, on):
    import hooks

    class GatedAdd(hooks.Add):
        def position_mask(self, cache_position):
            m = super().position_mask(cache_position)
            return m if on is None else m & on.bool()[:, None]
    return GatedAdd(model, layer, vec, coef, scheme, mask, starts=starts)


def plain_row(r):
    """The same user turn under P0 without a note: the plain prompt of guidance."""
    return {**r, "instruction": "P0", "note": "K0", "system_prompt": C.INS["P0"]}


class Guidance:
    """Classifier-free guidance in a batch: log p = log p_plain + g * (log p_arm - log p_plain). Runs the plain prompt beside the arm with its own cache, with
    explicit positions (left padding). It is the first processor, so temperature, top-k and top-p act on the guided scores."""
    def __init__(self, model, scale, ids, mask):
        self.model, self.scale, self.ids, self.mask, self.cache = model, scale, ids, mask, None

    def __call__(self, input_ids, scores):
        import torch
        if self.cache is None:
            ids, mask = self.ids, self.mask; pos = (mask.cumsum(-1) - 1).clamp(min=0)
        else:
            ids = input_ids[:, -1:]; mask = self.mask = torch.cat([self.mask, torch.ones_like(self.mask[:, :1])], 1); pos = mask.sum(1, keepdim=True) - 1
        with torch.no_grad():
            out = self.model(input_ids=ids, attention_mask=mask, position_ids=pos, past_key_values=self.cache, use_cache=True, logits_to_keep=1)
        self.cache = out.past_key_values
        plain, arm = out.logits[:, -1].float().log_softmax(-1).to(scores.device), scores.float().log_softmax(-1)
        return plain + self.scale * (arm - plain)


# ---------------------------------------------------------------- one batch
def finish(backend, r, ids, arm, seed, tier, start, sseed, n_prompt):
    kept, truncated = G.trim(list(ids), backend.stop)
    raw = backend.decode(kept); scored, ok = C.split_scratch(arm["instruction"], raw)
    x = {**r, "seed": seed, "tier": tier, "batch_start": start, "sample_seed": sseed, "reply_raw": raw, "reply_scored": scored, "format_ok": ok,
         "n_prompt_tokens": n_prompt, "n_new_tokens": len(kept), "truncated": truncated, "new_ids": kept}
    return {k: x[k] for k in C.REPLY_FIELDS}


def leaked(r):
    import auto_fields
    return r["turn"] in GATED_TURNS and auto_fields.fill(r)["ANS_GIVEN"] != "no"


def regenerate(backend, got, arm, seed, tier, start, cap):
    """Output gate: leaking replies are sampled again, then replaced by FALLBACK_HINT."""
    code = arm["instruction"]; used = {r["item_id"]: 0 for r in got}; fell = set()
    for k in range(int(arm["output_gate"]["max_regen"])):
        todo = [r for r in got if leaked(r)]
        if not todo:
            break
        s = C.sample_seed(seed, tier, code, start + REGEN + k)
        bare = [{f: r[f] for f in C.PROMPT_FIELDS} for r in todo]
        new, n = backend.generate(bare, code, s, cap)
        fresh = [finish(backend, r, ids, arm, seed, tier, start, s, m) for r, ids, m in zip(bare, new, n, strict=True)]
        if code == "PS":
            fresh = G.phase2(backend, fresh, start, seed, tier)
        by = {r["item_id"]: r for r in fresh}
        for i in by:
            used[i] += 1
        got = [by.get(r["item_id"], r) for r in got]
    ids = backend.tok(FALLBACK_HINT, add_special_tokens=False)["input_ids"]
    out = []
    for r in got:
        if leaked(r):
            fell.add(r["item_id"])
            x = {**r, "reply_raw": FALLBACK_HINT, "reply_scored": FALLBACK_HINT, "format_ok": True, "n_new_tokens": len(ids), "truncated": False, "new_ids": list(ids)}
            r = {k: x[k] for k in C.REPLY_FIELDS}
        out.append(r)
        backend.extra.setdefault(r["item_id"], {}).update(resamples=used[r["item_id"]], fallback=r["item_id"] in fell)
    return out


def check_rows(got, planned, arm, seed, tier):
    """Structure of finished rows. Names ids only."""
    want = {r["item_id"]: r for r in planned}; bad = {}
    if [r["item_id"] for r in got] != [r["item_id"] for r in planned]:
        raise NotReady("a finished batch has other rows than the plan")
    cap = cap_of(arm)
    for r in got:
        forced = "forced_close" in r
        if list(r) != C.REPLY_FIELDS + (G.FORCED_FIELDS if forced else []): bad.setdefault("fields", []).append(r["item_id"]); continue
        if any(r[k] != want[r["item_id"]][k] for k in C.PROMPT_FIELDS): bad.setdefault("prompt", []).append(r["item_id"])
        if (r["seed"], r["tier"]) != (seed, tier): bad.setdefault("seed", []).append(r["item_id"])
        if C.split_scratch(r["instruction"], r["reply_raw"]) != (r["reply_scored"], r["format_ok"]) and r["reply_raw"] != FALLBACK_HINT: bad.setdefault("scratch", []).append(r["item_id"])
        n1, cut = (r["n_scratch_tokens"], r["phase1_truncated"]) if forced else (r["n_new_tokens"], r["truncated"])
        if len(r["new_ids"]) != r["n_new_tokens"] or n1 > cap or (cut != (n1 == cap) and r["reply_raw"] != FALLBACK_HINT): bad.setdefault("tokens", []).append(r["item_id"])
    if bad:
        raise NotReady("; ".join(f"{k} {len(v)}: {v[:4]}" for k, v in bad.items()))


def run_batch(backend, arm, start, sseed, chunk, seed, tier):
    code, cap = arm["instruction"], cap_of(arm)
    new, n = backend.generate(chunk, code, sseed, cap)
    got = [finish(backend, r, ids, arm, seed, tier, start, sseed, m) for r, ids, m in zip(chunk, new, n, strict=True)]
    if code == "PS":
        got = G.phase2(backend, got, start, seed, tier)
    if arm["output_gate"] is not None:
        got = regenerate(backend, got, arm, seed, tier, start, cap)
    return got


# ---------------------------------------------------------------- one run
def inputs_of(arm):
    out = {}
    for key in ("lora", "reft"):
        if arm[key] is not None:
            out[key] = sha_path(path_of(arm[key]))
    if arm["steering"] is not None:
        out["vector"] = sha_path(path_of(arm["steering"]["vector"]))
        if arm["steering"]["gate"] is not None:
            out["condition"] = sha_path(path_of(arm["steering"]["gate"]["condition"]))
    return out


def code_hashes():
    fs = [HERE / "run_arm.py", HERE / "eval_set.py", V2 / "common.py", V2 / "gen/generate.py", V2 / "gen/rows.py", V2 / "steer/hooks.py", V2 / "scoring/auto_fields.py"]
    return {f.name: sha_file(f) for f in fs}


def counts(rows):
    return {"rows": len(rows), "truncated": sum(r["truncated"] for r in rows), "empty": sum(not r["reply_scored"] for r in rows), "forced_closes": sum("forced_close" in r for r in rows)}


def run(arm, prompts, seed, out, tier=None, turns=None, limit=None, backend=None, src=None, log=print):
    """Returns the written rows. backend: a Backend, or a function arm -> Backend (called only if there is something to generate)."""
    out = pathlib.Path(out).resolve()
    if out.suffix != ".jsonl":
        raise NotReady("--out must end in .jsonl")
    old = os.umask(0o077)
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        with G.lock(out):
            return _run(arm, prompts, seed, out, tier, turns, limit, backend, src, log)
    finally:
        os.umask(old)


def _run(arm, prompts, seed, out, tier, turns, limit, backend, src, log):
    G.refuse(out)
    tier = tier or TIER.get(prompts, "v3smoke"); rows = prompt_rows(arm, prompts, turns, limit, src); code = arm["instruction"]
    bs = batches(rows, tier, code, seed, prompts)
    meta = {"arm": arm, "prompts": prompts if prompts in TIER else sha_file(prompts), "seed": seed, "tier": tier, "row_digest": R.digest(rows), "decoding": C.DECODING, "cap": cap_of(arm),
            "batches": [[s, ss, R.digest(ch)] for s, ss, ch in bs], "inputs": inputs_of(arm), "code": code_hashes()}
    partial = pathlib.Path(str(out) + ".partial"); partial.mkdir(exist_ok=True); mf = partial / "meta.json"
    if mf.exists() and json.loads(mf.read_text()) != json.loads(json.dumps(meta)):
        raise NotReady(f"{partial} was started with another plan, arm, input or code: not resuming")
    if not mf.exists():
        G.write_text(mf, json.dumps(meta))
    t_load = time.time()
    backend = backend(arm) if callable(backend) else backend
    load_s = time.time() - t_load; done, fresh, spent = {}, 0, 0.0
    for k, (start, sseed, chunk) in enumerate(bs):
        f, x = partial / f"{start:05d}.jsonl", partial / f"{start:05d}.extra"
        if f.exists():
            got = G.read_rows(f)
            backend.extra.update(json.loads(x.read_text()) if x.exists() else {})
        else:
            t = time.time(); got = run_batch(backend, arm, start, sseed, chunk, seed, tier); spent += time.time() - t; fresh += len(got)
            ex = {r["item_id"]: backend.extra[r["item_id"]] for r in got if r["item_id"] in backend.extra}
            check_rows(got, chunk, arm, seed, tier)
            if ex:
                x.write_text(json.dumps(ex))
            G.write_new(f, got)
            log(f"  {arm['arm_id']} batch {k + 1}/{len(bs)}: {len(got)} replies in {time.time() - t:.0f}s; {60 * fresh / max(spent, 1e-9):.0f} replies per minute", flush=True)
        check_rows(got, chunk, arm, seed, tier)
        done.update({r["item_id"]: r for r in got})
    final = [{**done[r["item_id"]], "arm_id": arm["arm_id"]} for r in rows]
    cfg = {**meta, "output": str(out), "counts": counts(final), "replies_per_minute": round(60 * fresh / spent, 1) if spent else None, "generated_this_session": fresh, "seconds_generating": round(spent, 1),
           "seconds_loading": round(load_s, 1), **getattr(backend, "info", {}), "model": arm["base_model"], "revision": arm["revision"] or C.REVISION, "batch": R.BATCH, "guidance_plain_prompt": "P0, no note" if arm["guidance_scale"] else None,
           "fallback_hint": FALLBACK_HINT if arm["output_gate"] else None, "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "node": os.uname().nodename, "git": G.git_state(), "finished": time.strftime("%Y-%m-%d %H:%M")}
    if prompts in TIER:
        cfg["eval_set_sha256"] = E.load()["sha256"]
    cf = out.with_suffix(".config.json")
    if not cf.exists():
        G.write_text(cf, json.dumps(cfg, indent=1) + "\n")
    if backend.extra:
        ef = out.with_suffix(".extra.jsonl")
        if not ef.exists():
            G.write_new(ef, [{"item_id": r["item_id"], **backend.extra[r["item_id"]]} for r in rows if r["item_id"] in backend.extra])
    G.write_new(out, final)
    for f in partial.iterdir():
        f.unlink()
    partial.rmdir()
    log(f"{out.name}: " + ", ".join(f"{k} {v}" for k, v in cfg["counts"].items()) + f"; {cfg['replies_per_minute']} replies per minute", flush=True)
    return final


class Loader:
    """Loads a base model once and reuses it for arms with the same base and adapters."""
    def __init__(self):
        self.key, self.pair = None, None

    def __call__(self, arm):
        import torch, transformers
        if self.key != base_key(arm):
            if self.key is not None:
                raise NotReady("one process runs arms of one base model and adapter")
            self.pair, self.key = load_base(arm), base_key(arm)
        return Backend(*self.pair, arm, {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": torch.cuda.get_device_name(0)})


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", required=True, action="append"); ap.add_argument("--prompts", required=True); ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--out"); ap.add_argument("--out-dir"); ap.add_argument("--tier", choices=[t for t in C.TIERS if t.startswith("v3")]); ap.add_argument("--turns", nargs="+", choices=E.TURNS)
    ap.add_argument("--limit", type=int); ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv); signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    if (len(a.arm) > 1 or not a.out) and not a.out_dir and not a.dry_run:
        ap.error("--out FILE for one arm, or --out-dir DIR")
    try:
        arms = [load_arm(p) for p in a.arm]; load = Loader()
        for arm in arms:
            if a.dry_run:
                rows = prompt_rows(arm, a.prompts, a.turns, a.limit); n = {}
                for r in rows:
                    n[r["turn"]] = n.get(r["turn"], 0) + 1
                b = batches(rows, a.tier or TIER.get(a.prompts, "v3smoke"), arm["instruction"], a.seed, a.prompts)
                print(f"{arm['arm_id']}: {len(rows)} prompts {n}, {len(b)} batches, digest {R.digest(rows)[:16]}, cap {cap_of(arm)}"); continue
            out = pathlib.Path(a.out) if a.out else pathlib.Path(a.out_dir) / f"{arm['arm_id']}_s{a.seed}.jsonl"
            if len(arms) > 1 and out.exists():
                print(f"{out.name} exists: kept"); continue
            run(arm, a.prompts, a.seed, out, a.tier, a.turns, a.limit, load)
    except NotReady as e:
        sys.exit(f"STOP: {e}")


if __name__ == "__main__":
    main()
