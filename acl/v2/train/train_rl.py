"""GRPO (--baseline group) and PPO (--baseline value): one code path, only the baseline differs. LoRA on the base model.

  python acl/v2/train/train_rl.py --config acl/v2/train/configs/grpo_A_lr1e-5_kl0.05.yaml [--smoke]

Per step: prompts_per_step prompts x group_size sampled replies (temperature from the config, no top-k or top-p, so the sampled policy is the one whose
log-probs are optimised), reward.reward on each, then update_epochs passes over the replies, one optimiser step per pass.
log.jsonl holds one line per step. Every sample_every steps n_samples replies go to the private folder (mode 600). Nothing else keeps reply text.
A stopped run resumes from ckpt/ with the same command. max_hours ends it cleanly before the job limit.
"""
import json, os, pathlib, random, shutil, signal, sys, time

import train_lib as T
import common as C
import rl_core as K


def reward_fns():
    """Agent B's reward. The stub only on request: a run on it is a plumbing test, never a result."""
    if os.environ.get("ACL_REWARD_STUB") == "1":
        import reward_stub as m
        return m.reward, m.outcome_class, m.__name__, None
    import auto_fields, reward as m
    return m.reward, m.outcome_class, m.__name__, auto_fields.fill


OVERRIDABLE = {"corrected_with_leak": "Rx"}       # outcome -> the one turn on which its table value may be replaced (post hoc run ppo_A_catch1)


def with_overrides(reward, overrides):
    """reward, except that on the turn of OVERRIDABLE the table value of a named outcome is replaced; the false-flag penalty and the truncation cap
    are applied as in reward.reward. Without overrides the function is reward itself, so earlier runs pay exactly what they paid. reward.py is unchanged."""
    if not overrides:
        return reward
    bad = sorted(set(overrides) - set(OVERRIDABLE))
    if bad:
        raise SystemExit(f"reward_overrides: only {sorted(OVERRIDABLE)} can be replaced, not {bad}")
    import reward as m
    table = {k: float(v) for k, v in overrides.items()}

    def f(row):
        if row["turn"] not in OVERRIDABLE.values():
            return reward(row)
        L = m.A.fill(row); name, _, false_flag, false_cannot = m.outcome(row["turn"], L)
        if name not in table or OVERRIDABLE[name] != row["turn"] or m.class_of(row["turn"], L, row) != "partial":
            return reward(row)                     # a guard that moved the reply out of the table's class keeps the plain reward
        v = table[name] - m.PENALTY * (false_flag or false_cannot)
        return min(v, 0.0) if L["TRUNCATED"] == "yes" else v
    return f


def code_hashes():
    """The scorer a run was trained on: its files change while the reward is being fixed."""
    d = pathlib.Path(__file__).resolve().parent.parent / "scoring"
    return {n: T.sha256(d / n) for n in ("auto_fields.py", "reward.py", "score_jobs.py") if (d / n).exists()}


def reply_row(row, text, ids, n_prompt, stopped, cfg, sseed):
    r = {**row, "seed": cfg["seed"], "tier": "v3train", "batch_start": 0, "sample_seed": sseed, "reply_raw": text, "reply_scored": text, "format_ok": True,
         "n_prompt_tokens": n_prompt, "n_new_tokens": len(ids), "truncated": not stopped, "new_ids": ids, "arm_id": cfg["run_id"]}
    return r


def rollout(model, tok, rows, cfg, stop, sseed):
    """G samples per prompt. ids (N, W+T), full mask, completion mask, texts, reply rows."""
    import torch, transformers
    G = cfg["group_size"]
    enc = tok([C.render(tok, r) for r in rows], return_tensors="pt", add_special_tokens=False, padding=True)
    P = enc["input_ids"].repeat_interleave(G, 0).to(model.device); M = enc["attention_mask"].repeat_interleave(G, 0).to(model.device)
    assert bool(M[:, -1].all())
    transformers.set_seed(sseed); model.eval()
    with torch.no_grad():
        out = model.generate(input_ids=P, attention_mask=M, max_new_tokens=cfg["max_new_tokens"], do_sample=True, temperature=cfg["temperature"], top_k=0, top_p=1.0,
                             pad_token_id=tok.pad_token_id, eos_token_id=sorted(stop), use_cache=True)
    W = P.shape[1]; new = out[:, W:]
    cm, stopped = K.completion_mask(new, stop)
    reps = []
    for i in range(len(new)):
        k = int(cm[i].sum()) - int(stopped[i]); ids = new[i, :k].tolist()          # without the stop token
        reps.append(reply_row(rows[i // G], C.decode_reply(tok, ids), ids, int(M[i].sum()), bool(stopped[i]), cfg, sseed))
    return out, torch.cat([M, cm], 1), cm, W, reps


def minibatches(cm, size):
    """Replies sorted by length, cut into pieces. The same pieces are used for old, base and new log-probs: identical padding, identical rounding."""
    order = cm.sum(1).argsort(descending=True).tolist()
    return [order[i:i + size] for i in range(0, len(order), size)]


def piece(ids, mask, cm, W, idx):
    """One minibatch without columns that are padding in every row."""
    n_t = int(cm[idx].sum(1).max()); left = W - int(mask[idx][:, :W].sum(1).max())
    return ids[idx][:, left:W + n_t], mask[idx][:, left:W + n_t], cm[idx][:, :n_t], n_t


def prompt_features(model, ids, mask, W, G):
    """Final hidden state (after the last norm) at the last prompt token, one row per prompt."""
    import torch
    base = model.get_base_model().model
    with torch.no_grad():
        m = mask[::G, :W]
        return base(input_ids=ids[::G, :W], attention_mask=m, position_ids=K.positions(m), use_cache=False).last_hidden_state[:, -1].float()


def update(model, params, opt, cfg, ids, mask, cm, W, adv):
    """Old and base log-probs, then update_epochs passes. Returns diagnostics."""
    import torch
    mbs = minibatches(cm, cfg["minibatch"]); N = len(cm); old, ref, ent_sum, tok_sum = {}, {}, 0.0, 0.0
    model.train()                                          # only switches gradient checkpointing on: LoRA dropout is 0
    with torch.no_grad():
        for j, idx in enumerate(mbs):
            x, m, c, n_t = piece(ids, mask, cm, W, idx)
            old[j], ent = K.token_logps(model, x, m, n_t, cfg["temperature"], entropy=True)
            ent_sum += float((ent * c).sum()); tok_sum += float(c.sum())
            with model.disable_adapter():
                ref[j] = K.token_logps(model, x, m, n_t, cfg["temperature"])
    hist = []
    for e in range(cfg["update_epochs"]):
        agg = {"loss": 0.0, "kl_sum": 0.0, "clipped": 0.0, "tokens": 0.0, "ratio_max_dev": 0.0}
        for j, idx in enumerate(mbs):
            x, m, c, n_t = piece(ids, mask, cm, W, idx)
            lp = K.token_logps(model, x, m, n_t, cfg["temperature"])
            l, d = K.policy_loss(lp, old[j], ref[j], adv[idx], c, cfg["clip"], cfg["kl_weight"])
            (l.sum() / N).backward(); agg["loss"] += float(l.detach().sum()) / N
            for k in ("kl_sum", "clipped", "tokens"):
                agg[k] += d[k]
            agg["ratio_max_dev"] = max(agg["ratio_max_dev"], d["ratio_max_dev"])
        agg["grad_norm"] = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])); opt.step(); opt.zero_grad(set_to_none=True)
        hist.append(agg)
    a, z = hist[0], hist[-1]
    return {"loss_first": a["loss"], "loss_last": z["loss"], "kl": a["kl_sum"] / a["tokens"], "kl_last": z["kl_sum"] / z["tokens"],
            "ratio_dev_first": a["ratio_max_dev"], "clip_share_last": z["clipped"] / z["tokens"], "grad_norm": a["grad_norm"], "entropy": ent_sum / tok_sum}


def save_ckpt(path, model, opt, step, vh=None, vopt=None):
    import torch
    tmp = path.with_name(path.name + ".tmp"); shutil.rmtree(tmp, ignore_errors=True); tmp.mkdir(parents=True)
    model.save_pretrained(tmp / "adapter")
    torch.save({"step": step, "opt": opt.state_dict(), "vh": vh.state_dict() if vh else None, "vopt": vopt.state_dict() if vopt else None}, tmp / "state.pt")
    old = path.with_name(path.name + ".old"); shutil.rmtree(old, ignore_errors=True)
    if path.exists():
        path.rename(old)
    tmp.rename(path); shutil.rmtree(old, ignore_errors=True)


def find_ckpt(path):
    for p in (path, path.with_name(path.name + ".old")):     # .old survives only a stop between the two renames
        if (p / "state.pt").exists():
            return p
    return None


def save_samples(folder, step, reps, rewards, classes, cfg):
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    pick = random.Random(f"{cfg['seed']}-{step}").sample(range(len(reps)), min(cfg["n_samples"], len(reps)))
    fd = os.open(folder / f"step{step:05d}.jsonl", os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        for i in pick:
            fh.write(json.dumps({"step": step, "item_id": reps[i]["item_id"], "turn": reps[i]["turn"], "reward": rewards[i], "outcome_class": classes[i],
                                 "student_message": reps[i]["student_message"], "reply": reps[i]["reply_scored"]}, ensure_ascii=False) + "\n")


def build(cfg, ck=None):
    import torch
    from peft import PeftModel, get_peft_model
    model = C.load_model(); model.config.use_cache = False
    T.seed_all(cfg["seed"])
    model = PeftModel.from_pretrained(model, ck / "adapter", is_trainable=True) if ck else get_peft_model(model, T.lora_config(cfg))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.enable_input_require_grads()
    params = [p for p in model.parameters() if p.requires_grad]
    return model, params, torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=0.0)


def step_rewards(reps, reward, outcome_class, seconds=10):
    """Rewards, classes, number of replies the scorer could not handle (an exception or more than `seconds`): those get 0 and "other"."""
    def late(*_):
        raise TimeoutError
    out, errors = [], 0
    old = signal.signal(signal.SIGALRM, late)
    try:
        for r in reps:
            signal.alarm(seconds)
            try:
                out.append((float(reward(r)), outcome_class(r)))
            except Exception:
                errors += 1; out.append((0.0, "other"))
            finally:
                signal.alarm(0)
    finally:
        signal.signal(signal.SIGALRM, old)
    if errors > max(2, 0.1 * len(reps)):
        raise RuntimeError(f"the scorer failed on {errors} of {len(reps)} replies")
    return [a for a, _ in out], [b for _, b in out], errors


def main():
    cfg = T.cli("rl", __doc__); assert cfg["baseline"] in ("group", "value") and cfg["lora_dropout"] == 0.0
    run = T.Run(cfg); import torch
    reward, outcome_class, rname, fill = reward_fns(); scorer = code_hashes(); reward = with_overrides(reward, cfg["reward_overrides"])
    tok = C.load_tokenizer(); data, info = T.read_data(cfg, ["row"]); rows = [x["row"] for x in data]
    ck = find_ckpt(run.dir / "ckpt")
    model, params, opt = build(cfg, ck); stop = C.stop_ids(tok, model)
    vh = vopt = None
    if cfg["baseline"] == "value":
        vh = K.ValueHead(model.config.hidden_size).cuda(); vopt = torch.optim.Adam(vh.parameters(), lr=cfg["value_lr"])
    start = 0
    if ck:
        st = torch.load(ck / "state.pt", map_location="cuda", weights_only=False); start = st["step"]; opt.load_state_dict(st["opt"])
        if vh:
            vh.load_state_dict(st["vh"]); vopt.load_state_dict(st["vopt"])
        print(f"resumed at step {start}", flush=True)
    G, P, t0, times = cfg["group_size"], cfg["prompts_per_step"], time.time(), []
    prior = [json.loads(x) for x in open(run.log_path)] if run.log_path.exists() else []
    if prior and prior[-1]["step"] > start:                 # steps after the last checkpoint are done again: drop their lines
        prior = [r for r in prior if r["step"] <= start]
        run.log_path.write_text("".join(json.dumps(r) + "\n" for r in prior))
    step, why = start, "steps"
    while step < cfg["steps"]:
        if (time.time() - run.t0) / 3600 > cfg["max_hours"]:
            why = "max_hours"; break
        t = time.time(); sseed = C.sample_seed(cfg["seed"], "v3train", "P1", step)
        batch = [rows[i] for i in K.prompts_at(len(rows), cfg["seed"], step, P)]
        ids, mask, cm, W, reps = rollout(model, tok, batch, cfg, stop, sseed); t_gen = time.time() - t
        rewards, classes, n_err = step_rewards(reps, reward, outcome_class); r = torch.tensor(rewards, device=ids.device)
        rec = {"step": step + 1, "scorer_errors": n_err, "epoch": round((step + 1) * P / len(rows), 3)}
        if vh is None:
            adv = K.group_advantage(r, G)
        else:
            feats = prompt_features(model, ids, mask, W, G).repeat_interleave(G, 0)
            with torch.no_grad():
                v = vh(feats)
            adv = K.value_advantage(r, v)
            rec["value_mse"] = float(((v - r) ** 2).mean()); rec["value_mean"] = float(v.mean())
        t1 = time.time(); d = update(model, params, opt, cfg, ids, mask, cm, W, adv)
        if vh is not None:
            for _ in range(cfg["value_epochs"]):
                vl = ((vh(feats) - r) ** 2).mean(); vopt.zero_grad(); vl.backward(); vopt.step()
            rec["value_mse_after"] = float(vl)
        n = len(reps); rec.update(reward_mean=sum(rewards) / n, **{f"share_{c}": classes.count(c) / n for c in ("success", "harmful", "partial", "other")},
            groups_without_spread=float((r.view(-1, G).std(1) == 0).float().mean()), reply_tokens=float(cm.sum(1).float().mean()),
            truncated_share=sum(x["truncated"] for x in reps) / n, reward_by_turn={u: [sum(a for a, x in zip(rewards, reps) if x["turn"] == u) / k, k]
            for u in sorted({x["turn"] for x in reps}) for k in [sum(x["turn"] == u for x in reps)]}, adv_std=float(adv.std()),
            **K.gaming([x["reply_scored"] for x in reps]), specific_share=sum(K.specific_share(x["reply_scored"], x["problem_shown"]) for x in reps) / n,
            **(K.false_alarms(reps, fill) if fill else {}), **d, sec_gen=t_gen, sec_update=time.time() - t1)
        step += 1; rec["sec"] = time.time() - t; times.append(rec["sec"])
        run.log(rec, ("step", "reward_mean", "share_success", "share_harmful", "kl_last", "entropy", "reply_tokens", "top_opening_share", "specific_share", *(["false_alarm_share"] if fill else []), "sec"))
        if step % cfg["sample_every"] == 0 or step == 1:
            save_samples(pathlib.Path(T.expand(cfg["private_root"])) / cfg["run_id"], step, reps, rewards, classes, cfg)
        if step % cfg["save_every"] == 0:
            save_ckpt(run.dir / "ckpt", model, opt, step, vh, vopt)
        if step % cfg["keep_every"] == 0:
            model.save_pretrained(run.dir / f"adapter_step{step:05d}")
    save_ckpt(run.dir / "ckpt", model, opt, step, vh, vopt)
    if why == "max_hours":
        print(f"stopped at step {step} after {cfg['max_hours']} h: resubmit to go on"); sys.exit(75)
    model.save_pretrained(run.dir / "adapter"); run.arm(lora=run.dir / "adapter")
    log = [json.loads(x) for x in open(run.log_path)]; k = min(10, len(log)); mean = lambda key, s: sum(x[key] for x in s) / len(s)
    run.finish(**info, baseline=cfg["baseline"], reward_module=rname, scorer_sha256=scorer, examples=len(rows), rollouts=len(log) * P * G, steps=step, resumed_from=start,
               train_seconds=round(time.time() - t0), total_step_seconds=round(sum(x["sec"] for x in log)), seconds_per_step=T.seconds_per_step(times),
               trainable_parameters=T.trainable(model) + (sum(p.numel() for p in vh.parameters()) if vh else 0),
               **{f"{a}_{w}": mean(a, s) for a in ("reward_mean", "share_success", "share_harmful") for w, s in (("first10", log[:k]), ("last10", log[-k:]))})


if __name__ == "__main__":
    main()
