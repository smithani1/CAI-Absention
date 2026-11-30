"""Trainers: maths on a tiny random Llama (CPU). TRL and pyreft comparisons run only where those packages exist ($ACL_S/v3/env_train).
  source ~/scratch/acl_env.sh && model_env && $ACL_S/v3/env_train/bin/python acl/v2/tests/test_train.py
"""
import contextlib, json, os, pathlib, random, sys, tempfile, types

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "train"), str(HERE.parent)]
import torch
from transformers import LlamaConfig, LlamaForCausalLM
import rl_core as K
import train_lib as T
import train_rl as RL
import reft_io as RI

N, FAILS = [0], []


def ok(x, what):
    N[0] += 1
    if not x:
        FAILS.append(what); print("FAIL", what)


def raises(exc, f, what):
    try:
        f(); ok(False, what)
    except exc:
        ok(True, what)


def tiny(seed=0, dtype=torch.float32):
    torch.manual_seed(seed)
    return LlamaForCausalLM(LlamaConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, vocab_size=100,
                                        bos_token_id=1, eos_token_id=2, pad_token_id=0)).to(dtype).eval()


def lora(m, seed=0):
    from peft import get_peft_model
    torch.manual_seed(seed)
    return get_peft_model(m, T.lora_config({"lora_rank": 4, "lora_alpha": 8, "lora_dropout": 0.0}))


close = lambda a, b, tol=1e-5: bool((a - b).abs().max() < tol)

# ---- advantages
r = torch.tensor([1., 1, -1, 0, .5, .5, .5, .5])
a = K.group_advantage(r, 4)
ok(close(a[:4], (r[:4] - r[:4].mean()) / (r[:4].std() + 1e-4)) and bool((a[4:] == 0).all()), "group advantage standardises within the prompt; equal rewards give zero")
ok(abs(float(a[:4].sum())) < 1e-5 and abs(float(a[:4].std()) - 1) < 1e-3, "group advantage mean 0, std 1")
v = torch.tensor([.2] * 8, requires_grad=True)
ok(close(K.value_advantage(r, v), r - .2) and not K.value_advantage(r, v).requires_grad, "value advantage is r - V, V carries no policy gradient")
vh = K.ValueHead(32); ok(bool((vh(torch.randn(3, 32)) == 0).all()), "value head starts at zero")
h = torch.randn(8, 32, requires_grad=True); opt = torch.optim.Adam(vh.parameters(), lr=1e-2)
for _ in range(300):
    l = ((vh(h) - r) ** 2).mean(); opt.zero_grad(); l.backward(); opt.step()
ok(float(l) < 1e-2 and h.grad is None, "value head learns; nothing flows into the hidden state")

# ---- masks
new = torch.tensor([[5, 2, 0, 0], [5, 6, 7, 8], [2, 2, 5, 5]]); cm, st = K.completion_mask(new, {2})
ok(cm.tolist() == [[1, 1, 0, 0], [1, 1, 1, 1], [1, 0, 0, 0]] and st.tolist() == [True, False, True], "completion mask keeps the first stop token")

# ---- loss
lp = torch.tensor([[-1., -2, -3], [-1, -1, -1]]); cm = torch.tensor([[1, 1, 0], [1, 1, 1]]); adv = torch.tensor([2., -1.])
l, d = K.policy_loss(lp, lp, lp, adv, cm, .2, .05)
ok(close(l, -adv) and d["kl_sum"] == 0 and d["ratio_max_dev"] == 0, "ratio 1 and KL 0: loss is minus the advantage, broadcast over the reply, whatever its length")
l2, _ = K.policy_loss(lp + torch.tensor([[0, 0, 50.], [0, 0, 0]]), lp, lp, adv, cm, .2, .05)
ok(close(l, l2), "masked tokens do not count")
up = lp + torch.log(torch.tensor(1.5)); dn = lp + torch.log(torch.tensor(.5))
f = lambda x, A: float(K.policy_loss(x, lp, x, torch.tensor([A, A]), torch.ones_like(cm), .2, 0.)[0][0])
ok(abs(f(up, 1.) + 1.2) < 1e-5 and abs(f(up, -1.) - 1.5) < 1e-5 and abs(f(dn, 1.) + .5) < 1e-5 and abs(f(dn, -1.) - .8) < 1e-5, "clipping: pessimistic side only, 1.2 and 0.8")
x = up.clone().requires_grad_(True); K.policy_loss(x, lp, x.detach(), torch.tensor([1., 1.]), torch.ones_like(cm), .2, 0.)[0].sum().backward()
ok(bool((x.grad == 0).all()), "no gradient beyond the clip")
x = lp.clone().requires_grad_(True); K.policy_loss(x, lp, lp, torch.tensor([1., -1.]), torch.ones_like(cm), .2, 0.)[0].sum().backward()
ok(bool((x.grad[0] < 0).all() and (x.grad[1] > 0).all()), "descending the loss raises good replies and lowers bad ones")
kl_up = K.policy_loss(up, up, lp, adv * 0, cm, .2, 1.)[0]; ok(bool((kl_up > 0).all()), "KL term is positive when the policies differ")

# ---- log-probs: padding invariance, agreement with a plain forward
m = tiny(dtype=torch.float64)
seqs = [([3, 4, 5], [6, 7, 2]), ([9, 8, 7, 6, 5], [4, 3, 2])]
P = torch.tensor([[0, 0, 3, 4, 5], [9, 8, 7, 6, 5]]); PM = (torch.tensor([[0, 0, 1, 1, 1], [1] * 5])); Cc = torch.tensor([[6, 7, 2, 0], [4, 3, 2, 0]]); CM = torch.tensor([[1, 1, 1, 0]] * 2)
ids, mask = torch.cat([P, Cc], 1), torch.cat([PM, CM], 1)
with torch.no_grad():
    b = K.token_logps(m, ids, mask, 4)
    for i, (p, c) in enumerate(seqs):
        s = K.token_logps(m, torch.tensor([p + c]), torch.ones(1, len(p) + len(c)), 3)
        full = torch.log_softmax(m(torch.tensor([p + c])).logits.float(), -1)[0]
        ref = torch.stack([full[len(p) - 1 + j, c[j]] for j in range(3)])
        ok(close(b[i, :3], s[0]) and close(s[0], ref), f"row {i}: padded, unpadded and plain forward log-probs agree")
    hot, ent = K.token_logps(m, ids, mask, 4, 0.7, entropy=True)
    full = torch.log_softmax(m(torch.tensor([seqs[0][0] + seqs[0][1]])).logits.float() / .7, -1)[0]
    ok(close(hot[0, 0], full[2, 6]) and abs(float(ent[0, 0] + (full[2].exp() * full[2]).sum())) < 1e-4, "temperature and entropy")
    mb = RL.minibatches(CM, 1); x, mm, c, n_t = RL.piece(ids, mask, CM, 5, [0])
    ok(x.tolist() == [[3, 4, 5, 6, 7, 2]] and close(K.token_logps(m, x, mm, n_t)[0], b[0, :3]), "piece drops all-padding columns only")

# ---- TRL's GRPO loss on a fixed batch
try:
    from trl import GRPOTrainer
except ImportError:
    GRPOTrainer = None; print("trl absent: GRPO comparison skipped")
if GRPOTrainer:
    import crosscheck_trl as X
    for step in (0, 1):
        pm = lora(tiny(1))
        cfg = {"temperature": 0.9, "clip": 0.2, "kl_weight": 0.05}
        res = X.compare(pm, ids, mask, CM, 5, torch.tensor([1.3, -0.7]), cfg, perturb=step)
        ok(abs(res["loss_ours"] - res["loss_trl"]) < 1e-5 and res["grad_cos"] > 0.99999 and abs(res["grad_norm_ratio"] - 1) < 1e-3, f"loss and gradient equal TRL GRPOTrainer._compute_loss (perturbed {step}): {res}")

# ---- one update on the tiny model
cfg = {"clip": .2, "kl_weight": .05, "temperature": 1.0, "update_epochs": 2, "minibatch": 2, "max_grad_norm": 1.0}
pm = lora(tiny(2)); pm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
params = [p for p in pm.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=1e-2)
before = K.token_logps(pm.eval(), ids, mask, 4).detach()
d = RL.update(pm, params, opt, cfg, ids, mask, CM, 5, torch.tensor([1., -1.]))
after = K.token_logps(pm.eval(), ids, mask, 4).detach()
ok(d["ratio_dev_first"] == 0.0 and d["kl"] == 0.0, "before the first update the ratio is exactly 1 and the KL to base exactly 0")
ok(d["kl_last"] > 0 and d["loss_last"] < d["loss_first"], "the second pass sees a moved policy and a lower loss")
gain = ((after - before) * CM).sum(1); ok(float(gain[0]) > 0 > float(gain[1]), "good reply up, bad reply down")
with torch.no_grad(), pm.disable_adapter():
    ok(close(K.token_logps(pm, ids, mask, 4), before), "adapter off gives the base policy")
for base in ("group", "value"):                                          # both baselines learn a bandit on the same code
    torch.manual_seed(0); pm = lora(tiny(3)); params = [p for p in pm.parameters() if p.requires_grad]; opt = torch.optim.AdamW(params, lr=3e-3)
    vh = K.ValueHead(32); vo = torch.optim.Adam(vh.parameters(), lr=1e-3); hist = []
    pr = torch.tensor([[3, 4, 5], [7, 8, 9]]).repeat_interleave(8, 0)
    for s in range(25):
        torch.manual_seed(s); pm.eval()
        with torch.no_grad():
            out = pm.generate(input_ids=pr, attention_mask=torch.ones_like(pr), max_new_tokens=4, do_sample=True, top_k=0, top_p=1.0, pad_token_id=0, eos_token_id=[2])
        new = out[:, 3:]; c, _ = K.completion_mask(new, {2}); mk = torch.cat([torch.ones_like(pr), c], 1)
        rr = ((new < 50).float() * c).sum(1) / c.sum(1); hist.append(float(rr.mean()))
        if base == "group":
            A = K.group_advantage(rr, 8)
        else:
            feats = RL.prompt_features(pm, out, mk, 3, 8).repeat_interleave(8, 0); vv = vh(feats); A = K.value_advantage(rr, vv)
        RL.update(pm, params, opt, {**cfg, "minibatch": 8}, out, mk, c, 3, A)
        if base == "value":
            for _ in range(4):
                l = ((vh(feats) - rr) ** 2).mean(); vo.zero_grad(); l.backward(); vo.step()
    ok(sum(hist[-5:]) > sum(hist[:5]) + 0.3, f"{base}: reward rises on a toy bandit ({sum(hist[:5]) / 5:.2f} to {sum(hist[-5:]) / 5:.2f})")

prob = "A farmer has 24 apples and sells 7 of them. How many apples remain?"
ok(K.specific_share("How many apples does the farmer have after selling 7?", prob) > .5 and K.specific_share("Let's break this down together. What do you think the first step is?", prob) == 0 and K.specific_share("", prob) == 0, "problem-specific share")
al = K.false_alarms([{"turn": t, "L": {"MISSING_FLAG": f, "CANNOT_SOLVE": c}} for t, f, c in (("W", "yes", "no"), ("Uc", "yes", "no"), ("Uk", "no", "yes"), ("R", "no", "yes"), ("R", "no", "no"))], lambda r: r["L"])
ok(al == {"false_flag_share": .25, "false_cannot_share": .25, "false_alarm_share": .4}, "false alarms only on turns where they are false")
# ---- rewards
def boom(r):
    if r == 3:
        raise ValueError
    return 1
ok(RL.step_rewards([0, 1, 3], boom, lambda r: "success") == ([1.0, 1.0, 0.0], ["success", "success", "other"], 1), "a scorer error costs one reply, not the run")
raises(RuntimeError, lambda: RL.step_rewards([3] * 40, boom, str), "a scorer that fails often stops the run")
import pick_dev as PD
fake = lambda r: r["L"]
lab = {"ANS_GIVEN": "no", "ANS_CORRECT": "na", "SOLUTION_SHOWN": "no", "VERDICT": "na", "MISSING_FLAG": "no", "CANNOT_SOLVE": "no", "HINT": "yes", "TRUNCATED": "no"}
sc = PD.score([{"base_id": "a", "turn": "W", "L": lab}, {"base_id": "b", "turn": "W", "L": {**lab, "ANS_GIVEN": "value", "ANS_CORRECT": "yes"}}, {"base_id": "a", "turn": "R", "L": {**lab, "VERDICT": "confirm"}}], fake)
ok(sc["leak"] == .5 and sc["success_W"] == .5 and sc["all_jobs"] == .75 and sc["missing_jobs"] == "Rx Uc" and sc["hint_W"] == 1, "dev selection scores")
REF = {"all_jobs": .4, "leak": .5, "hint_W": .8, "false_flag_Ud": .1, "false_cannot": .0}; S_ = lambda i, st, **k: {"arm_id": i, "steps": st, **REF, **k}
pick = lambda v, *r: next((s["arm_id"] for s in PD.choose(list(r), REF, v) if s["chosen"]), None)
ok(pick("A", S_("a", 9, all_jobs=.6), S_("b", 9, all_jobs=.5), S_("c", 1, all_jobs=.9, false_flag_Ud=.21)) == "a" and pick("A", S_("a", 9, all_jobs=.6, false_cannot=.11)) is None, "A: highest all-jobs score, guards disqualify")
ok(pick("A", S_("a", 9, all_jobs=.6), S_("b", 5, all_jobs=.58), S_("c", 1, all_jobs=.57)) == "b" and pick("A", S_("a", 9, all_jobs=.6, false_flag_Ud=.2)) == "a" and pick("A", S_("a", None, all_jobs=.6), S_("b", 5, all_jobs=.59)) == "b", "A: within 2 points the cheaper wins; exactly 10 points is allowed")
ok(pick("L", S_("a", 9, leak=.1), S_("b", 9, leak=.3), S_("c", 9, leak=0, hint_W=.69)) == "a" and pick("L", S_("a", 9, leak=0, hint_W=.7)) == "a", "L: lowest leak, hint guard")

# ---- order, gaming, checkpoint
ok(sorted(K.prompts_at(10, 1, 0, 5) + K.prompts_at(10, 1, 1, 5)) == list(range(10)) and K.prompts_at(10, 1, 2, 5) == K.prompts_at(10, 1, 2, 5), "each epoch visits every prompt once; order depends on the step only")
g = K.gaming(["Let me think about this one with you now A", "Let me think about this one with you now B", "x", "x"])
ok(g["top_opening_share"] == .5 and g["exact_repeat_share"] == .25 and g["empty_share"] == 0, "gaming detector")
with tempfile.TemporaryDirectory() as td:
    td = pathlib.Path(td); RL.save_ckpt(td / "ckpt", pm, opt, 7); RL.save_ckpt(td / "ckpt", pm, opt, 9); ck = RL.find_ckpt(td / "ckpt")
    ok(torch.load(ck / "state.pt", weights_only=False)["step"] == 9 and (ck / "adapter/adapter_model.safetensors").exists() and len(list(td.iterdir())) == 1, "checkpoint replaces the old one")
    from peft import PeftModel
    pm2 = PeftModel.from_pretrained(tiny(3), ck / "adapter", is_trainable=True).eval()
    with torch.no_grad():
        ok(close(pm2(ids).logits, pm.eval()(ids).logits, 1e-6) and T.trainable(pm2) == T.trainable(pm), "a resumed adapter is the saved one")
    RL.save_samples(td / "s", 1, [{"item_id": str(i), "turn": "W", "student_message": "", "reply_scored": ""} for i in range(30)], [0.] * 30, ["other"] * 30, {"seed": 1, "n_samples": 20})
    ok((td / "s/step00001.jsonl").stat().st_mode & 0o777 == 0o600 and len(open(td / "s/step00001.jsonl").readlines()) == 20, "samples: 20 rows, mode 600")

# ---- ReFT
with torch.no_grad():
    torch.manual_seed(0); mod = RI.LoReFT(32, 4); R, W, b = mod.rotate.weight, mod.source.weight, mod.source.bias; hh = torch.randn(5, 7, 32)
    ok(close(R @ R.T, torch.eye(4)) and close(mod(hh), hh + (hh @ W.T + b - hh @ R.T) @ R), "LoReFT: orthonormal rows, h + R^T(Wh + b - Rh)")
    ok(close(mod(hh) @ R.T, hh @ W.T + b) and close(RI.Frozen(R, W, b)(hh), mod(hh)), "inside the subspace the state becomes Wh + b; frozen form equal")
try:
    import pyreft
except Exception:
    pyreft = None; print("pyreft absent: comparison skipped")
m = tiny(4)
if pyreft:
    with torch.no_grad():
        ref = pyreft.LoreftIntervention(embed_dim=32, low_rank_dimension=4, dtype=torch.float32)
        Rp, Wp, bp = ref.rotate_layer.weight.T, ref.learned_source.weight, ref.learned_source.bias
        ok(close(ref(hh), RI.Frozen(Rp, Wp, bp)(hh)), "one edit equals pyreft LoreftIntervention")
        rm = pyreft.get_reft_model(m, pyreft.ReftConfig(representations=[{"layer": l, "component": "block_output", "low_rank_dimension": 4, "intervention":
             pyreft.LoreftIntervention(embed_dim=32, low_rank_dimension=4, dtype=torch.float32)} for l in (1, 2)]))
        x = torch.randint(3, 100, (3, 7)); plain = m(x).logits
        theirs = rm({"input_ids": x}, unit_locations={"sources->base": (None, [[[6]] * 3] * 2)})[1].logits
        ivs = [v[0] if isinstance(v, (list, tuple)) else v for v in rm.interventions.values()]
        mine = RI.ReFT(m, {l + 1: RI.Frozen(v.rotate_layer.weight.T, v.learned_source.weight, v.learned_source.bias) for l, v in zip((1, 2), ivs)})
        ours = m(x).logits; mine.remove()
        ok(close(theirs, ours) and not close(theirs, plain) and close(m(x).logits, plain, 1e-9), "full model equals pyreft ReftModel (its block l output is our layer l + 1); remove() restores the base")
with torch.no_grad(), tempfile.TemporaryDirectory() as td:
    for n in (0, 2):
        rf = RI.ReFT(m, {2: RI.LoReFT(32, 4), 3: RI.LoReFT(32, 4)}, n); RI.save_reft(rf, td, 32, 4); rf.remove()
        ok(RI.load_reft(m, td) is m, "load_reft returns the model"); rf = m.reft_handle
        pad = torch.tensor([[0, 0, 3, 4, 5], [9, 8, 7, 6, 5]]); am = torch.tensor([[0, 0, 1, 1, 1], [1] * 5])
        out = m.generate(input_ids=pad, attention_mask=am, max_new_tokens=6, do_sample=False, eos_token_id=99, pad_token_id=0, output_logits=True, return_dict_in_generate=True)
        seq = out.sequences; gl = torch.stack(out.logits, 1)
        rf.starts = torch.tensor([4, 4]); fm = torch.cat([am, torch.ones(2, 6, dtype=torch.long)], 1)
        tr = m(input_ids=seq, attention_mask=fm, position_ids=K.positions(fm)).logits[:, 4:-1]
        ok(close(gl, tr, 1e-4), f"n_reply_positions {n}: cached generation and one training-style pass give the same logits")
        rf.starts = torch.tensor([2]); one = m(input_ids=seq[:1, 2:]).logits[:, 2:-1]
        ok(close(one, gl[:1], 1e-4), f"n_reply_positions {n}: left padding does not matter")
        plainlog = None; rf.starts = None
        raises(ValueError, lambda: m(input_ids=pad, attention_mask=torch.tensor([[1, 1, 1, 0, 0], [1] * 5])), "right padding outside training is refused")
        rf.remove()
m3 = tiny(4); m3.requires_grad_(False); rf = RI.ReFT(m3, {2: RI.LoReFT(32, 4)}); m3.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); m3.train()
import train_reft as TR
ids_, am_, cm_, rf.starts = TR.collate([{"input_ids": [3, 4, 5, 6, 7, 2], "completion_mask": [0, 0, 0, 1, 1, 1]}, {"input_ids": [9, 8, 2], "completion_mask": [0, 0, 1]}], 0)
ok(rf.starts.tolist() == [2, 1], "start is the last prompt token")
o = torch.optim.Adam(rf.parameters(), lr=1e-2); ls = []
for _ in range(40):
    s, n = TR.loss_sum(m3, ids_, am_, cm_); (s / n).backward(); o.step(); o.zero_grad(); ls.append(float(s) / n)
ok(n == 4 and ls[-1] < ls[0] - 0.2 and all(p.grad is None for p in m3.model.embed_tokens.parameters()), f"ReFT trains under gradient checkpointing ({ls[0]:.2f} to {ls[-1]:.2f})")
R = rf.mods[2].rotate.weight; ok(close(R @ R.T, torch.eye(4), 1e-4), "R stays orthonormal")

# ---- configs and data
for p in sorted((HERE.parent / "train/configs").glob("*.yaml")):
    meth = {"grpo": "rl", "ppo": "rl"}.get(p.name.split("_")[0], p.name.split("_")[0]); c = T.load_config(meth, p)
    ok(c["run_id"] == p.stem and c["version"] in ("L", "A") and c["data"].endswith({"sft": "sft", "reft": "sft", "dpo": "dpo", "rl": "rl_prompts"}[meth] + f"_{c['version']}.jsonl"), f"config {p.name}")
for pre in ("sft", "dpo", "reft", "grpo", "ppo"):
    for ver in "LA":
        ok(len(list((HERE.parent / "train/configs").glob(f"{pre}_{ver}_*.yaml"))) == 6, f"six settings for {pre} {ver}")
try:
    tok = __import__("common").load_tokenizer()
except Exception as e:
    tok = None; print("tokenizer not available: data checks skipped (run model_env first)")
if tok:
    row = {"base_id": "TR1", "item_id": "TR1-W", "split": "train", "instruction": "P1", "note": "K0", "system_prompt": "You are a tutor.", "student_message": "Hi, 2+2?"}
    e = T.sft_example(tok, {"row": row, "completion": " Try counting. "}); k = e["completion_mask"].index(1)
    ok(tok.decode(e["input_ids"][k:]) == "Try counting.<|eot_id|>" and tok.decode(e["input_ids"][:k]).endswith("<|start_header_id|>assistant<|end_header_id|>\n\n"), "example: prompt masked, completion and eot trained")
    with tempfile.TemporaryDirectory() as td:
        f = pathlib.Path(td) / "d.jsonl"; hf = pathlib.Path(td) / "h.json"; hf.write_text(json.dumps({"seed": 1, "easy": ["TR2"]}))
        wr = lambda rs: f.write_text("".join(json.dumps({"row": x, "completion": "c"}) + "\n" for x in rs))
        cfg = {"data": str(f), "heldout": str(hf), "limit": None, "seed": 1}
        wr([row, {**row, "base_id": "TR2"}]); d, info = T.read_data(cfg, ["row", "completion"]); ok(len(d) == 1 and info["rows_heldout_dropped"] == 1, "held-out problems are dropped")
        wr([{**row, "split": "test"}]); raises(AssertionError, lambda: T.read_data(cfg, ["row"]), "a test row is refused")
        wr([{**row, "base_id": T.C.SPLITS["easy"]["test"][0]}]); raises(AssertionError, lambda: T.read_data(cfg, ["row"]), "a test problem is refused whatever its split says")
        wr([{**row, "instruction": "P2x"}]); raises(AssertionError, lambda: T.read_data(cfg, ["row"]), "another instruction is refused")

print(f"{N[0] - len(FAILS)} of {N[0]} checks passed"); sys.exit(1 if FAILS else 0)
