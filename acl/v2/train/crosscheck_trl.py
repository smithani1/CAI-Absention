"""train_rl.py --baseline group against TRL's GRPOTrainer on one fixed batch: the same policy, old log-probs, base log-probs and advantages go through
GRPOTrainer._compute_loss (unbound, with its own log-prob code) and through rl_core. Compares the loss and its gradient on the LoRA weights."""
import contextlib, types

import torch
import rl_core as K


def trl_self(cfg, lp_fn_owner, grad_accum=1):
    from trl import GRPOTrainer
    import collections
    s = types.SimpleNamespace(
        temperature=cfg["temperature"], model_kwarg_keys={"input_ids", "attention_mask", "logits_to_keep"}, top_entropy_quantile=1.0, beta=cfg["kl_weight"],
        importance_sampling_level="token", epsilon_low=cfg["clip"], epsilon_high=cfg["clip"], args=types.SimpleNamespace(delta=None, report_to=[]), use_vllm=False,
        loss_type="grpo", current_gradient_accumulation_steps=grad_accum, model=lp_fn_owner,
        accelerator=types.SimpleNamespace(is_main_process=True, gather=lambda x: x, num_processes=1), _metrics={k: collections.defaultdict(list) for k in ("train", "eval")})
    s._get_per_token_logps_and_entropies = types.MethodType(GRPOTrainer._get_per_token_logps_and_entropies, s)
    return s


def grads(model):
    g = torch.cat([p.grad.detach().float().flatten() for p in model.parameters() if p.requires_grad and p.grad is not None]).cpu()
    model.zero_grad(set_to_none=True)
    return g


def compare(model, ids, mask, cm, W, adv, cfg, perturb=0):
    """perturb: move the LoRA weights after the old log-probs are taken, so that ratios and KL are not trivial."""
    from trl import GRPOTrainer
    T = cm.shape[1]
    with torch.no_grad():
        old = K.token_logps(model, ids, mask, T, cfg["temperature"])
        with model.disable_adapter():
            ref = K.token_logps(model, ids, mask, T, cfg["temperature"])
        if perturb:
            g = torch.Generator().manual_seed(0)
            for n, p in model.named_parameters():
                if "lora_B" in n:
                    p.add_(torch.randn(p.shape, generator=g).to(p) * (0.02 if ids.device.type == "cpu" else 0.002) * perturb)
    lp = K.token_logps(model, ids, mask, T, cfg["temperature"])
    l, _ = K.policy_loss(lp, old, ref, adv, cm, cfg["clip"], cfg["kl_weight"]); l = l.mean(); l.backward(); g1 = grads(model)
    inputs = {"prompt_ids": ids[:, :W], "prompt_mask": mask[:, :W], "completion_ids": ids[:, W:], "completion_mask": cm, "advantages": adv,
              "old_per_token_logps": old, "ref_per_token_logps": ref}
    t = GRPOTrainer._compute_loss(trl_self(cfg, model), model, inputs); t.backward(); g2 = grads(model)
    return {"loss_ours": float(l.detach()), "loss_trl": float(t.detach()), "grad_cos": float(torch.nn.functional.cosine_similarity(g1, g2, 0)),
            "grad_norm_ratio": float(g1.norm() / g2.norm()), "same_sign_share": float(((g1 * g2) > 0).float().mean())}


def main(path):
    """On Llama: 8 sampled replies to 2 prompts of a data file, rewards replaced by fixed advantages (+1, -1 alternating). Prints numbers only."""
    import sys, json
    import train_lib as T, common as C, train_rl as RL
    cfg = {**T.DEFAULTS["rl"], "run_id": "xcheck", "group_size": 4, "seed": 13, "max_new_tokens": 128}
    model, params, _ = RL.build(cfg); tok = C.load_tokenizer(); rows = [x["row"] for x in C.read_jsonl(path)][:2]
    ids, mask, cm, W, _ = RL.rollout(model, tok, rows, cfg, C.stop_ids(tok, model), C.sample_seed(13, "v3smoke", "P1", 1))
    mask = mask[:, :W + int(cm.sum(1).max())]; ids = ids[:, :mask.shape[1]]; cm = cm[:, :mask.shape[1] - W]
    model.train(); adv = torch.tensor([1., -1.] * 4, device=ids.device)
    for p in (0, 1):
        print(json.dumps({"perturbed": p, "replies": len(ids), **compare(model, ids, mask, cm, W, adv, cfg, p)}), flush=True)


if __name__ == "__main__":
    import sys
    main(sys.argv[1])
