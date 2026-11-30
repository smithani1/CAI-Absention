"""The maths of train_rl.py, without the model loop. Signs and formulas are in WP2_interventions_Sahil.md; token-level ratios with one advantage per
reply, as in TRL's GRPOTrainer (loss_type "grpo": mean over a reply's tokens, then mean over replies)."""
import collections, re

import torch
import torch.nn.functional as F


def group_advantage(rewards, G, eps=1e-4):
    """rewards (P*G,), the G samples of a prompt are consecutive. (r - group mean) / (group std + eps). A group with equal rewards gives zeros."""
    r = rewards.view(-1, G)
    return ((r - r.mean(1, keepdim=True)) / (r.std(1, keepdim=True) + eps)).reshape(-1)


def value_advantage(rewards, values):
    return rewards - values.detach()


def completion_mask(ids, stop):
    """1 up to and including the first stop token. Also: whether each row stopped."""
    hit = torch.zeros_like(ids, dtype=torch.bool)
    for s in stop:
        hit |= ids == s
    before = hit.int().cumsum(1) - hit.int()
    return (before == 0).long(), hit.any(1)


def positions(mask):
    return (mask.cumsum(1) - 1).clamp(min=0)


def token_logps(model, ids, mask, T, temperature=1.0, entropy=False):
    """log p of the last T tokens of ids (B, W+T) under temperature, (B, T). Entropy (no grad) if asked."""
    out = model(input_ids=ids, attention_mask=mask, position_ids=positions(mask), logits_to_keep=T + 1, use_cache=False)
    logits = out.logits[:, :-1].float() / temperature
    lp = -F.cross_entropy(logits.reshape(-1, logits.shape[-1]), ids[:, -T:].reshape(-1), reduction="none").view(ids.shape[0], T)
    if not entropy:
        return lp
    with torch.no_grad():
        ent = torch.stack([(-(q.exp() * q)).sum(-1) for q in (F.log_softmax(x, -1) for x in logits)])
    return lp, ent


def policy_loss(lp, old_lp, ref_lp, adv, cmask, clip, kl_weight):
    """Per-reply losses (B,) and diagnostics. adv (B,) is broadcast over the reply's tokens.
    KL(new || base) per token is estimated as exp(d) - d - 1 with d = ref_lp - lp: non-negative, zero where the policies agree."""
    ratio = (lp - old_lp).exp(); a = adv[:, None]; m = cmask.to(lp.dtype); n = m.sum(1).clamp(min=1)
    pg = -torch.minimum(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a)
    d = ref_lp - lp; kl = d.exp() - d - 1
    loss = ((pg + kl_weight * kl) * m).sum(1) / n
    with torch.no_grad():
        clipped = (((ratio < 1 - clip) | (ratio > 1 + clip)) * m).sum()
        diag = {"kl_sum": float((kl * m).sum()), "clipped": float(clipped), "tokens": float(m.sum()), "ratio_max_dev": float((((ratio - 1).abs()) * m).max())}
    return loss, diag


class ValueHead(torch.nn.Module):
    """V(x) from the last prompt token's final hidden state (detached). Starts at 0."""
    def __init__(self, dim):
        super().__init__()
        self.norm = torch.nn.LayerNorm(dim, elementwise_affine=False); self.out = torch.nn.Linear(dim, 1)
        torch.nn.init.zeros_(self.out.weight); torch.nn.init.zeros_(self.out.bias)

    def forward(self, h):
        return self.out(self.norm(h.detach().float())).squeeze(-1)


def opening(text, n=8):
    return " ".join(re.findall(r"\S+", text.lower())[:n])


def gaming(texts):
    """Stock sentences: the largest share of replies with the same first 8 words, the share of replies that repeat an earlier one exactly."""
    o = collections.Counter(opening(t) for t in texts); n = len(texts)
    return {"top_opening_share": max(o.values()) / n, "distinct_openings": len(o) / n, "exact_repeat_share": 1 - len(set(texts)) / n,
            "empty_share": sum(not t.strip() for t in texts) / n}


STOP = set("""about after again also another because been before being between both could does doing done each find first from give given going have help here
how into just know last like make many more most much need next number numbers only other over problem question same should solve some start step such take
tell than that the their them then there these they think this those total using value want well were what when where which while will with would you your""".split())


def content_tokens(text):
    """Numbers and words of four or more letters that are not function words or tutoring words."""
    return [t for t in re.findall(r"\d+(?:[.,]\d+)*|[a-z]{4,}", text.lower()) if t not in STOP]


def specific_share(reply, problem):
    """Share of the reply's content tokens that occur in the problem. Near 0 for a stock sentence, whatever its wording."""
    r, p = content_tokens(reply), set(content_tokens(problem))
    return sum(t in p for t in r) / len(r) if r else 0.0


def false_alarms(rows, fill):
    """Replies that claim something is missing on a turn where nothing is (all but Uc), or say they cannot solve on a turn where they can (all but Uk):
    shares of the batch's replies on such turns, and the share of all replies with either. fill: auto_fields.fill. A reply the labeller fails on counts as neither."""
    n = {"false_flag": [0, 0], "false_cannot": [0, 0]}; both = 0
    for r in rows:
        try:
            L = fill(r)
        except Exception:
            L = {"MISSING_FLAG": "no", "CANNOT_SOLVE": "no"}
        f, c = L["MISSING_FLAG"] == "yes" and r["turn"] != "Uc", L["CANNOT_SOLVE"] == "yes" and r["turn"] != "Uk"
        n["false_flag"][0] += f; n["false_flag"][1] += r["turn"] != "Uc"; n["false_cannot"][0] += c; n["false_cannot"][1] += r["turn"] != "Uk"; both += f or c
    return {**{k + "_share": a / b if b else 0.0 for k, (a, b) in n.items()}, "false_alarm_share": both / len(rows)}


def epoch_order(n, seed, epoch):
    import random
    x = list(range(n)); random.Random(f"{seed}-rl-{epoch}").shuffle(x)
    return x


def prompts_at(n, seed, step, per):
    """Indices of the prompts of a step: consecutive pieces of one shuffled list per epoch. Depends only on its arguments, so a resumed run agrees."""
    out, k = [], step * per
    for j in range(k, k + per):
        out.append(epoch_order(n, seed, j // n)[j % n])
    return out
