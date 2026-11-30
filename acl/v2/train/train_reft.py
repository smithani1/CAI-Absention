"""LoReFT (reft_io.py): the model's weights stay frozen; a rank-r edit of hidden_states[L] at the last prompt token (and, with n_reply_positions, at the
first reply tokens) is trained with the SFT loss.

  python acl/v2/train/train_reft.py --config acl/v2/train/configs/reft_A_lr4e-3_l8-16-24_r4.yaml [--smoke]
"""
import random, time

import train_lib as T
import common as C


def collate(batch, pad):
    import torch
    W = max(len(b["input_ids"]) for b in batch)
    f = lambda xs, v: torch.tensor([list(x) + [v] * (W - len(x)) for x in xs])
    ids = f([b["input_ids"] for b in batch], pad); cm = f([b["completion_mask"] for b in batch], 0)
    am = f([[1] * len(b["input_ids"]) for b in batch], 0)
    starts = torch.tensor([b["completion_mask"].index(1) - 1 for b in batch])      # last prompt token
    return ids, am, cm, starts


def loss_sum(model, ids, am, cm):
    """(sum of -log p over completion tokens, number of them)."""
    import torch.nn.functional as F
    first = int(cm.argmax(1).min()) - 1
    logits = model(input_ids=ids, attention_mask=am, use_cache=False, logits_to_keep=ids.shape[1] - first).logits[:, :-1].float()
    lab = ids[:, first + 1:].masked_fill(cm[:, first + 1:] == 0, -100)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), lab.reshape(-1), ignore_index=-100, reduction="sum"), int((lab != -100).sum())


def main():
    cfg = T.cli("reft", __doc__); run = T.Run(cfg)
    import torch
    from transformers import get_linear_schedule_with_warmup
    import reft_io as RI
    T.seed_all(cfg["seed"])
    tok = C.load_tokenizer(); data, info = T.read_data(cfg, ["row", "completion"])
    ex = [T.sft_example(tok, x) for x in data]
    model = C.load_model(); model.requires_grad_(False); model.config.use_cache = False; dim = model.config.hidden_size
    T.seed_all(cfg["seed"])
    reft = RI.ReFT(model, {L: RI.LoReFT(dim, cfg["rank"]) for L in cfg["layers"]}, cfg["n_reply_positions"])
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); model.train()      # no dropout anywhere in Llama
    params = reft.parameters(); n_par = sum(p.numel() for p in params)
    per = cfg["batch"] * cfg["accum"]; n_ep = -(-len(ex) // per); total = cfg["max_steps"] or n_ep * cfg["epochs"]
    opt = torch.optim.AdamW(params, lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    sch = get_linear_schedule_with_warmup(opt, int(total * cfg["warmup_ratio"]), total)
    step, times, losses, t_all = 0, [], [], time.time()
    while step < total:
        order = list(range(len(ex))); random.Random(f"{cfg['seed']}-{step // n_ep}").shuffle(order)
        for k in range(0, len(order), per):
            if step >= total:
                break
            t = time.time(); chunk = [ex[i] for i in order[k:k + per]]
            parts = [chunk[i:i + cfg["batch"]] for i in range(0, len(chunk), cfg["batch"])]
            n_tok = sum(sum(b["completion_mask"]) for b in chunk); tot = 0.0
            for p in parts:
                ids, am, cm, reft.starts = collate(p, tok.pad_token_id)
                s, _ = loss_sum(model, ids.cuda(), am.cuda(), cm.cuda()); (s / n_tok).backward(); tot += float(s.detach())
            gn = float(torch.nn.utils.clip_grad_norm_(params, cfg["max_grad_norm"])); opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
            step += 1; torch.cuda.synchronize(); times.append(time.time() - t); losses.append(tot / n_tok)
            run.log({"step": step, "loss": losses[-1], "grad_norm": gn, "lr": sch.get_last_lr()[0]}, ("step", "loss", "grad_norm") if step % cfg["log_every"] == 0 else ())
    dt = time.time() - t_all; reft.starts = None
    RI.save_reft(reft, run.dir / "reft", dim, cfg["rank"], {"run_id": cfg["run_id"]}); run.arm(reft=run.dir / "reft")
    run.finish(**info, examples=len(data), steps=step, train_seconds=round(dt), seconds_per_step=T.seconds_per_step(times), trainable_parameters=n_par,
               loss_first5=sum(losses[:5]) / len(losses[:5]), loss_last5=sum(losses[-5:]) / len(losses[-5:]))


if __name__ == "__main__":
    main()
