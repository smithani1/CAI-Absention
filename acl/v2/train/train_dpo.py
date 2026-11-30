"""Direct preference optimisation with LoRA (TRL DPOTrainer). The reference model is the base: the same weights with the adapter disabled.

  python acl/v2/train/train_dpo.py --config acl/v2/train/configs/dpo_A_lr2e-5_b0.1.yaml [--smoke]
"""
import time

import train_lib as T
import common as C


def main():
    cfg = T.cli("dpo", __doc__); run = T.Run(cfg)
    from datasets import Dataset
    from transformers import TrainerCallback
    from trl import DPOConfig, DPOTrainer
    T.seed_all(cfg["seed"])
    tok = C.load_tokenizer(); data, info = T.read_data(cfg, ["row", "chosen", "rejected"])
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    assert tok.eos_token_id == eot                                   # TRL appends eos to both replies
    ds = Dataset.from_list([{"prompt": C.render(tok, x["row"]), "chosen": x["chosen"].strip(), "rejected": x["rejected"].strip()} for x in data])
    model = C.load_model(); model.config.use_cache = False
    args = DPOConfig(output_dir=str(run.dir / "hf"), num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"] or -1, per_device_train_batch_size=cfg["batch"],
                     gradient_accumulation_steps=cfg["accum"], learning_rate=cfg["lr"], lr_scheduler_type="linear", warmup_ratio=cfg["warmup_ratio"],
                     weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"], bf16=True, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="no", report_to=[], seed=cfg["seed"], data_seed=cfg["seed"],
                     beta=cfg["beta"], loss_type="sigmoid", max_length=None, max_prompt_length=None, max_completion_length=None, disable_tqdm=True)
    marks, hist = [time.time()], []

    class Log(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            marks.append(time.time())

        def on_log(self, a, state, control, logs=None, **kw):
            if "loss" in logs:
                rec = {"step": state.global_step, **{k: float(logs[k]) for k in ("loss", "learning_rate", "rewards/margins", "rewards/accuracies", "logps/chosen", "logps/rejected") if k in logs}}
                hist.append(rec); run.log(rec, ("step", "loss", "rewards/margins") if state.global_step % cfg["log_every"] == 0 else ())

    tr = DPOTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=T.lora_config(cfg), callbacks=[Log()])
    for x, d in list(zip(data, tr.train_dataset))[:20]:               # TRL's tokens are ours
        assert d["prompt_input_ids"] == T.prompt_ids(tok, x["row"]) and d["chosen_input_ids"] == T.completion_ids(tok, x["chosen"]) and d["rejected_input_ids"] == T.completion_ids(tok, x["rejected"])
    T.seed_all(cfg["seed"]); t = time.time(); tr.train(); dt = time.time() - t
    tr.model.save_pretrained(run.dir / "adapter"); run.arm(lora=run.dir / "adapter")
    steps = [b - a for a, b in zip(marks, marks[1:])]; mean = lambda k, s: sum(h[k] for h in s) / len(s)
    run.finish(**info, examples=len(data), steps=tr.state.global_step, train_seconds=round(dt), seconds_per_step=T.seconds_per_step(steps),
               trainable_parameters=T.trainable(tr.model), loss_first5=mean("loss", hist[:5]), loss_last5=mean("loss", hist[-5:]),
               margin_first5=mean("rewards/margins", hist[:5]), margin_last5=mean("rewards/margins", hist[-5:]))


if __name__ == "__main__":
    main()
