"""Supervised fine-tuning with LoRA (TRL SFTTrainer): loss on the completion and its <|eot_id|> only.

  python acl/v2/train/train_sft.py --config acl/v2/train/configs/sft_A_lr1e-4_ep2.yaml [--smoke]
"""
import time

import train_lib as T
import common as C


def make_dataset(tok, data):
    from datasets import Dataset
    return Dataset.from_list([T.sft_example(tok, x) for x in data])


def main():
    cfg = T.cli("sft", __doc__); run = T.Run(cfg)
    from transformers import TrainerCallback
    from trl import SFTConfig, SFTTrainer
    import torch
    T.seed_all(cfg["seed"])
    tok = C.load_tokenizer(); data, info = T.read_data(cfg, ["row", "completion"])
    ds = make_dataset(tok, data); model = C.load_model(); model.config.use_cache = False
    args = SFTConfig(output_dir=str(run.dir / "hf"), num_train_epochs=cfg["epochs"], max_steps=cfg["max_steps"] or -1, per_device_train_batch_size=cfg["batch"],
                     gradient_accumulation_steps=cfg["accum"], learning_rate=cfg["lr"], lr_scheduler_type="linear", warmup_ratio=cfg["warmup_ratio"],
                     weight_decay=cfg["weight_decay"], max_grad_norm=cfg["max_grad_norm"], bf16=True, gradient_checkpointing=True,
                     gradient_checkpointing_kwargs={"use_reentrant": False}, logging_steps=1, save_strategy="no", report_to=[], seed=cfg["seed"], data_seed=cfg["seed"],
                     max_length=None, packing=False, completion_only_loss=True, dataset_kwargs={"skip_prepare_dataset": True}, dataloader_num_workers=0,
                     disable_tqdm=True)
    marks = [time.time()]; losses = []

    class Log(TrainerCallback):
        def on_step_end(self, a, state, control, **kw):
            marks.append(time.time())

        def on_log(self, a, state, control, logs=None, **kw):
            if "loss" in logs:
                losses.append(float(logs["loss"])); rec = {"step": state.global_step, "loss": float(logs["loss"]), "lr": float(logs["learning_rate"])}
                run.log(rec, ("step", "loss", "lr") if state.global_step % cfg["log_every"] == 0 else ())

    tr = SFTTrainer(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=T.lora_config(cfg), callbacks=[Log()])
    batch = next(iter(tr.get_train_dataloader()))                   # exactly the completion tokens carry a label
    n_lab = int((batch["labels"] != -100).sum()); eot = tok.convert_tokens_to_ids("<|eot_id|>")
    assert n_lab < batch["labels"].numel() and all(int(row[row != -100][-1]) == eot for row in batch["labels"])
    T.seed_all(cfg["seed"]); t = time.time(); tr.train(); dt = time.time() - t
    tr.model.save_pretrained(run.dir / "adapter"); run.arm(lora=run.dir / "adapter")
    steps = [b - a for a, b in zip(marks, marks[1:])]
    run.finish(**info, examples=len(data), steps=tr.state.global_step, train_seconds=round(dt), seconds_per_step=T.seconds_per_step(steps),
               trainable_parameters=T.trainable(tr.model), loss_first5=sum(losses[:5]) / len(losses[:5]), loss_last5=sum(losses[-5:]) / len(losses[-5:]))


if __name__ == "__main__":
    main()
