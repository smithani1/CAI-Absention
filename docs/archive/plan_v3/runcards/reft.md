# Run-card: ReFT (LoReFT). Owner: Abdel

First read `setup.md`. Script `acl/v2/train/train_reft.py`, edit in `acl/v2/train/reft_io.py`: h' = h + R^T (W h + b - R h), R with orthonormal rows. Our own code of the same maths and parameters as pyreft 0.1.0, tested equal to it (one edit and a whole model, `acl/v2/tests/test_train.py`); it works inside plain `generate` and does not need pyreft.

Layer L means hidden_states[L], the output of block L - 1 (as in `steer/hooks.py`); pyreft calls that block layer L - 1. Position: the last prompt token. `n_reply_positions: k` edits the first k reply tokens as well.

| | |
| --- | --- |
| Data | `acl/v2/train/data/sft_L.jsonl`, `sft_A.jsonl` (the SFT files) |
| Config | `acl/v2/train/configs/reft_{L,A}_lr{1e-3,4e-3}_l{8-16-24_r4,8-16-24_r8,16_r4}.yaml`. Eight combinations are possible and six allowed: layer 16 with rank 8 is the one left out |
| Fixed | weights of the model frozen; 16 rows per optimiser step; 3 epochs; AdamW, no weight decay; linear decay, 5% warm-up; seed 13; edit in float32 |
| Output | `$ACL_S/v3/runs/<run_id>/reft/` (`reft.safetensors`, `reft.json`), `<run_id>.yaml`, `log.jsonl`, `run.json` |
| Cost | Smoke (20 steps, H100): 0.6 s per step, 34 GiB reserved, 98,316 trainable parameters (SFT: 13.6 M). A full run (123 steps) is about 2 minutes of training plus loading |

```
for v in L A; do for lr in 1e-3 4e-3; do for c in l8-16-24_r4 l8-16-24_r8 l16_r4; do
  sbatch -t 00:45:00 --export=ALL,AGENT=Abdel,PURPOSE="ReFT $v",ARGS="train_reft.py --config acl/v2/train/configs/reft_${v}_lr${lr}_${c}.yaml" acl/v2/train/run_train.sbatch
done; done; done
```

First launch `reft_A_lr4e-3_l8-16-24_r4` (step E1) and `reft_L_lr4e-3_l8-16-24_r4` (E2).

Choose on dev: `setup.md`, last section. If dev shows the behaviour only in the first sentences, copy a yaml, set `n_reply_positions: 8` and a new `run_id`, and let it replace one of the six (log which one was not run). Load it elsewhere with `model = reft_io.load_reft(model, path)`, left-padded batches; `model.reft_handle.remove()` restores the base.

Watch for: a flat loss from the first steps (one token can carry little: that is a result), replies that break off or loop (learning rate too high).

## Smoke launch that worked

Job 7424063 (30 Nov 04:36, commit 36a46b2, H100, 28 min for all five trainers, the load check and the run_arm check), exact line:

```
sbatch -t 01:15:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-25-0 --export=ALL,TAG=frozen,DATA=/home/hice1/smithani6/scratch/Abstention/v3/data,ONLY="grpo ppo sft dpo reft check arm delta",LIMIT=90 acl/v2/train/run_smoke.sbatch
```

Its part for this card (run inside the job): `$ACL_TRAIN_PY -u acl/v2/train/train_reft.py --config acl/v2/train/configs/reft_A_lr4e-3_l8-16-24_r4.yaml --smoke --data $DATA/sft_A.jsonl --out_root $ACL_S/v3/smoke/frozen` (33 s wall, 64 examples, 20 steps).
`run_train.sbatch` has only been used for GRPO so far: the ReFT lines above are the same command without `--smoke`, not yet run.
