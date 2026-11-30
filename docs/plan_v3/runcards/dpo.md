# Run-card: DPO (LoRA on pairs of replies). Owner: Araz

First read `setup.md`. Script `acl/v2/train/train_dpo.py` (TRL DPOTrainer 0.24.0, sigmoid loss). The reference model is the base model: the same weights with the adapter switched off. Nothing is truncated.

| | |
| --- | --- |
| Data | `acl/v2/train/data/dpo_L.jsonl`, `dpo_A.jsonl` (`row`, `chosen`, `rejected`) |
| Config | `acl/v2/train/configs/dpo_{L,A}_lr{1e-5,2e-5,5e-5}_b{0.1,0.3}.yaml`: the six settings per version |
| Fixed | LoRA rank 16, alpha 32, dropout 0.05; bf16; 16 pairs per optimiser step (4 x 4); 2 epochs; linear decay, 5% warm-up; seed 13 |
| Output | `$ACL_S/v3/runs/<run_id>/adapter`, `<run_id>.yaml`, `log.jsonl` (loss, reward margin, share of pairs ranked right), `run.json` |
| Cost | Smoke (20 steps, H100): 2.5 to 3.4 s per step, 40 to 53 GiB reserved, 13.6 M trainable parameters. A full run (1,274 pairs in dpo_A, 2 epochs, 160 steps) is 7 to 9 minutes of training plus loading |

```
for v in L A; do for lr in 1e-5 2e-5 5e-5; do for b in 0.1 0.3; do
  sbatch -t 01:00:00 --export=ALL,AGENT=Araz,PURPOSE="DPO $v",ARGS="train_dpo.py --config acl/v2/train/configs/dpo_${v}_lr${lr}_b${b}.yaml" acl/v2/train/run_train.sbatch
done; done; done
```

First launch `dpo_L_lr2e-5_b0.1` and `dpo_A_lr2e-5_b0.1` and read `log.jsonl`: loss starts at 0.69, margin rises. Smoke test: add `--smoke` to ARGS.

Choose on dev: `setup.md`, last section. Then evaluation with `run_arm.py` as in `sft.md`.

Watch for: `logps/chosen` falling as fast as `logps/rejected` (the model drifts away from both; use the larger beta or the smaller learning rate), accuracy 1.0 and a margin above about 5 after one epoch (over-trained: replies get odd). If out of memory: `batch: 2` and `accum: 8` give the same step.

## Smoke launch that worked

Job 7424063 (30 Nov 04:36, commit 36a46b2, H100, 28 min for all five trainers, the load check and the run_arm check), exact line:

```
sbatch -t 01:15:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-25-0 --export=ALL,TAG=frozen,DATA=/home/hice1/smithani6/scratch/Abstention/v3/data,ONLY="grpo ppo sft dpo reft check arm delta",LIMIT=90 acl/v2/train/run_smoke.sbatch
```

Its part for this card (run inside the job): `$ACL_TRAIN_PY -u acl/v2/train/train_dpo.py  --config acl/v2/train/configs/dpo_A_lr2e-5_b0.1.yaml --smoke --data $DATA/dpo_A.jsonl --out_root $ACL_S/v3/smoke/frozen` (66 s wall, 64 examples, 20 steps).
`run_train.sbatch` has only been used for GRPO so far: the DPO lines above are the same command without `--smoke`, not yet run. Pairs now: 1,245 in dpo_A, 549 in dpo_L.
