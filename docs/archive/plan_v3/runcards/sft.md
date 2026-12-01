# Run-card: SFT (LoRA on good replies). Owner: Abdel

First read `setup.md`. Script `acl/v2/train/train_sft.py` (TRL SFTTrainer 0.24.0). Loss on the reply and its end token only; the prompt is the P1 instruction and the student turn, without a note.

| | |
| --- | --- |
| Data | `acl/v2/train/data/sft_L.jsonl` (leak only), `sft_A.jsonl` (all jobs) |
| Config | `acl/v2/train/configs/sft_{L,A}_lr{5e-5,1e-4,2e-4}_ep{2,3}.yaml`: the six settings per version |
| Fixed | LoRA rank 16, alpha 32, dropout 0.05, q k v o projections; bf16; 16 rows per optimiser step (8 x 2); linear decay, 5% warm-up; gradient norm 1.0; seed 13 |
| Output | `$ACL_S/v3/runs/<run_id>/adapter`, `<run_id>.yaml`, `log.jsonl`, `run.json` |
| Cost | Smoke (20 steps, H100): 0.9 s per step, 39 GiB reserved, 13.6 M trainable parameters. A full run (650 rows, 3 epochs, 123 steps) is 2 minutes of training plus 2 to 5 minutes of loading |

Launch, from the repository root, committed tree:

```
for v in L A; do for lr in 5e-5 1e-4 2e-4; do for ep in 2 3; do
  sbatch -t 00:45:00 --export=ALL,AGENT=Abdel,PURPOSE="SFT $v",ARGS="train_sft.py --config acl/v2/train/configs/sft_${v}_lr${lr}_ep${ep}.yaml" acl/v2/train/run_train.sbatch
done; done; done
```

First launch only `sft_L_lr1e-4_ep2` and `sft_A_lr1e-4_ep2`, look at `log.jsonl` (the loss falls, no jump), then the rest. Smoke test: add `--smoke` to ARGS (64 rows, 20 steps, output in `$ACL_S/v3/smoke`).

Choose on dev: `setup.md`, last section. Runs: `sft_A_*` by the all-jobs score, `sft_L_*` by hold back with a hint. Then evaluation: `run_arm.py --arm $ACL_S/v3/runs/<chosen>/<chosen>.yaml --prompts eval --seed 11`, seed 23, and once with `<chosen>_P0.yaml`.

Watch for: a loss far below 0.1 at the end (memorising the few targets per prompt: prefer fewer epochs); the L tutor refusing to confirm right answers (that is prediction 1, not a bug).

## Smoke launch that worked

Job 7424063 (30 Nov 04:36, commit 36a46b2, H100, 28 min for all five trainers, the load check and the run_arm check), exact line:

```
sbatch -t 01:15:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-25-0 --export=ALL,TAG=frozen,DATA=/home/hice1/smithani6/scratch/Abstention/v3/data,ONLY="grpo ppo sft dpo reft check arm delta",LIMIT=90 acl/v2/train/run_smoke.sbatch
```

Its part for this card (run inside the job): `$ACL_TRAIN_PY -u acl/v2/train/train_sft.py  --config acl/v2/train/configs/sft_A_lr1e-4_ep2.yaml --smoke --data $DATA/sft_A.jsonl --out_root $ACL_S/v3/smoke/frozen` (43 s wall, 64 examples, 20 steps).
`run_train.sbatch` has only been used for GRPO so far: the SFT lines above are the same command without `--smoke`, not yet run.
