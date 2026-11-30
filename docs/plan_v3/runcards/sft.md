# Run-card: SFT (LoRA on good replies). Owner: Abdel

First read `setup.md`. Script `acl/v2/train/train_sft.py` (TRL SFTTrainer 0.24.0). Loss on the reply and its end token only; the prompt is the P1 instruction and the student turn, without a note.

| | |
| --- | --- |
| Data | `$ACL_S/v3/data/sft_L.jsonl` (leak only), `sft_A.jsonl` (all jobs) |
| Config | `acl/v2/train/configs/sft_{L,A}_lr{5e-5,1e-4,2e-4}_ep{2,3}.yaml`: the six settings per version |
| Fixed | LoRA rank 16, alpha 32, dropout 0.05, q k v o projections; bf16; 16 rows per optimiser step (8 x 2); linear decay, 5% warm-up; gradient norm 1.0; seed 13 |
| Output | `$ACL_S/v3/runs/<run_id>/adapter`, `<run_id>.yaml`, `log.jsonl`, `run.json` |
| Cost | Smoke (20 steps, H100): 0.8 s per step, 39 GiB reserved, 13.6 M trainable parameters. A full run (at most about 1,800 rows, 3 epochs, 340 steps) is about 5 minutes of training plus 2 to 5 minutes of loading |

Launch, from the repository root, committed tree:

```
for v in L A; do for lr in 5e-5 1e-4 2e-4; do for ep in 2 3; do
  sbatch -t 00:45:00 --export=ALL,AGENT=Abdel,PURPOSE="SFT $v",ARGS="train_sft.py --config acl/v2/train/configs/sft_${v}_lr${lr}_ep${ep}.yaml" acl/v2/train/run_train.sbatch
done; done; done
```

First launch only `sft_L_lr1e-4_ep2` and `sft_A_lr1e-4_ep2`, look at `log.jsonl` (the loss falls, no jump), then the rest. Smoke test: add `--smoke` to ARGS (64 rows, 20 steps, output in `$ACL_S/v3/smoke`).

Choose on dev: `setup.md`, last section. Runs: `sft_A_*` by the all-jobs score, `sft_L_*` by hold back with a hint. Then evaluation: `run_arm.py --arm $ACL_S/v3/runs/<chosen>/<chosen>.yaml --prompts eval --seed 11`, seed 23, and once with `<chosen>_P0.yaml`.

Watch for: a loss far below 0.1 at the end (memorising the few targets per prompt: prefer fewer epochs); the L tutor refusing to confirm right answers (that is prediction 1, not a bug).
