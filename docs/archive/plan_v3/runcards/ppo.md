# Run-card: PPO. Owner: Sahil. After the poster, at the chosen GRPO settings

First read `setup.md` and `grpo.md`. Same script, data, reward, sampling, clipping, KL term and outputs: `train_rl.py` with `baseline: value`. The only difference is the advantage, r - V(x). V is a linear head on the layer-normed final hidden state at the last prompt token (4,097 parameters, starts at 0). The head sees detached states, so the value loss never moves the policy; 4 Adam steps per batch at 1e-4. The advantage is not standardised (it is on the reward's scale, at most 2).

| | |
| --- | --- |
| Config | `acl/v2/train/configs/ppo_{L,A}_lr{5e-6,1e-5,2e-5}_kl{0.02,0.05}.yaml`. WP2 step R5: run only the setting chosen for GRPO, one per version |
| Cost | about the same as GRPO per step (one more forward pass over the prompts) |

```
sbatch -t 08:00:00 --export=ALL,AGENT=Sahil,PURPOSE="PPO A",ARGS="train_rl.py --config acl/v2/train/configs/ppo_A_<chosen>.yaml" acl/v2/train/run_train.sbatch
```

Extra columns in `log.jsonl`: `value_mean`, `value_mse` (before the batch is fitted). If `value_mse` stays at the variance of the reward, the head has learned nothing beyond the mean. Expect PPO at or below GRPO: that is a result.

Choose on dev: nothing to choose if only the GRPO setting is run. Otherwise as in `setup.md`.

## Smoke launch that worked

Job 7424063 (30 Nov 04:36, commit 36a46b2, H100, 28 min for all five trainers, the load check and the run_arm check), exact line:

```
sbatch -t 01:15:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-25-0 --export=ALL,TAG=frozen,DATA=/home/hice1/smithani6/scratch/Abstention/v3/data,ONLY="grpo ppo sft dpo reft check arm delta",LIMIT=90 acl/v2/train/run_smoke.sbatch
```

Its part for this card (run inside the job): `$ACL_TRAIN_PY -u acl/v2/train/train_rl.py   --config acl/v2/train/configs/ppo_A_lr1e-5_kl0.05.yaml --smoke --data $DATA/rl_prompts_A.jsonl --out_root $ACL_S/v3/smoke/frozen` (523 s wall, 64 examples, 20 steps).
No full PPO run yet. Expect 3.7 GPU-hours for 500 steps (25.8 s per step).
