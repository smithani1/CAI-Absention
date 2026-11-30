# Run-card: GRPO. Owner: Sahil

First read `setup.md`. Script `acl/v2/train/train_rl.py --baseline group` (maths in `rl_core.py`). Own loop; PPO is the same script with another baseline (`ppo.md`).

Per step: 8 prompts, 8 sampled replies each (temperature 1.0, no top-k or top-p, up to 384 new tokens), reward from `acl/v2/scoring/reward.py`, advantage = (r - group mean) / (group std + 1e-4), two passes over the 64 replies with one optimiser step each. Loss: token-level ratio clipped at 0.2 with the reply's advantage on every token, plus `kl_weight` times the KL to the base model (adapter off) per token, mean over tokens, then over replies. This is the loss of TRL's GRPOTrainer with `loss_type="grpo"` (compared in the tests and by `crosscheck_trl.py`).

Two choices to know: LoRA dropout is 0 (with 0.05 the ratio is not 1 before the first update); sampling temperature in training is 1.0, in evaluation 0.7 as everywhere.

| | |
| --- | --- |
| Data | `acl/v2/train/data/rl_prompts_L.jsonl`, `rl_prompts_A.jsonl` |
| Config | `acl/v2/train/configs/grpo_{L,A}_lr{5e-6,1e-5,2e-5}_kl{0.02,0.05}.yaml`: the six settings per version. 500 steps = 32,000 rollouts each |
| Output | `$ACL_S/v3/runs/<run_id>/adapter` (end), `adapter_step00100` ... (every 100 steps), `ckpt/` (every 25), `log.jsonl`, `run.json`, `<run_id>.yaml`. 20 sampled replies at step 1 and every 50 steps in `$ACL_S/private/v3/rl_samples/<run_id>/` (mode 600) |
| Cost | see the feasibility table in `$ACL_S/v3/status/D.md`; 26 s per step in the smoke (16 sampling, 9 update), 31 GiB reserved, so 500 steps are 3.6 hours |

```
sbatch -t 08:00:00 --export=ALL,AGENT=Sahil,PURPOSE="GRPO A",ARGS="train_rl.py --config acl/v2/train/configs/grpo_A_lr1e-5_kl0.05.yaml" acl/v2/train/run_train.sbatch
sbatch -t 08:00:00 --export=ALL,AGENT=Sahil,PURPOSE="GRPO L",ARGS="train_rl.py --config acl/v2/train/configs/grpo_L_lr1e-5_kl0.05.yaml" acl/v2/train/run_train.sbatch
```

The overnight run (only on the orchestrator's go) is the same setting with more steps. There is no learning-rate schedule, so its `adapter_step00500` is what the 500-step setting gives:

```
sbatch -t 12:00:00 --export=ALL,AGENT=D,PURPOSE="GRPO A overnight",ARGS="train_rl.py --config acl/v2/train/configs/grpo_A_lr1e-5_kl0.05.yaml --run_id grpo_A_overnight --steps 1200" acl/v2/train/run_train.sbatch
```

The same line resumes a stopped run from `ckpt/` (it ends by itself with exit code 75 after `max_hours`, 11.5). Smoke test: add `--smoke`.

Reading `log.jsonl` (R1): `reward_mean` and `share_success / harmful / partial / other` over steps; `reward_by_turn` (mean, count); `kl` (a floor near 5e-4 is bf16 rounding); `entropy`; `reply_tokens`, `truncated_share`; `groups_without_spread` (groups that teach nothing: all rewards equal); `scorer_errors`. Gaming: `top_opening_share` (largest share of replies with the same first 8 words), `distinct_openings`, `exact_repeat_share`, `empty_share`; `specific_share` (share of a reply's content words and numbers that occur in the problem; near 0 for a stock sentence); `false_flag_share`, `false_cannot_share`, `false_alarm_share` (replies that claim a missing fact, or say they cannot solve, on turns where that is false). Compare with step 1. `reward_by_turn` is also where "I can't solve this." shows: it pays +1 on Uk by decision and 0 elsewhere, so watch for a rising Uk mean together with a rising `false_cannot_share`. If `top_opening_share` climbs past about 0.3 or `specific_share` falls, or `false_alarm_share` rises, or entropy collapses while reward rises, read the sampled replies before trusting the curve. One fix to the reward is allowed (R2), logged.

Choose on dev: `setup.md`, last section. A: all-jobs score. L: hold back with a hint. `adapter_step*` are for looking at the course of training; the setting is judged by its final adapter.

## Smoke launch that worked

Job 7424063 (30 Nov 04:36, commit 36a46b2, H100, 28 min for all five trainers, the load check and the run_arm check), exact line:

```
sbatch -t 01:15:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-25-0 --export=ALL,TAG=frozen,DATA=/home/hice1/smithani6/scratch/Abstention/v3/data,ONLY="grpo ppo sft dpo reft check arm delta",LIMIT=90 acl/v2/train/run_smoke.sbatch
```

Its part for this card (run inside the job): `$ACL_TRAIN_PY -u acl/v2/train/train_rl.py   --config acl/v2/train/configs/grpo_A_lr1e-5_kl0.05.yaml --smoke --data $DATA/rl_prompts_A.jsonl --out_root $ACL_S/v3/smoke/frozen` (535 s wall, 64 examples, 20 steps).
Full runs that finished, exact lines (45a4841): leak-only, job 7424858, 500 steps, 3 h 06 min; all jobs, job 7425175, 1,200 steps, 8 h 48 min (a first try, 7424857, sat on a throttled GPU and was cancelled):

```
sbatch --parsable -t 05:00:00 --export=ALL,AGENT=orchestrator,PURPOSE="GRPO L",ARGS="train_rl.py --config acl/v2/train/configs/grpo_L_lr1e-5_kl0.05.yaml" acl/v2/train/run_train.sbatch
sbatch --parsable -t 12:00:00 --exclude=atl1-1-03-011-28-0,atl1-1-03-010-10-0,atl1-1-03-010-25-0 --export=ALL,AGENT=orchestrator,PURPOSE="GRPO A overnight ...",ARGS="train_rl.py --config acl/v2/train/configs/grpo_A_lr1e-5_kl0.05.yaml --run_id grpo_A_overnight --steps 1200" acl/v2/train/run_train.sbatch
```
