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
