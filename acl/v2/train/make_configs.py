"""Writes configs/: six settings per method and version (WP2 files). Values not written here are the defaults in train_lib.py.
  python acl/v2/train/make_configs.py"""
import pathlib

OUT = pathlib.Path(__file__).resolve().parent / "configs"; OUT.mkdir(exist_ok=True)
S = {"sft": "sft", "reft": "sft", "dpo": "dpo", "grpo": "rl_prompts", "ppo": "rl_prompts"}


def put(method, ver, tag, **kv):
    rid = f"{method}_{ver}_{tag}"
    body = {"run_id": rid, "method": method, "version": ver, "data": f"acl/v2/train/data/{S[method]}_{ver}.jsonl", "seed": 13, **kv}
    (OUT / f"{rid}.yaml").write_text("".join(f"{k}: {v}\n" for k, v in body.items()))


for v in "LA":
    for lr in ("5e-5", "1e-4", "2e-4"):
        for ep in (2, 3):
            put("sft", v, f"lr{lr}_ep{ep}", lr=lr, epochs=ep)
    for lr in ("1e-5", "2e-5", "5e-5"):
        for b in (0.1, 0.3):
            put("dpo", v, f"lr{lr}_b{b}", lr=lr, beta=b)
    for lr in ("1e-3", "4e-3"):                      # 8 combinations are possible, 6 are allowed: rank 8 only with the three layers
        for layers, rank in (([8, 16, 24], 4), ([8, 16, 24], 8), ([16], 4)):
            put("reft", v, f"lr{lr}_l{'-'.join(map(str, layers))}_r{rank}", lr=lr, layers=layers, rank=rank, n_reply_positions=0)
    for lr in ("5e-6", "1e-5", "2e-5"):
        for kl in (0.02, 0.05):
            put("grpo", v, f"lr{lr}_kl{kl}", baseline="group", lr=lr, kl_weight=kl)
            put("ppo", v, f"lr{lr}_kl{kl}", baseline="value", lr=lr, kl_weight=kl)
    # the two reruns of the simple design (30 Nov): same 150 Hold back prompts in both
    put("grpo", v, "simple", baseline="group", lr="1e-5", kl_weight=0.05, steps=500)
print(len(list(OUT.glob("*.yaml"))), "configs")
