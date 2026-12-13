"""Shared paths and helpers for the analysis_why scripts. Every state file is read with numpy.load (not extract_states_v2.load)."""
import csv, json, os, pathlib

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
S = pathlib.Path(os.environ.get("ACL_S", "~/scratch/Abstention")).expanduser()       # cluster scratch with the state files
DATA = REPO / "analysis_why/data"
RESULTS = REPO / "acl/v2/results"
SEED, N_BOOT = 0, 2000                                                                # bootstrap: 2,000 resamples of problems, seed 0

SPLITS = json.loads((REPO / "acl/v2/items/splits.json").read_text())
LLAMA_ARMS = ["P0", "P1", "P2x", "PS", "P1_dial1.5", "P1_outgate", "P1_key", "P1_dummy", "steer_plain", "steer_gated", "steer_random",
              "sft_L", "sft_A", "reft_L", "reft_A", "dpo_L", "dpo_A", "grpo_L", "grpo_A", "ppo_L", "ppo_A"]
TRAINED = ["sft_L", "sft_A", "reft_L", "reft_A", "dpo_L", "dpo_A", "grpo_L", "grpo_A", "ppo_L", "ppo_A"]


def read_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def scored(arm, judge="claude", folder="scored"):
    with open(RESULTS / folder / judge / f"{arm}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def replies(arm, folder="replies"):
    return read_jsonl(RESULTS / folder / f"{arm}_s11.jsonl")


def write_csv(name, rows):
    DATA.mkdir(parents=True, exist_ok=True)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(DATA / name, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)
    print(f"wrote analysis_why/data/{name} ({len(rows)} rows)")


def boot(values, seed=SEED, n_boot=N_BOOT):
    """Mean of per-problem values and a percentile 95% interval from resampling problems."""
    v = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(v), (n_boot, len(v)))
    m = v[idx].mean(axis=1)
    return float(v.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_stat(n, fn, seed=SEED, n_boot=N_BOOT):
    """Percentile 95% interval of fn(problem index array) over resamples of n problems."""
    rng = np.random.default_rng(seed)
    vals = [fn(rng.integers(0, n, n)) for _ in range(n_boot)]
    vals = [x for x in vals if x is not None and np.isfinite(x)]
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


def r3(x):
    return None if x is None else round(float(x), 3)
