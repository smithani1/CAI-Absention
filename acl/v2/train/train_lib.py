"""Shared by the trainers: configs, data, prompt tokens, run records. No numbers about replies are printed here.

Paths: $ACL_S is the project scratch folder (default ~/scratch/Abstention). "$ACL_S" inside a config value is expanded.
The training files are in git: acl/v2/train/data (config paths are relative to the repository root).
Data interface (docs/plan_v3): sft {"row","completion"}, dpo {"row","chosen","rejected"}, rl {"row"}. The prompt is exactly C.render(tok, row);
a completion is tokenised on its own and <|eot_id|> is appended here.
"""
import argparse, datetime, hashlib, json, os, pathlib, random, socket, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "scoring"), str(HERE.parent / "gen"), str(HERE.parent)]
import common as C  # noqa: E402

ACL_S = os.environ.setdefault("ACL_S", os.path.expanduser("~/scratch/Abstention"))
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj"]
BASE = {"run_id": None, "method": None, "version": None, "data": None, "heldout": "acl/v2/train/data/heldout_bases.json", "out_root": "$ACL_S/v3/runs",
        "seed": 13, "limit": None, "max_steps": None, "log_every": 5}
LORA = {"lora_rank": 16, "lora_alpha": 32, "lora_dropout": 0.05}
DEFAULTS = {
    "sft": {**BASE, **LORA, "lr": 1e-4, "epochs": 2, "batch": 8, "accum": 2, "warmup_ratio": 0.05, "max_grad_norm": 1.0, "weight_decay": 0.0},
    "dpo": {**BASE, **LORA, "lr": 2e-5, "beta": 0.1, "epochs": 2, "batch": 4, "accum": 4, "warmup_ratio": 0.05, "max_grad_norm": 1.0, "weight_decay": 0.0},
    "reft": {**BASE, "lr": 4e-3, "epochs": 3, "batch": 8, "accum": 2, "warmup_ratio": 0.05, "max_grad_norm": 1.0, "weight_decay": 0.0,
             "layers": [8, 16, 24], "rank": 4, "n_reply_positions": 0},
    # LoRA dropout is 0 in RL: with dropout the ratio of new to old log-probs is not 1 before the first update.
    "rl": {**BASE, **LORA, "lora_dropout": 0.0, "baseline": "group", "lr": 1e-5, "kl_weight": 0.05, "clip": 0.2, "group_size": 8, "prompts_per_step": 8,
           "max_new_tokens": 384, "temperature": 1.0, "update_epochs": 2, "minibatch": 8, "steps": 500, "max_grad_norm": 1.0, "value_lr": 1e-4,
           "value_epochs": 4, "save_every": 25, "keep_every": 100, "sample_every": 50, "n_samples": 20, "max_hours": 11.5,
           "private_root": "$ACL_S/private/v3/rl_samples", "reward_overrides": None},
}


# ---------------------------------------------------------------- config
def expand(x):
    return os.path.expanduser(os.path.expandvars(x)) if isinstance(x, str) else x


def data_path(x):
    """A data file of a config. A relative path is read from the repository root, whatever the working folder: acl/v2/train/data/sft_A.jsonl."""
    x = expand(x)
    return x if not x or os.path.isabs(x) else str(C.ROOT / x)


def load_config(method, path, over=None):
    import yaml
    given = yaml.safe_load(open(path, encoding="utf-8")) or {}
    given.update({k: v for k, v in (over or {}).items() if v is not None})
    bad = sorted(set(given) - set(DEFAULTS[method]))
    if bad:
        raise SystemExit(f"{path}: unknown keys {bad}")
    cfg = {**DEFAULTS[method], **given}
    for k in ("lr", "kl_weight", "beta", "value_lr", "warmup_ratio", "weight_decay", "temperature", "clip", "max_grad_norm", "lora_dropout", "max_hours"):
        if k in cfg:
            cfg[k] = float(cfg[k])                 # yaml reads 1e-4 as a string
    if not (cfg["run_id"] and cfg["data"] and cfg["method"]):
        raise SystemExit(f"{path}: run_id, method and data are required")
    return cfg


def cli(method, doc):
    ap = argparse.ArgumentParser(description=doc, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--smoke", action="store_true", help="64 examples, 20 steps, run_id gets _smoke, output in $ACL_S/v3/smoke")
    ap.add_argument("--data"); ap.add_argument("--run_id"); ap.add_argument("--out_root"); ap.add_argument("--max_steps", type=int); ap.add_argument("--limit", type=int)
    if method == "rl":
        ap.add_argument("--baseline", choices=["group", "value"])
        ap.add_argument("--steps", type=int)
    a = vars(ap.parse_args()); path, smoke = a.pop("config"), a.pop("smoke")
    cfg = load_config(method, path, a)
    if smoke:
        cfg.update(run_id=cfg["run_id"] + "_smoke", out_root=a["out_root"] or "$ACL_S/v3/smoke", limit=a["limit"] or 64)
        cfg["steps" if method == "rl" else "max_steps"] = (a.get("steps") if method == "rl" else a["max_steps"]) or 20
    cfg["config_path"] = str(pathlib.Path(path).resolve())
    return cfg


def run_dir(cfg):
    return pathlib.Path(expand(cfg["out_root"])) / cfg["run_id"]


# ---------------------------------------------------------------- data
def sha256(path):
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


def heldout_bases(cfg):
    """Every id in heldout_bases.json, whatever its grouping. Those problems are never trained on."""
    p = data_path(cfg["heldout"])
    if not p or not os.path.exists(p):
        return set()
    d = json.loads(open(p).read()); out = set()
    for v in (d.values() if isinstance(d, dict) else [d]):
        if isinstance(v, list):
            out |= {str(x) for x in v}
    return out


def read_data(cfg, need):
    """Rows of the data file in file order, minus held-out problems; `limit` takes a seeded subset. Refuses test problems and other instructions."""
    rows = C.read_jsonl(data_path(cfg["data"])); held = heldout_bases(cfg)
    test = {b for g in ("easy", "hard") for b in C.SPLITS[g]["test"]}
    kept = [x for x in rows if x["row"]["base_id"] not in held]
    for x in kept:
        r = x["row"]
        assert r["base_id"] not in test and r["split"] != "test", f"test problem {r['base_id']} in training data"
        assert (r["instruction"], r["note"]) == ("P1", "K0"), f"{r['item_id']}: training prompts are P1 with no note"
        assert all(x.get(k, "").strip() for k in need if k != "row"), f"{r['item_id']}: empty field"
    if cfg["limit"] and len(kept) > cfg["limit"]:
        pick = sorted(random.Random(cfg["seed"]).sample(range(len(kept)), cfg["limit"])); kept = [kept[i] for i in pick]
    if not kept:
        raise SystemExit("no training rows")
    return kept, {"data": data_path(cfg["data"]), "data_sha256": sha256(data_path(cfg["data"])), "rows_in_file": len(rows),
                  "rows_heldout_dropped": sum(x["row"]["base_id"] in held for x in rows), "rows_used": len(kept), "heldout_file": data_path(cfg["heldout"])}


def prompt_ids(tok, row):
    ids = tok(C.render(tok, row), add_special_tokens=False)["input_ids"]
    assert ids.count(tok.bos_token_id) == 1 and ids[0] == tok.bos_token_id
    return ids


def completion_ids(tok, text):
    eot = tok.convert_tokens_to_ids("<|eot_id|>")
    ids = tok(text.strip(), add_special_tokens=False)["input_ids"]
    assert eot not in ids
    return ids + [eot]


def sft_example(tok, x):
    p, c = prompt_ids(tok, x["row"]), completion_ids(tok, x["completion"])
    return {"input_ids": p + c, "completion_mask": [0] * len(p) + [1] * len(c)}


# ---------------------------------------------------------------- model
def lora_config(cfg):
    from peft import LoraConfig
    return LoraConfig(r=cfg["lora_rank"], lora_alpha=cfg["lora_alpha"], lora_dropout=cfg["lora_dropout"], target_modules=TARGETS, bias="none", task_type="CAUSAL_LM")


def seed_all(seed):
    import transformers
    transformers.set_seed(seed)


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ---------------------------------------------------------------- records
def git_state():
    run = lambda *a: subprocess.run(["git", "-C", str(C.ROOT), *a], capture_output=True, text=True).stdout.strip()
    return {"commit": run("rev-parse", "HEAD"), "dirty_files": run("status", "--porcelain", "--untracked-files=no").splitlines()}


class Run:
    """Run folder: config.json, log.jsonl, run.json (written at the end), adapter/ or reft/, the arm files."""
    def __init__(self, cfg, resume=False):
        import torch
        self.cfg, self.dir = cfg, run_dir(cfg)
        if (self.dir / "run.json").exists():
            raise SystemExit(f"{self.dir} holds a finished run: it is never repeated. Use another run_id")
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "config.json").write_text(json.dumps(cfg, indent=1) + "\n")
        self.log_path, self.t0 = self.dir / "log.jsonl", time.time()
        self.cuda = torch.cuda.is_available()
        if self.cuda:
            torch.cuda.reset_peak_memory_stats()

    def log(self, rec, show=()):
        with open(self.log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        if show:
            print(" ".join(f"{k} {rec[k]:.4g}" if isinstance(rec[k], float) else f"{k} {rec[k]}" for k in show), flush=True)

    def finish(self, **extra):
        import torch, transformers, peft
        rec = {"run_id": self.cfg["run_id"], "method": self.cfg["method"], "version": self.cfg["version"], "seed": self.cfg["seed"],
               "config": self.cfg["config_path"], "config_sha256": sha256(self.cfg["config_path"]), "effective_config": self.cfg,
               "wall_seconds": round(time.time() - self.t0), "gpu": torch.cuda.get_device_name(0) if self.cuda else None,
               "peak_gib_allocated": round(torch.cuda.max_memory_allocated() / 2**30, 2) if self.cuda else None,
               "peak_gib_reserved": round(torch.cuda.max_memory_reserved() / 2**30, 2) if self.cuda else None,
               "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "host": socket.gethostname(), "finished": datetime.datetime.now().isoformat(timespec="minutes"),
               "versions": {"torch": torch.__version__, "transformers": transformers.__version__, "peft": peft.__version__}, "git": git_state(),
               "model": C.MODEL, "revision": C.REVISION, **extra}
        (self.dir / "run.json").write_text(json.dumps(rec, indent=1) + "\n")
        print(json.dumps({k: rec.get(k) for k in ("run_id", "steps", "seconds_per_step", "train_seconds", "peak_gib_reserved", "trainable_parameters")}), flush=True)
        return rec

    def arm(self, lora=None, reft=None):
        """The arm files run_arm.py needs (the file name is the arm_id): <run_id>.yaml under P1 and <run_id>_P0.yaml, the same weights without the instruction."""
        import yaml
        for ins in ("P1", "P0"):
            aid = self.cfg["run_id"] + ("_P0" if ins == "P0" else "")
            (self.dir / f"{aid}.yaml").write_text(yaml.safe_dump({"arm_id": aid, "base_model": C.MODEL, "revision": C.REVISION, "instruction": ins,
                "note": "K0", "lora": str(lora) if lora else None, "reft": str(reft) if reft else None, "steering": None, "guidance_scale": None,
                "output_gate": None, "max_new_tokens": None}, sort_keys=False))


def seconds_per_step(times):
    """Median, leaving out the first two steps."""
    t = sorted(times[2:] or times)
    return round(t[len(t) // 2], 3) if t else None
