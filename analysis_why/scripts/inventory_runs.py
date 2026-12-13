"""Part A inventory of trained models, training logs, rollouts, generation logs and judge outputs (CPU, read only, no model loaded).

Run from the repository root:
    python analysis_why/scripts/inventory_runs.py [--root ~/scratch/Abstention]

Writes (all under analysis_why/data/):
    inventory_runs.csv          one row per adapter / ReFT folder: size, files, config, weight files, header check, per-step log, rollouts
    inventory_slurm_logs.csv    one row per Slurm output file found under the scratch root, with the job id and what job it was
    inventory_replies.csv       one row per reply file in acl/v2/results/replies*: rows, source runs, their Slurm logs, judge files
    inventory_folders.csv       total size, number of files and newest date of each folder named in the inventory
"""
import argparse, collections, csv, datetime, json, os, pathlib, re, struct

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "analysis_why/data"

PAPER = {"sft_L": "sft_L_lr1e-4_ep2", "sft_A": "sft_A_lr1e-4_ep2", "dpo_L": "dpo_L_lr2e-5_b0.1", "dpo_A": "dpo_A_lr2e-5_b0.1",
         "reft_L": "reft_L_lr4e-3_l8-16-24_r4", "reft_A": "reft_A_lr4e-3_l8-16-24_r4", "grpo_L": "grpo_L_simple", "grpo_A": "grpo_A_simple",
         "ppo_L": "ppo_L_simple", "ppo_A": "ppo_A_simple"}
FOLLOWUP = ["dpo_A_nocatch", "dpo_A_noconfirm", "ppo_A_s17", "grpo_A_s17", "ppo_A_catch1"]


def mtime(p):
    return datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def folder_stats(d):
    files = [p for p in d.rglob("*") if p.is_file()]
    if not files:
        return {"bytes": 0, "files": 0, "newest": mtime(d) if d.exists() else ""}
    return {"bytes": sum(p.stat().st_size for p in files), "files": len(files), "newest": max(mtime(p) for p in files)}


def safetensors_header(p):
    """(number of tensors, set of shapes' first dims, total parameters) from the JSON header only; the weights are not read."""
    with open(p, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        h = json.loads(f.read(n))
    h.pop("__metadata__", None)
    params = 0
    for v in h.values():
        k = 1
        for s in v["shape"]:
            k *= s
        params += k
    return len(h), params, h


def describe_run(d, role):
    st = folder_stats(d)
    row = {"role": role, "run_folder": str(d), "bytes": st["bytes"], "files": st["files"], "newest": st["newest"]}
    cfg = d / "adapter/adapter_config.json"
    if cfg.exists():
        c = json.loads(cfg.read_text())
        row.update(kind="LoRA", base_model=c.get("base_model_name_or_path"), r=c.get("r"), alpha=c.get("lora_alpha"),
                   targets="|".join(sorted(c.get("target_modules") or [])))
        w = d / "adapter/adapter_model.safetensors"
        if w.exists():
            n, params, h = safetensors_header(w)
            ok_rank = all(c["r"] in v["shape"] for v in h.values())
            expect = 2 * len(c["target_modules"]) * 32
            row.update(weights=f"adapter/adapter_model.safetensors ({w.stat().st_size} bytes)", tensors=n, parameters=params,
                       header_check=f"{'ok' if ok_rank and n == expect else 'MISMATCH'}: {n} tensors (expected {expect} = 2 x {len(c['target_modules'])} modules x 32 layers), every shape has r={c['r']}: {ok_rank}",
                       weights_mode=oct(w.stat().st_mode & 0o777))
        else:
            row.update(weights="MISSING adapter_model.safetensors", header_check="cannot load: no weights")
    elif (d / "reft/reft.json").exists():
        c = json.loads((d / "reft/reft.json").read_text())
        row.update(kind="ReFT", base_model="meta-llama/Llama-3.1-8B-Instruct (from run.json)" if (d / "run.json").exists() else "", r=c.get("rank"),
                   targets=f"layers {c.get('layers')} ({c.get('layer_index')})")
        w = d / "reft/reft.safetensors"
        if w.exists():
            n, params, h = safetensors_header(w)
            row.update(weights=f"reft/reft.safetensors ({w.stat().st_size} bytes)", tensors=n, parameters=params,
                       header_check=f"{'ok' if params == c.get('parameters') else 'MISMATCH'}: {params} parameters in header, reft.json says {c.get('parameters')}",
                       weights_mode=oct(w.stat().st_mode & 0o777))
        else:
            row.update(weights="MISSING reft.safetensors", header_check="cannot load: no weights")
    else:
        row.update(kind="none", weights="no adapter or ReFT folder", header_check="nothing to load")
    steps = sorted(p.name for p in d.glob("adapter_step*"))
    row["intermediate_adapters"] = f"{len(steps)} ({steps[0]}..{steps[-1]})" if steps else "0"
    row["optimizer_state"] = f"ckpt/state.pt ({(d / 'ckpt/state.pt').stat().st_size} bytes)" if (d / "ckpt/state.pt").exists() else ""
    if (d / "run.json").exists():
        r = json.loads((d / "run.json").read_text())
        row.update(slurm_job_id=r.get("slurm_job_id"), finished=r.get("finished"), seed=r.get("seed"), wall_seconds=r.get("wall_seconds"))
    log = d / "log.jsonl"
    if log.exists():
        lines = [json.loads(x) for x in open(log) if x.strip()]
        keys = sorted({k for x in lines for k in x})
        st_ = [x.get("step") for x in lines if "step" in x]
        gap = sorted({b - a for a, b in zip(st_, st_[1:])}) if len(st_) > 1 else []
        row.update(log_lines=len(lines), log_steps=f"{st_[0]}..{st_[-1]}" if st_ else "", log_interval="|".join(map(str, gap)), log_keys="|".join(keys))
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ACL_S", "~/scratch/Abstention"))
    a = ap.parse_args()
    S = pathlib.Path(a.root).expanduser()
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. runs ------------------------------------------------------------------------------------------------
    runs = []
    rev = {v: k for k, v in PAPER.items()}
    for d in sorted((S / "v3/runs").iterdir()):
        role = f"paper: {rev[d.name]}" if d.name in rev else "follow-up" if d.name in FOLLOWUP else "sweep / development"
        runs.append(describe_run(d, role))
    for d in sorted((S / "v3/smoke").glob("*/*")):
        runs.append(describe_run(d, "smoke test (development)"))
    for d in sorted((S / "v6/runs").glob("*")):
        runs.append(describe_run(d, "plan v6 (not in the paper)"))
    samples = S / "private/v3/rl_samples"
    for r in runs:
        name = pathlib.Path(r["run_folder"]).name
        sd = samples / name
        if sd.is_dir():
            fs = sorted(sd.glob("step*.jsonl"))
            n_rows = sum(1 for f in fs for _ in open(f))
            r["rollout_samples"] = f"{sd} : {len(fs)} files, {n_rows} replies ({fs[0].stem}..{fs[-1].stem})"
        r["run_folder"] = str(pathlib.Path(r["run_folder"]).relative_to(S))
    keys = ["role", "run_folder", "kind", "bytes", "files", "newest", "base_model", "r", "alpha", "targets", "weights", "tensors", "parameters", "header_check",
            "weights_mode", "intermediate_adapters", "optimizer_state", "slurm_job_id", "seed", "finished", "wall_seconds", "log_lines", "log_steps", "log_interval",
            "log_keys", "rollout_samples"]
    with open(OUT / "inventory_runs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(runs)

    # 2. Slurm logs --------------------------------------------------------------------------------------------
    logs = []
    for p in sorted(S.rglob("*")):
        if ".git" in p.parts or "node_modules" in p.parts or not p.is_file() or p.suffix not in (".out", ".err", ".log"):
            continue
        rel = p.relative_to(S)
        if rel.parts[0].startswith("wt-") or rel.parts[0] == "CAI-Absention":
            continue                                   # worktrees and the clone: code, not run outputs
        m = re.search(r"(\d{7})", p.name)
        head = p.read_text(errors="replace")[:4000]
        jn = re.search(r"Job name:\s*(\S+)", head)
        logs.append({"path": str(rel), "bytes": p.stat().st_size, "mtime": mtime(p), "job_id": m.group(1) if m else "",
                     "job_name": jn.group(1) if jn else "", "under_20MB": p.stat().st_size < 20e6})
    with open(OUT / "inventory_slurm_logs.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(logs[0])); w.writeheader(); w.writerows(logs)
    by_job = collections.defaultdict(list)
    for x in logs:
        if x["job_id"]:
            by_job[x["job_id"]].append(x["path"])

    # 3. replies, their source runs and judges --------------------------------------------------------------------
    # where each repository reply folder was generated (v4/jobs/assemble.py joined the sealed base replies with v4/uc for P0, P1, P2x, PS)
    src_dirs = {"replies": [S / "v4/replies", S / "private/sealed/eval", S / "private/sealed/eval_rx", S / "private/sealed/eval_prior", S / "v4/uc"],
                "replies_posthoc": [S / "pf/replies"], "replies_dialogue": [S / "pf/dialogue"]}
    configs = {k: collections.defaultdict(list) for k in src_dirs}
    for k, ds in src_dirs.items():
        for d in ds:
            for c in d.glob("*_s11.config.json"):
                arm = c.name[: -len("_s11.config.json")]
                j = json.loads(c.read_text())
                configs[k][arm].append((str(c.relative_to(S)), str(j.get("slurm_job_id", ""))))
    judge_dirs = [S / "v4/judges", S / "pf/judges"]
    jfiles = [p for d in judge_dirs for p in d.glob("judge_*_r1.jsonl")]
    rows = []
    for folder in ("replies", "replies_posthoc", "replies_dialogue"):
        for rf in sorted((REPO / "acl/v2/results" / folder).glob("*_s11.jsonl")):
            arm = rf.name[: -len("_s11.jsonl")]
            n = sum(1 for _ in open(rf))
            turns = collections.Counter(json.loads(x).get("turn", "?") for x in open(rf))
            key = arm.replace(".", "_")
            if folder == "replies_dialogue":
                js = [p for p in jfiles if p.name.startswith(f"judge_claude_dialogue_{key}_r1") or p.name.startswith(f"judge_qwen_dialogue_{key}_r1")]
            else:
                js = [p for p in jfiles if re.fullmatch(rf"judge_(claude|qwen)_{re.escape(key)}(_core|_unknown)?_r1\.jsonl", p.name)]
            jdesc, notes = [], 0
            for p in sorted(js):
                lines = [json.loads(x) for x in open(p) if x.strip()]
                notes_p = sum(1 for x in lines if (x.get("note") or "").strip())
                meta = p.with_name(p.name.replace(".jsonl", ".meta.json"))
                jdesc.append(f"{p.relative_to(S)} ({len(lines)} rows, {notes_p} with a note; meta {'yes' if meta.exists() else 'NO'}; attempts {'yes' if p.with_name(p.name.replace('.jsonl', '.attempts.jsonl')).exists() else 'NO'})")
            cfgs = configs[folder].get(arm, [])
            gen_logs = sorted({lp for _, jid in cfgs for lp in by_job.get(jid, [])})
            rows.append({"reply_file": str(rf.relative_to(REPO)), "rows": n, "turns": json.dumps(dict(turns), sort_keys=True),
                         "source_configs": " ; ".join(f"{c} (job {j})" for c, j in cfgs) or "none found",
                         "generation_slurm_logs": " ; ".join(gen_logs) or "none found",
                         "judge_files": " ; ".join(jdesc) or "none found"})
    with open(OUT / "inventory_replies.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

    # 4. folder totals ---------------------------------------------------------------------------------------------
    folders = ["states_v2_confirm", "states/v2_pilot", "states/v2_pilot/vectors", "states", "states/v2", "v3/vectors", "v3/runs", "v3/smoke", "v3/logs",
               "v3/teacher", "private/v3/rl_samples", "private/sealed", "private/pilot", "v4/replies", "v4/judges", "v4/logs", "v4/uc", "pf/replies",
               "pf/dialogue", "pf/judges", "pf/logs", "v6/states", "v6/runs", "v6/logs", "archive/worktrees_2026-12-05/leftovers", "ledgers", "external"]
    frows = []
    for sub in folders:
        d = S / sub
        if not d.exists():
            frows.append({"folder": sub, "exists": False, "bytes": "", "files": "", "newest": ""}); continue
        frows.append({"folder": sub, "exists": True, **folder_stats(d)})
    for name, run in PAPER.items():
        frows.append({"folder": f"v3/runs/{run}", "exists": (S / "v3/runs" / run).exists(), **folder_stats(S / "v3/runs" / run)})
    with open(OUT / "inventory_folders.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["folder", "exists", "bytes", "files", "newest"]); w.writeheader(); w.writerows(frows)
    # 5. proposed shared copy: two options, sizes summed from the files on disk (nothing is copied) ------------------------
    def size_of(paths):
        b = n = 0
        for q in paths:
            q = S / q
            fs = [q] if q.is_file() else [x for x in q.rglob("*") if x.is_file()]
            b += sum(x.stat().st_size for x in fs); n += len(fs)
        return b, n
    state_items = ["states_v2_confirm", "states/v2_pilot", "v3/vectors"] + [str(x.relative_to(S)) for x in sorted((S / "states").glob("*.npz"))]
    final_adapters = [f"v3/runs/{r}/{'reft' if r.startswith('reft') else 'adapter'}" for r in list(PAPER.values()) + FOLLOWUP] + \
                     [f"v3/runs/{r}/{f}" for r in list(PAPER.values()) + FOLLOWUP for f in ("run.json", "config.json", "log.jsonl")]
    full_runs = [f"v3/runs/{r}" for r in list(PAPER.values()) + FOLLOWUP]
    text_logs = ["private/v3/rl_samples", "v4/judges", "pf/judges", "v4/logs", "pf/logs", "v3/logs", "pf/dpo_margins_pairs.csv"]
    copies = []
    for label, parts in (("states (all paper-relevant state files, incl. the older acl/probe states)", state_items),
                         ("final adapters of the 10 paper and 5 follow-up runs, with run.json, config.json, log.jsonl", final_adapters),
                         ("full run folders of the same 15 runs (adds step-100 adapters and optimizer state)", full_runs),
                         ("judge raw outputs, Slurm logs, RL samples, DPO pair margins", text_logs)):
        b, n = size_of(parts)
        copies.append({"part": label, "bytes": b, "files": n, "paths": " ; ".join(parts)})
    with open(OUT / "inventory_shared_copy.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["part", "bytes", "files", "paths"]); w.writeheader(); w.writerows(copies)
    print(f"runs {len(runs)}, slurm logs {len(logs)}, reply files {len(rows)}, folders {len(frows)} -> {OUT}")


if __name__ == "__main__":
    main()
