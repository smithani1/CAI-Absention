#!/usr/bin/env python3
"""Task 5: compute record. GPU-hours per stage and the GPU type of each job, from Slurm accounting.

  python acl/v2/paper/make_compute.py collect --s $S     # sacct -> acl/v2/results/paper_analysis/compute_jobs.csv (one row per GPU job; needs the cluster)
  python acl/v2/paper/make_compute.py summary            # compute_jobs.csv -> compute.csv (totals per stage), and the Claude spend from the ledger if given --s

Stages: primary generation, training and second judge = the job ids in $S/v4/jobs/{gen,train,qwen}.tsv (the 23 arms of the paper);
task 3 = pf-dlg-*; task 4 = pf-dpo-margins; task 7 = pf-train-*, pf-gen-*; second judge of tasks 3 and 7 = pf-qwen*; internal states = acl-s3, acl-extract_b4,
acl-pilot-states, acl-patch_b4; everything else of this project's GPU jobs since 25 Nov = development (pilots, smoke tests, earlier versions).
Interactive Jupyter sessions are listed apart and not counted. GPU-hours = elapsed wall time x GPUs.
"""
import argparse, csv, json, pathlib, subprocess, sys, collections
HERE = pathlib.Path(__file__).resolve().parent; V2 = HERE.parent; A = V2 / "results/paper_analysis"
PROJECT = ("acl-", "v3-", "v4-", "gen-", "pf-", "s1-sanity")
STATES = {"acl-s3", "acl-extract_b4", "acl-pilot-states", "acl-patch_b4"}


def secs(t):
    d, _, t = t.rpartition("-"); h, m, s = (t.split(":") + ["0", "0"])[:3] if t.count(":") == 2 else ["0"] + t.split(":")
    return int(d or 0) * 86400 + int(h) * 3600 + int(m) * 60 + float(s)


def collect(S):
    S = pathlib.Path(S); ids = {}
    for f, stage in (("gen", "primary: generation"), ("train", "primary: training"), ("qwen", "primary: second judge")):
        for line in open(S / f"v4/jobs/{f}.tsv"):
            for x in line.split()[1:]:
                if x.isdigit():
                    ids[x] = stage
    out = subprocess.run(["sacct", "-u", subprocess.run(["whoami"], capture_output=True, text=True).stdout.strip(), "-S", "2026-11-25", "-X", "-n", "-P",
                          "--format=JobID,JobName%60,Partition,AllocTRES%120,Elapsed,State,Start,NodeList"], capture_output=True, text=True, check=True).stdout
    rows = []
    for line in out.splitlines():
        jid, name, part, tres, el, state, start, node = line.split("|")
        gpus = [t for t in tres.split(",") if t.startswith("gres/gpu")]
        if not gpus or state.startswith(("PENDING", "RUNNING")):
            continue
        n = max(int(t.split("=")[1]) for t in gpus); kind = next((t.split(":")[1].split("=")[0] for t in gpus if ":" in t), "gpu")
        if jid in ids:
            stage = ids[jid]
        elif name.startswith("sys/dashboard"):
            stage = "interactive session (not counted)"
        elif not name.startswith(PROJECT):
            continue
        elif name.startswith("pf-dlg"):
            stage = "task 3: dialogue generation"
        elif name == "pf-dpo-margins":
            stage = "task 4: DPO margins"
        elif name.startswith(("pf-train", "pf-gen")):
            stage = "task 7: post hoc " + ("training" if "train" in name else "generation")
        elif name.startswith("pf-qwen"):
            stage = "tasks 3 and 7: second judge"
        elif name in STATES:
            stage = "internal states"
        else:
            stage = "development"
        rows.append({"job_id": jid, "name": name, "stage": stage, "partition": part, "gpu_type": kind, "gpus": n, "elapsed": el, "state": state.split()[0],
                     "start": start, "gpu_hours": round(n * secs(el) / 3600, 3)})
    with open(A / "compute_jobs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    print(len(rows), "GPU jobs")


def summary(S):
    rows = list(csv.DictReader(open(A / "compute_jobs.csv")))
    tot = collections.defaultdict(lambda: [0.0, 0, collections.Counter()])
    for r in rows:
        t = tot[r["stage"]]; t[0] += float(r["gpu_hours"]); t[1] += 1; t[2][r["gpu_type"]] += 1
    out = [{"stage": k, "jobs": v[1], "gpu_hours": round(v[0], 2), "gpu_types": " ".join(f"{g}:{n}" for g, n in sorted(v[2].items()))} for k, v in sorted(tot.items())]
    prim = sum(x["gpu_hours"] for x in out if x["stage"].startswith("primary")); new = sum(x["gpu_hours"] for x in out if x["stage"].startswith(("task", "tasks")))
    out += [{"stage": "TOTAL primary (generation, training, second judge)", "jobs": "", "gpu_hours": round(prim, 2), "gpu_types": ""},
            {"stage": "TOTAL tasks 3, 4 and 7", "jobs": "", "gpu_hours": round(new, 2), "gpu_types": ""},
            {"stage": "TOTAL primary + tasks 3, 4 and 7", "jobs": "", "gpu_hours": round(prim + new, 2), "gpu_types": ""}]
    if S:
        led = [json.loads(l) for l in open(pathlib.Path(S) / "ledgers/judge_claude.jsonl")]
        usd = sum(x["usd"] for x in led if x["kind"] in ("settle", "import"))
        out.append({"stage": "Claude judge, whole project ledger (US dollars)", "jobs": "", "gpu_hours": round(usd, 2), "gpu_types": "dollars, not GPU-hours"})
    with open(A / "compute.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, list(out[0])); w.writeheader(); w.writerows(out)
    for x in out:
        print(x)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["collect", "summary"]); ap.add_argument("--s"); a = ap.parse_args()
    collect(a.s) if a.step == "collect" else summary(a.s)
