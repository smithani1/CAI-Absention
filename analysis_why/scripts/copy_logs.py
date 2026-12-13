"""Copy the small text logs of Part A into analysis_why/logs/, with key-like strings replaced by [REMOVED].

Run from the repository root (after inventory_runs.py, which lists the Slurm logs):
    python analysis_why/scripts/copy_logs.py [--root ~/scratch/Abstention]

Copies (each file must be under 20 MB, or it is skipped and listed):
    Slurm output of the paper's runs  -> analysis_why/logs/slurm/<folder>/<name>.txt   (".txt" is added to every name; see below)
    per-step training logs            -> analysis_why/logs/train_steps/<run>.log.jsonl  (v3/runs/<run>/log.jsonl, paper, follow-up and sweep runs)
    judge meta files                  -> analysis_why/logs/judge_meta/<name>.meta.json  (v4/judges, pf/judges)
Left out: plan v6 logs (v6/logs, not in the paper) and the 8 *.log files outside it (blocked by .gitignore).
Why ".txt": the repository .gitignore has "slurm-*.out"; the copies keep the original name with ".txt" added so the folder can be committed.
Writes analysis_why/data/logs_manifest.csv (source, copy, bytes, sha256 of the source, number of strings replaced).
"""
import argparse, csv, hashlib, os, pathlib, re

REPO = pathlib.Path(__file__).resolve().parents[2]
DEST = REPO / "analysis_why/logs"
LIMIT = 20_000_000
PATTERNS = [r"sk-ant-[A-Za-z0-9_-]{10,}", r"\bsk-[A-Za-z0-9]{20,}", r"\bhf_[A-Za-z0-9]{20,}", r"\bghp_[A-Za-z0-9]{20,}", r"github_pat_[A-Za-z0-9_]{20,}",
            r"\bAKIA[0-9A-Z]{16}\b", r"Bearer\s+[A-Za-z0-9._-]{20,}",
            r"(?i)((?:api[_-]?key|access[_-]?token|auth[_-]?token|secret|password|passwd)[\"']?\s*[:=]\s*[\"']?)([A-Za-z0-9._/+-]{12,})"]


def redact(text):
    n = 0
    for p in PATTERNS:
        if p.startswith("(?i)(("):
            text, k = re.subn(p, lambda m: m.group(1) + "[REMOVED]", text)
        else:
            text, k = re.subn(p, "[REMOVED]", text)
        n += k
    return text, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ACL_S", "~/scratch/Abstention"))
    a = ap.parse_args()
    S = pathlib.Path(a.root).expanduser()
    jobs = []
    with open(REPO / "analysis_why/data/inventory_slurm_logs.csv") as f:
        for r in csv.DictReader(f):
            src = S / r["path"]
            if r["path"].startswith("v6/") or src.suffix == ".log":
                continue
            sub = r["path"].split("/")[0] if not r["path"].startswith("archive/") else "archive_" + r["path"].split("/")[3]
            jobs.append((src, DEST / "slurm" / sub / (src.name + ".txt")))
    for log in sorted((S / "v3/runs").glob("*/log.jsonl")):
        jobs.append((log, DEST / "train_steps" / f"{log.parent.name}.log.jsonl"))
    for d in ("v4/judges", "pf/judges"):
        for m in sorted((S / d).glob("*.meta.json")):
            jobs.append((m, DEST / "judge_meta" / d.split("/")[0] / m.name))
    rows, total_red = [], 0
    for src, dst in jobs:
        size = src.stat().st_size
        row = {"source": str(src.relative_to(S)), "copy": str(dst.relative_to(REPO)), "bytes": size,
               "sha256_source": hashlib.sha256(src.read_bytes()).hexdigest(), "replaced": ""}
        if size >= LIMIT:
            row["copy"] = "SKIPPED: 20 MB or more"; rows.append(row); continue
        text, n = redact(src.read_text(errors="replace"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text)
        row["replaced"] = n; total_red += n; rows.append(row)
    with open(REPO / "analysis_why/data/logs_manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"{sum(1 for r in rows if not str(r['copy']).startswith('SKIPPED'))} files copied, {sum(1 for r in rows if str(r['copy']).startswith('SKIPPED'))} skipped, "
          f"{total_red} key-like strings replaced -> {DEST}")


if __name__ == "__main__":
    main()
