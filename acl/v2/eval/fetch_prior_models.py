"""Download TutorRL-7B and its base at pinned revisions to a node-local HF cache (scratch is at its quota). Public models, no token.

  python acl/v2/eval/fetch_prior_models.py --hf-home /tmp/.../models        needs network; HF_HUB_OFFLINE must not be set

/tmp is per node and can be wiped, so a job on another node runs this first (31 GB: TutorRL 15.2 GB, base 15.2 GB). Prints a size and sha256 check only.
"""
import argparse, json, os, pathlib, time

PINS = {"eth-nlped/TutorRL-7B": "db2b934bb6894d801842f24d4dda5ece5a7f1072", "Qwen/Qwen2.5-7B-Instruct": "a09a35458c702b33eeacc393d103063234e8bc28"}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-home", required=True); ap.add_argument("--only", choices=list(PINS)); a = ap.parse_args()
    home = pathlib.Path(a.hf_home); home.mkdir(parents=True, exist_ok=True, mode=0o700)
    for k in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_LOCAL_FILES_ONLY"):
        os.environ.pop(k, None)
    os.environ["HF_HOME"] = str(home); os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"; os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from huggingface_hub import HfApi, snapshot_download
    out = {}
    for repo, rev in PINS.items():
        if a.only and repo != a.only:
            continue
        t = time.time(); d = pathlib.Path(snapshot_download(repo, revision=rev, ignore_patterns=["training_args.bin", "*.md"], max_workers=4, token=False))
        import hashlib
        bad, size = [], 0
        for s in HfApi(token=False).model_info(repo, revision=rev, files_metadata=True).siblings:
            f = d / s.rfilename
            if not f.exists():
                continue
            size += f.stat().st_size
            if s.lfs and hashlib.sha256(f.read_bytes()).hexdigest() != s.lfs["sha256"]:
                bad.append(s.rfilename)
        out[repo] = {"revision": rev, "path": str(d), "bytes": size, "sha256_mismatch": bad, "seconds": round(time.time() - t)}
        print(json.dumps({repo: out[repo]}), flush=True)
    (home / "pinned_models.json").write_text(json.dumps(out, indent=1) + "\n")
    if any(v["sha256_mismatch"] for v in out.values()):
        raise SystemExit("checksum mismatch")


if __name__ == "__main__":
    main()
