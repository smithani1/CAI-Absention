"""Part A inventory of saved hidden states, directions and vectors (CPU, read only).

Run from the repository root:
    python analysis_why/scripts/inventory_states.py [--root ~/scratch/Abstention]

Reads every .npz / .npy under the state folders listed in FOLDERS (headers only for big arrays; small id/label arrays are loaded),
and writes analysis_why/data/inventory_states.csv (one row per array) and analysis_why/data/inventory_state_files.csv
(one row per file: rows, turns, splits, codes, layers, read-outs). Nothing is written outside analysis_why/data/.
"""
import argparse, collections, csv, json, os, pathlib, zipfile

import numpy as np

REPO = pathlib.Path(__file__).resolve().parents[2]
OUT = REPO / "analysis_why/data"

# state-like folders under the scratch root; repeated copies of directions_llama_P0.npz in worktrees are listed separately
FOLDERS = ["states_v2_confirm", "states/v2_pilot", "states/v2_pilot/vectors", "states", "v3/vectors", "v6/states", "v6/states/results",
           "archive/worktrees_2026-12-05/leftovers/wt-v2-gen/acl/v2/steer/known_answer_out",
           "archive/worktrees_2026-12-05/leftovers/wt-S4-S6/acl/probe",
           "archive/worktrees_2026-12-05/leftovers/wt-merge-main/acl/probe/synth_run/states",
           "CAI-Absention/acl/probe/results", "CAI-Absention/milestone/out"]
SMALL = 2_000_000          # bytes: arrays below this size are loaded to describe their content
LABEL_KEYS = ("turn", "split", "code", "instruction", "note", "group", "tier", "arm_id")


def read_header(f):
    version = np.lib.format.read_magic(f)
    reader = np.lib.format.read_array_header_1_0 if version == (1, 0) else np.lib.format.read_array_header_2_0
    shape, fortran, dtype = reader(f)
    return shape, dtype


def header(zf, name):
    with zf.open(name) as f:
        return read_header(f)


def describe_npz(path):
    rows, file_info = [], {"file": str(path), "bytes": path.stat().st_size, "mtime": mtime(path)}
    with zipfile.ZipFile(path) as zf:
        names = [n[:-4] for n in zf.namelist() if n.endswith(".npy")]
        shapes = {}
        for n in names:
            shape, dtype = header(zf, n + ".npy")
            shapes[n] = shape
            rows.append({"file": str(path), "array": n, "shape": "x".join(map(str, shape)) or "scalar", "dtype": str(dtype)})
    z = np.load(path, allow_pickle=False)
    counts = {}
    for k in names:
        info = zipfile.ZipFile(path).getinfo(k + ".npy")
        if k in LABEL_KEYS and info.file_size < SMALL:
            counts[k] = dict(collections.Counter(z[k].tolist()))
    big = [k for k in names if len(shapes[k]) == 3]
    n_rows = {len(shapes[k]) and shapes[k][0] for k in names if len(shapes[k]) >= 1}
    file_info.update({"arrays": len(names), "rows": "|".join(map(str, sorted(n_rows))),
                      "state_arrays": "|".join(f"{k}{list(shapes[k])}" for k in big) or "|".join(f"{k}{list(shapes[k])}" for k in names if len(shapes[k]) == 2),
                      "label_counts": json.dumps(counts, sort_keys=True)})
    if "meta" in names:
        try:
            meta = json.loads(str(z["meta"]))
            keep = {k: meta[k] for k in ("tier", "code", "arm_id", "layer", "readout", "prompts", "seed", "mode", "lora", "reft") if k in meta}
            file_info["meta"] = json.dumps(keep)[:400]
        except Exception as e:                       # noqa: BLE001
            file_info["meta"] = f"unreadable: {e}"
    if "base_id" in names:
        file_info["n_problems"] = len(set(z["base_id"].tolist()))
    return rows, file_info


def describe_npy(path):
    with open(path, "rb") as f:
        shape, dtype = read_header(f)
    return ([{"file": str(path), "array": "(npy)", "shape": "x".join(map(str, shape)), "dtype": str(dtype)}],
            {"file": str(path), "bytes": path.stat().st_size, "mtime": mtime(path), "arrays": 1, "rows": shape[0] if shape else "",
             "state_arrays": f"(npy){list(shape)}"})


def mtime(p):
    import datetime
    return datetime.datetime.fromtimestamp(p.stat().st_mtime).strftime("%Y-%m-%d %H:%M")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.environ.get("ACL_S", "~/scratch/Abstention"))
    a = ap.parse_args()
    root = pathlib.Path(a.root).expanduser()
    arr_rows, file_rows = [], []
    for sub in FOLDERS:
        d = root / sub
        if not d.is_dir():
            file_rows.append({"file": str(d), "bytes": "", "mtime": "", "arrays": "", "rows": "", "state_arrays": "MISSING FOLDER"})
            continue
        for p in sorted(list(d.glob("*.npz")) + list(d.glob("*.npy"))):
            r, f = describe_npz(p) if p.suffix == ".npz" else describe_npy(p)
            f["file"] = str(p.relative_to(root)); [x.update(file=str(p.relative_to(root))) for x in r]
            arr_rows += r; file_rows.append(f)
    OUT.mkdir(parents=True, exist_ok=True)
    keys = ["file", "bytes", "mtime", "arrays", "rows", "n_problems", "state_arrays", "label_counts", "meta"]
    with open(OUT / "inventory_state_files.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore"); w.writeheader(); w.writerows(file_rows)
    with open(OUT / "inventory_states.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "array", "shape", "dtype"]); w.writeheader(); w.writerows(arr_rows)
    print(f"{len(file_rows)} files, {len(arr_rows)} arrays -> {OUT}/inventory_state_files.csv, inventory_states.csv")


if __name__ == "__main__":
    main()
