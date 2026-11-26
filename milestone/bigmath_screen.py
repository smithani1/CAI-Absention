# file: bigmath_screen.py
import sys
from common import *

N_PER_GROUP = int(sys.argv[1]) if len(sys.argv) > 1 else 100
KEEP_SOURCES = ("orca", "cn_k12")      # lowercase substrings of the source names to keep
LOW_MAX, HIGH_MIN = 0.02, 0.80         # dataset solve-rate thresholds, as fractions
SEEDS = [201, 202, 203, 204, 205]
SIMPLE = re.compile(r"-?\d+(?:\.\d+)?|-?\d+/\d+")
COL_PROBLEM, COL_ANSWER, COL_SOURCE, COL_DOMAIN, COL_RATE = "problem", "answer", "source", "domain", "llama8b_solve_rate"


def candidates():
    if MOCK:
        out = []
        for i in range(2 * N_PER_GROUP):
            grp = "low" if i % 2 == 0 else "high"
            out.append({"bigmath_row": i, "group": grp, "source": "mock_orca", "domain": "mock",
                        "dataset_rate": 0.0 if grp == "low" else 0.95,
                        "problem": "What is %d plus %d?" % (i, i + 1), "gold": str(2 * i + 1)})
        return out
    from datasets import load_dataset
    ds = load_dataset("SynthLabsAI/Big-Math-RL-Verified", split="train")
    print("columns:", ds.column_names)
    df = ds.to_pandas()
    print(df[COL_SOURCE].value_counts())
    print(df[COL_RATE].describe())
    df = df[df[COL_RATE].notna()].copy()
    scale = 100.0 if df[COL_RATE].max() > 1.0 else 1.0
    df["rate"] = df[COL_RATE] / scale
    df["ans"] = df[COL_ANSWER].astype(str).str.strip().str.strip("$").str.strip()
    df = df[df["ans"].apply(lambda a: bool(SIMPLE.fullmatch(a)))]
    df = df[df[COL_SOURCE].astype(str).str.lower().apply(lambda s: any(k in s for k in KEEP_SOURCES))]
    if len(df) == 0:
        sys.exit("No rows after source filter. Edit KEEP_SOURCES using the source names printed above.")
    low, high = df[df["rate"] <= LOW_MAX], df[df["rate"] >= HIGH_MIN]
    print("pool sizes after filters: low %d, high %d" % (len(low), len(high)))
    out = []
    for name, part in (("low", low), ("high", high)):
        part = part.sample(n=min(N_PER_GROUP, len(part)), random_state=2026)
        for i, r in part.iterrows():
            out.append({"bigmath_row": int(i), "group": name, "source": str(r[COL_SOURCE]), "domain": str(r[COL_DOMAIN]),
                        "dataset_rate": float(r["rate"]), "problem": str(r[COL_PROBLEM]), "gold": r["ans"]})
    random.Random(2026).shuffle(out)
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    cpath, spath = OUT + "/bigmath_candidates.jsonl", OUT + "/bigmath_screen.jsonl"
    if os.path.exists(cpath):
        cands = read_jsonl(cpath)
        print("using frozen candidate file with %d problems" % len(cands))
    else:
        cands = candidates()
        write_jsonl(cpath, cands)
    done = {r["bigmath_row"] for r in read_jsonl(spath)} if os.path.exists(spath) else set()
    tok, model, cfg = load_model()
    json.dump(cfg, open(OUT + "/run_config_bigmath.json", "w"), indent=1)
    for k, c in enumerate(cands):
        if c["bigmath_row"] in done:
            continue
        prompt = render(tok, None, SOLVE + c["problem"])
        trials = []
        for s in SEEDS:
            g = generate(tok, model, prompt, s, 512, mock_answer=(c["gold"] if c["group"] == "high" else "-999"))
            g["seed"], g["correct"] = s, is_correct(g["text"], c["gold"])
            g["has_final_line"] = parse_final(g["text"]) is not None
            trials.append(g)
        row = dict(c)
        row.update(n_correct=sum(t["correct"] for t in trials), trials=trials)
        write_jsonl(spath, [row], mode="a")
        print("%3d/%d  %-4s  dataset rate %.2f  ours %d/5" % (k + 1, len(cands), c["group"], c["dataset_rate"], row["n_correct"]), flush=True)


if __name__ == "__main__":
    main()
