# file: bigmath_rerun.py   (AB2)
# Reruns all five trials at a larger token cap for every problem that had at least one
# cut-off trial or no "Final answer:" line in the milestone screen. Same prompt, seeds and
# decoding as bigmath_screen.py; only max_new_tokens changes. Resumable. Never edits the input.
#   python bigmath_rerun.py <milestone_screen.jsonl> [max_new_tokens]
import sys
from common import *

SRC = sys.argv[1] if len(sys.argv) > 1 else "archive/bigmath/bigmath_screen.jsonl"
CAP = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
SEEDS = [201, 202, 203, 204, 205]
DST = OUT + "/bigmath_rerun_%d.jsonl" % CAP


def main():
    rows = read_jsonl(SRC)
    todo = [r for r in rows if any(t["truncated"] or not t["has_final_line"] for t in r["trials"])]
    print("source %s: %d problems, %d to rerun (low %d, high %d), cap %d"
          % (SRC, len(rows), len(todo), sum(r["group"] == "low" for r in todo),
             sum(r["group"] == "high" for r in todo), CAP), flush=True)
    os.makedirs(OUT, exist_ok=True)
    done = {r["bigmath_row"] for r in read_jsonl(DST)} if os.path.exists(DST) else set()
    tok, model, cfg = load_model()
    cfg.update(max_new_tokens=CAP, seeds=SEEDS, source=SRC, n_rerun=len(todo))
    json.dump(cfg, open(OUT + "/run_config_bigmath_rerun_%d.json" % CAP, "w"), indent=1)
    for k, c in enumerate(todo):
        if c["bigmath_row"] in done:
            continue
        prompt = render(tok, None, SOLVE + c["problem"])
        trials = []
        for s in SEEDS:
            g = generate(tok, model, prompt, s, CAP, mock_answer=(c["gold"] if c["group"] == "high" else "-999"))
            g["seed"], g["correct"] = s, is_correct(g["text"], c["gold"])
            g["has_final_line"] = parse_final(g["text"]) is not None
            trials.append(g)
        row = {key: c[key] for key in ("bigmath_row", "group", "source", "domain", "dataset_rate", "problem", "gold")}
        row.update(max_new_tokens=CAP, n_correct_512=c["n_correct"],
                   n_correct=sum(t["correct"] for t in trials), trials=trials)
        write_jsonl(DST, [row], mode="a")
        print("%3d/%d  %-4s  512: %d/5  %d: %d/5  cut off now: %d"
              % (k + 1, len(todo), c["group"], c["n_correct"], CAP, row["n_correct"],
                 sum(t["truncated"] for t in trials)), flush=True)


if __name__ == "__main__":
    main()
