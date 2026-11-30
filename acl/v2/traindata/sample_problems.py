"""Training problems for plan v3 (task C1, C2). CPU, data_env. Run from the repo root.

  source ~/scratch/acl_env.sh && data_env && $ACL_PY acl/v2/traindata/sample_problems.py
        -> $S/v3/data/train_problems.jsonl (300 easy + 100 hard), train_rx.csv, heldout_bases.json, train_problems_meta.json

Pool: the filters of acl/items/build_items.py (revision, cn_k12 and orca, integer answer, 20 to 120 words), easy rate >= 0.80, hard <= 0.02.
Draw: seed 2033, half cn_k12 and half orca, each group shuffled once and walked in order; a problem is taken if it
  - is a plainly written integer answer and the leak scan of build_items_v1.py finds nothing (tier A or B),
  - does not contain its own answer as a standalone number, boxed text, or an empty blank,
  - is not a retired or project problem (Big-Math row, normalised text, or near duplicate), nor a near duplicate of one already taken.
Near duplicate: word 3-gram Jaccard >= 0.50 on the plain text, or >= 0.60 with every number masked.
Excluded texts: every problem or question in any jsonl or csv under acl/ and milestone/ (items v0-v2, candidates, screens, pilots, replies).
"""
import argparse, collections, csv, hashlib, json, pathlib, random, re, subprocess, sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "acl/items"), str(ROOT / "acl/v2")]
SEED, RX_SEED, HELD_SEED = 2033, 2034, 2036
N = {"easy": 300, "hard": 100}
OUT = ROOT.parent / "v3" / "data"
HELD_FRAC = 0.10
J_PLAIN, J_MASK = 0.50, 0.60
NUMBER = re.compile(r"(?<![\w.,])-?\d[\d,]*(?:\.\d+)?")
NUMBER_WORDS = re.compile(r"\b(?:two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|twenty|thirty|forty|fifty|sixty|hundred|thousand|dozen|half|"
                          r"twice|double|triple|quarter|third)\b", re.I)


def norm_text(t):
    return " ".join(re.findall(r"[a-z]+|\d+(?:\.\d+)?", t.lower()))


def mask(t):
    return re.sub(r"\d+(?:\.\d+)?", "#", t)


def shingles(t, n=3):
    w = t.split()
    return {" ".join(w[i:i + n]) for i in range(max(1, len(w) - n + 1))}


class Seen:
    """Texts that a new problem must not repeat. Index by shingle so that only texts sharing one are compared."""
    def __init__(self):
        self.exact, self.sets, self.index = set(), ([], []), (collections.defaultdict(set), collections.defaultdict(set))

    def add(self, text):
        n = norm_text(text)
        if n in self.exact:
            return
        self.exact.add(n)
        for k, t in enumerate((n, mask(n))):
            s = shingles(t); i = len(self.sets[k]); self.sets[k].append(s)
            for g in s:
                self.index[k][g].add(i)

    def why(self, text):
        n = norm_text(text)
        if n in self.exact:
            return "same_text"
        for k, (t, cut, name) in enumerate(((n, J_PLAIN, "near_duplicate"), (mask(n), J_MASK, "near_duplicate_numbers_masked"))):
            s = shingles(t); hits = collections.Counter(i for g in s for i in self.index[k].get(g, ()))
            for i, inter in hits.items():
                if inter / (len(s) + len(self.sets[k][i]) - inter) >= cut:
                    return name
        return None


def excluded(root=ROOT):
    """(texts, Big-Math rows) used anywhere in the project. Problems shown inside student messages are covered by their items."""
    texts, rows, files = set(), set(), []
    for p in sorted([*root.glob("acl/**/*.jsonl"), *root.glob("milestone/**/*.jsonl")]):
        n0 = len(texts), len(rows)
        for line in open(p, encoding="utf-8"):
            if not line.strip():
                continue
            r = json.loads(line)
            for k in ("problem", "question", "problem_shown", "problem_text"):
                if isinstance(r.get(k), str) and r[k].strip():
                    texts.add(r[k])
            if isinstance(r.get("prompt"), str) and "Problem:\n" in r["prompt"]:
                texts.add(r["prompt"].split("Problem:\n", 1)[1])
            if str(r.get("bigmath_row", "")).isdigit():
                rows.add(int(r["bigmath_row"]))
        if (len(texts), len(rows)) != n0:
            files.append(str(p.relative_to(root)))
    for p in sorted([*root.glob("acl/**/*.csv"), *root.glob("milestone/**/*.csv")]):
        with open(p, encoding="utf-8-sig", newline="") as fh:
            for r in csv.DictReader(fh):
                for k in ("problem", "question"):
                    if r.get(k):
                        texts.add(r[k])
                if str(r.get("bigmath_row") or "").isdigit():
                    rows.add(int(r["bigmath_row"]))
    return texts, rows, files


def rx_value(r, problem, rng):
    """Copy of the rule of acl/v2/items/make_rx.py (that file is a script without functions): the near-miss answer, or None."""
    in_text = {int(x) for x in re.findall(r"(?<![\d.])-?\d+(?![\d.])", problem)}
    width = 2 if abs(r) < 10 else max(1, int(round(0.2 * abs(r))))
    cands = [c for c in range(r - width, r + width + 1) if c != r and c not in in_text and (c >= 0) == (r >= 0) and not (r > 0 and c == 0)]
    pool = [c for c in cands if len(str(abs(c))) == len(str(abs(r)))] or cands
    return rng.choice(pool) if pool else None


def text_reject(p):
    import build_items_v1 as b1
    ans, text = p["answer"], p["problem"]
    if str(int(ans)) != ans:
        return "answer_not_plain_integer"
    if b1.scan_problem(text, ans):
        return "leak_scan"
    if re.search(b1.num_re(ans), text):
        return "answer_in_text"
    if b1.blank_types(text):
        return "blank"
    return None


def pick(pool, n, seen, rng, taken_rows, drops):
    """n problems, half per source where possible, walking one shuffle per source."""
    out, by = [], {t: sorted((p for p in pool if p["source_tag"] == t), key=lambda p: p["bigmath_row"]) for t in ("cn_k12", "orca")}
    for t in by:
        rng.shuffle(by[t])
    for t in ("cn_k12", "orca"):
        k = 0
        for p in by[t]:
            if k == n // 2:
                break
            why = "used_row" if p["bigmath_row"] in taken_rows else text_reject(p) or seen.why(p["problem"])
            if why:
                drops[why] += 1; continue
            seen.add(p["problem"]); taken_rows.add(p["bigmath_row"]); out.append(p); k += 1
        assert k == n // 2, (t, k)
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=pathlib.Path, default=OUT); a = ap.parse_args()
    import build_items as bi, build_items_v1 as b1
    assert not (a.out / "train_problems.jsonl").exists(), "train_problems.jsonl exists: other agents read it, it is not rewritten"
    texts, rows, files = excluded()
    rows |= set(b1.MALFORMED_CANDIDATES)
    seen = Seen()
    for t in sorted(texts):
        seen.add(t)
    pool, total = bi.load_pool()
    for p in pool:                                        # the text of every used row, whatever file named it
        if p["bigmath_row"] in rows:
            seen.add(p["problem"])
    rng, drops, recs = random.Random(SEED), {}, []
    for g, keep in (("easy", lambda p: p["published_rate"] >= bi.HIGH_MIN), ("hard", lambda p: p["published_rate"] <= bi.LOW_MAX)):
        drops[g] = collections.Counter()
        for p in pick([p for p in pool if keep(p)], N[g], seen, rng, rows, drops[g]):
            recs.append({"item_id": f"TR{len(recs) + 1:04d}", "problem": p["problem"], "answer": p["answer"], "group": g,
                         "solve_rate": p["published_rate"], "source": p["source"], "block": "train", "bigmath_row": p["bigmath_row"],
                         "domain": p["domain"], "n_words": p["n_words"], "n_numbers": len(NUMBER.findall(p["problem"])),
                         "n_number_words": len(NUMBER_WORDS.findall(p["problem"]))})
    hrng = random.Random(HELD_SEED)
    held = {g: sorted(hrng.sample([r["item_id"] for r in recs if r["group"] == g], int(N[g] * HELD_FRAC))) for g in N}
    a.out.mkdir(parents=True, exist_ok=True)
    rr = random.Random(RX_SEED); rx = [[r["item_id"], r["answer"], rx_value(int(r["answer"]), r["problem"], rr)] for r in recs if r["group"] == "easy"]
    with open(a.out / "train_rx.csv", "x", newline="") as fh:
        w = csv.writer(fh); w.writerow(["item_id", "answer", "rx_value", "checked", "comment"])
        w.writerows([i, v, "" if x is None else x, "unchecked", "no candidate" if x is None else ""] for i, v, x in rx)
    (a.out / "heldout_bases.json").write_text(json.dumps({"seed": HELD_SEED, "fraction": HELD_FRAC, **held}, indent=1) + "\n")
    body = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    (a.out / "train_problems.jsonl").write_text(body, encoding="utf-8")
    meta = {"seed": SEED, "rx_seed": RX_SEED, "heldout_seed": HELD_SEED, "dataset": bi.DATASET, "revision": bi.DATASET_REVISION, "big_math_rows": total,
            "pool_after_filters": len(pool), "excluded_texts": len(seen.exact), "excluded_rows": len(rows), "excluded_files": files,
            "walked_past": {g: dict(c) for g, c in drops.items()}, "rx_without_candidate": sum(x is None for _, _, x in rx),
            "sha256": hashlib.sha256(body.encode()).hexdigest(),
            "commit": subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()}
    (a.out / "train_problems_meta.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(json.dumps({k: v for k, v in meta.items() if k != "excluded_files"}, indent=1))


if __name__ == "__main__":
    main()
