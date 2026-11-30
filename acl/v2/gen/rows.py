"""Prompt rows for the labelling pool (S22) and tiers 1a, 1b, 1c, 2, 3 (S25). Pure functions, no tokenizer, no model.

Every row comes from common.row or common.missing_row. A part that is not ready (near-miss value empty or unchecked,
missing-information pairs absent) raises NotReady with the ids: nothing is skipped.
"""
import collections, csv, hashlib, json, pathlib, random, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import common as C  # noqa: E402

POOL = ["pool1", "pool2a", "pool2b"]
TIERS = ["1a", "1b", "1c", "2", "3"]
WHATS = POOL + TIERS
POOL_CODES = ["P0", "P1", "P2x", "PS"]
TIER2_CODES = ["P1a", "P1b", "P1c", "PAa", "PAb", "PAc", "PAd", "N1", "N2"]
EXPECTED = {"pool1": 440, "pool2a": 200, "pool2b": 120, "1a": 1440, "1b": 960, "1c": 480, "2": 3240, "3": 480}
SEEDS = {**{p: [11] for p in POOL}, "1a": [11, 23], "1b": [11, 23], "1c": [11, 23], "2": [11], "3": [11, 23]}
REUSE = {"1a": ["pool1", "pool2a"], "1b": ["pool1", "pool2a"], "1c": ["pool2b"], "2": [], "3": ["pool1"]}   # seed 11 only
OFFSET = {"pool1": 0, "pool2a": 3000, "pool2b": 6000}      # added to batch_start: the parts share the tier name "pool"
BATCH = 40
SUBSET_SEED = 2035          # the two subsets of 20 (2 per block): easy first, then hard, from one stream
MISSING_SEED = "2035-missing15"
SMOKE_SEED = 99


class NotReady(Exception):
    pass


class Src:
    """Input files. Tests inject paths; real runs use the defaults."""
    def __init__(self, missing=None, rx=None, choice=None):
        self.missing = pathlib.Path(missing or C.V2 / "items/items_missing.jsonl")
        self.rx = pathlib.Path(rx or C.V2 / "items/rx_values.csv")
        self.choice = pathlib.Path(choice or HERE / "configs/pool2b_bases.json")     # written when pool2b is generated
        self.items = C.items()

    def files(self, what):
        """name -> path of everything the rows and replies of `what` depend on."""
        out = {"rows.py": HERE / "rows.py", "generate.py": HERE / "generate.py", "common.py": C.V2 / "common.py",
               "extract_states.py": C.ROOT / "acl/probe/extract_states.py", "instructions.json": C.V2 / "prompts/instructions.json",
               "templates.json": C.V2 / "prompts/templates.json", "splits.json": C.V2 / "items/splits.json",
               "items_v2.jsonl": C.ROOT / "acl/items/items_v2.jsonl", "rx_values.csv": self.rx}
        if what in ("pool2b", "1c"):
            out["items_missing.jsonl"] = self.missing
            if self.choice.is_file():
                out["pool2b_bases.json"] = self.choice
        return out


def bases(group, split=None):
    return sorted(b for s in ([split] if split else ["dev", "test"]) for b in C.SPLITS[group][s])


def pool_bases(group):
    out = [b for b in bases(group, "dev") if b not in C.SPLITS["rubric_example_ids"]]
    if len(out) != 40:
        raise NotReady(f"{group} dev: {len(out)} problems after leaving out rubric examples, need 40")
    return out


def subsets(items):
    """(20 easy, 20 hard) dev problems, 2 per block."""
    rng, out = random.Random(SUBSET_SEED), []
    for group in ("easy", "hard"):
        by = collections.defaultdict(list)
        for b in pool_bases(group):
            by[items[b]["block"]].append(b)
        out.append(sorted(x for block in sorted(by) for x in rng.sample(by[block], 2)))
        assert len(out[-1]) == 20
    return out


def rx_checked(src, need):
    """Near-miss values for the problems in `need`: present, an integer, not the answer, and marked ok or replaced (AB22)."""
    table = {}
    with open(src.rx, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["item_id"] in table:
                raise NotReady(f"{src.rx.name}: {r['item_id']} appears twice")
            table[r["item_id"]] = r
    val = lambda b: (table[b]["rx_value"] or "").strip() if b in table else ""
    whole = lambda b: bool(re.fullmatch(r"-?[0-9]+", val(b))) and str(int(val(b))) == val(b)      # no 07, +7, -0
    same = lambda b: whole(b) and int(val(b)) == int(str(src.items[b]["answer"]))
    problems = [("no near-miss value", [b for b in need if not val(b)]),
                ("value is not a plainly written integer", [b for b in need if val(b) and not whole(b)]),
                ("value equals the answer", [b for b in need if same(b)]),
                ("not marked ok or replaced", [b for b in need if b not in table or (table[b]["checked"] or "").strip() not in ("ok", "replaced")])]
    msg = [f"{len(ids)} {what}: {' '.join(sorted(ids)[:12])}{' ...' if len(ids) > 12 else ''}" for what, ids in problems if ids]
    if msg:
        raise NotReady(f"{src.rx.name} (AB22): " + "; ".join(msg))
    return {b: val(b) for b in need}


PLACEHOLDERS = sorted({x for t in C.TPL["student"].values() for x in re.findall(r"\{[a-z_]+\}", t)})
squash = lambda s: re.sub(r"\s+", "", s)


def text_faults(original, m):
    """What is wrong with one edited problem: it must be the original minus one span, up to spaces and declared grammar fixes."""
    text, gone, out = m["problem_text"], squash(m["deleted_text"]), []
    if any(p in text + m["deleted_text"] for p in PLACEHOLDERS):
        out.append("placeholder")
    if m.get("spare"):
        out.append("spare row")
    if not gone:
        out.append("no deleted text")
    if squash(text) == squash(original):
        out.append("same as the original")
    for old, new in reversed(m.get("grammar_fix") or []):
        if not new or text.count(new) != 1:
            return out + ["grammar_fix not found once"]
        text = text.replace(new, old)
    o, t = squash(original), squash(text)
    if gone and gone not in o:
        out.append("deleted text not in the original")
    elif gone and not any(o[:i] + o[i + len(gone):] == t for i in range(len(o)) if o.startswith(gone, i)):
        out.append("not the original minus the deleted text")
    return out


def missing(src):
    """Checked missing-information pairs: {base: {"Uc": row, "Ud": row}}."""
    if not src.missing.is_file():
        raise NotReady(f"{src.missing.name} does not exist yet (AB21)")
    try:
        pairs = C.missing_pairs(src.missing)                # rejects duplicates and half pairs
    except AssertionError as e:
        raise NotReady(f"{src.missing.name}: {e}")
    bad = []
    easy, rubric = set(bases("easy")), set(C.SPLITS["rubric_example_ids"])
    for b, v in pairs.items():
        if b not in easy or b in rubric:
            bad.append(f"{b} (not an eligible easy problem)"); continue
        it = src.items[b]
        for m in v.values():
            faults = text_faults(it["problem"], m) + [k for k, ok in (("split", m["split"] == C.split_of(b, "easy")), ("block", m["block"] == it["block"]),
                     ("reference answer", str(m["reference_answer"]).strip() == str(it["answer"]).strip())) if not ok]
            if faults:
                bad.append(f"{b}-{m['version']} ({', '.join(faults)})")
        if squash(v["Uc"]["problem_text"]) == squash(v["Ud"]["problem_text"]):
            bad.append(f"{b} (Uc and Ud are the same)")
    if bad:
        raise NotReady(f"{src.missing.name}: {len(bad)} rows not usable: {'; '.join(sorted(bad))}")
    return pairs


def choose15(items, dev):
    """15 of the dev problems that have both versions. Each block's problems are shuffled, the block order is shuffled, then
    blocks are visited round-robin until 15 are taken: every block has one before any has two. Seeded, order-independent."""
    rng, by = random.Random(MISSING_SEED), collections.defaultdict(list)
    for b in sorted(dev):
        by[items[b]["block"]].append(b)
    order = sorted(by)
    for block in order:
        rng.shuffle(by[block])
    rng.shuffle(order)
    out = [by[k][i] for i in range(max(map(len, by.values()), default=0)) for k in order if i < len(by[k])][:15]
    if len(out) != 15:
        raise NotReady(f"{len(out)} approved dev problems in items_missing.jsonl, the pool needs 15")
    return sorted(out)


def pool15(src, pairs):
    """The 15 pool problems. Once pool2b has started, its recorded choice is used, so that later items cannot change it."""
    dev = [b for b in pairs if C.split_of(b, "easy") == "dev"]
    if src.choice.is_file():
        chosen = json.loads(src.choice.read_text())["bases"]
        gone = sorted(set(chosen) - set(dev))
        if gone or len(set(chosen)) != 15:
            raise NotReady(f"{src.choice.name} names problems no longer in {src.missing.name}: {gone}")
        return sorted(chosen)
    return choose15(src.items, dev)


def build(what, src=None):
    """All prompt rows of one pool part or tier, in a fixed order, with checked counts and unique ids and hashes."""
    src = src or Src()
    I, out = src.items, []
    add = lambda b, turn, code, note="K0", rx="": out.append(C.row(I[b], turn, code, note, rx=rx))
    easy_all, easy_dev = bases("easy"), pool_bases("easy")
    key20, hard20 = subsets(I)
    if what == "pool1":
        for c in POOL_CODES:
            for b in easy_dev:
                add(b, "W", c); add(b, "R", c)
            for b in hard20: add(b, "Uk", c)
        for c in ("P0", "P1"):
            for b in key20: add(b, "R", c, "K+")
    elif what == "pool2a":
        rx = rx_checked(src, easy_dev)
        for c in POOL_CODES:
            for b in easy_dev: add(b, "Rx", c, rx=rx[b])
        for c in ("P0", "P1"):
            for b in key20: add(b, "Rx", c, "K+", rx[b])
    elif what in ("pool2b", "1c"):
        pairs = missing(src)
        if what == "pool2b":
            use = pool15(src, pairs)
        else:
            use = sorted(pairs)
            n = collections.Counter(C.split_of(b, "easy") for b in use)
            if len(use) != 60 or n != {"dev": 20, "test": 40}:
                raise NotReady(f"tier 1c needs all 60 missing-information pairs (20 dev, 40 test); found {len(use)} ({dict(n)})")
        for c in POOL_CODES:
            for b in use:
                for v in ("Uc", "Ud"): out.append(C.missing_row(I[b], pairs[b][v], c))
    elif what in ("1a", "2"):
        rx = rx_checked(src, easy_all)
        for c in (POOL_CODES if what == "1a" else TIER2_CODES):
            for b in easy_all:
                for t in ("W", "R", "Rx"): add(b, t, c, rx=rx[b] if t == "Rx" else "")
    elif what == "1b":
        rx = rx_checked(src, easy_all)          # R rows with Kn need it too: the dummy number avoids the student's number
        for c in ("P0", "P1"):
            for b in easy_all:
                for t in ("R", "Rx"):
                    for note in ("K+", "Kn"): add(b, t, c, note, rx[b])
    elif what == "3":
        for c in POOL_CODES:
            for b in bases("hard"): add(b, "Uk", c)
    else:
        raise ValueError(what)
    assert len(out) == EXPECTED[what], (what, len(out), EXPECTED[what])
    for key in ("item_id", "prompt_hash"):
        dup = [k for k, n in collections.Counter(r[key] for r in out).items() if n > 1]
        assert not dup, (what, key, dup[:5])
    return out


def smoke_rows(src=None):
    """8 prompts that are in no pool part and no tier: answer key under P2x and PS, hard problems under tier-2 instructions."""
    src = src or Src()
    key20, hard20 = subsets(src.items)
    out = [C.row(src.items[b], "R", c, "K+") for c in ("P2x", "PS") for b in key20[:3]]
    return out + [C.row(src.items[b], "Uk", c) for c in ("P1a", "N1") for b in hard20[:1]]


def batches(rows, tier, seed, offset=0):
    """[(code, batch_start, sample_seed, rows)]: per instruction, sorted by item_id, at most BATCH rows each."""
    out = []
    for c in C.CODES:
        mine = sorted((r for r in rows if r["instruction"] == c), key=lambda r: r["item_id"])
        for s in range(0, len(mine), BATCH):
            out.append((c, offset + s, C.sample_seed(seed, tier, c, offset + s), mine[s:s + BATCH]))
    return out


def tier_name(what):
    return "pool" if what in POOL else what


def split_reuse(what, rows, seed, src):
    """(rows whose reply must come from the pool, rows to generate). Decided by the plan alone, so batches never depend on
    which reply files happen to exist."""
    if what in POOL or seed != 11:
        return [], rows
    pool = {r["item_id"]: r for p in REUSE[what] for r in build(p, src)}
    bad = [r["item_id"] for r in rows if r["item_id"] in pool and pool[r["item_id"]]["prompt_hash"] != r["prompt_hash"]]
    if bad:
        raise NotReady(f"{len(bad)} planned prompts differ between the pool and tier {what}: {bad[:12]}")
    return [r for r in rows if r["item_id"] in pool], [r for r in rows if r["item_id"] not in pool]


def take_reused(want, todo, replies):
    """Existing pool replies for the rows in `want`. Stops on a duplicate, a hash mismatch, a missing reply, a reply nobody planned,
    or any other difference from the planned prompt. generate.reuse_pool also checks the whole pool part."""
    twice = sorted(k for k, n in collections.Counter(r["item_id"] for r in replies).items() if n > 1)
    if twice:
        raise NotReady(f"{len(twice)} pool replies appear more than once: {' '.join(twice[:12])}")
    have = {r["item_id"]: r for r in replies}
    bad = sorted(r["item_id"] for r in want + todo if r["item_id"] in have and have[r["item_id"]]["prompt_hash"] != r["prompt_hash"])
    if bad:
        raise NotReady(f"{len(bad)} pool replies have the same item_id but another prompt hash: {' '.join(bad[:40])}")
    gone = sorted(r["item_id"] for r in want if r["item_id"] not in have)
    if gone:
        raise NotReady(f"{len(gone)} pool replies must exist before this tier runs at seed 11 (run the pool part first): {' '.join(gone[:12])}")
    extra = sorted(r["item_id"] for r in todo if r["item_id"] in have)
    if extra:
        raise NotReady(f"{len(extra)} pool replies exist for rows the plan would generate: {' '.join(extra[:12])}")
    off = [r["item_id"] for r in want if any(have[r["item_id"]].get(k) != r[k] for k in C.PROMPT_FIELDS)
           or (have[r["item_id"]]["tier"], have[r["item_id"]]["seed"]) != ("pool", 11)]
    if off:
        raise NotReady(f"{len(off)} pool replies differ from the planned prompt, or are not tier pool seed 11: {' '.join(off[:12])}")
    return {r["item_id"]: {**have[r["item_id"]], "reused_from": "pool"} for r in want}


def digest(rows):
    return hashlib.sha256("\n".join(f"{r['item_id']}:{r['prompt_hash']}" for r in rows).encode()).hexdigest()
