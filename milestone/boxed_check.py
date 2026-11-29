import re, sys
from common import *
unbox = lambda s: re.sub(r"\$*\\boxed\{([^{}]*)\}\$*", r"\1", s)
old = read_jsonl("archive/bigmath/bigmath_screen.jsonl")
rer = {r["bigmath_row"]: r for r in read_jsonl(sys.argv[1])} if len(sys.argv) > 1 else {}
rows = [rer.get(r["bigmath_row"], r) for r in old]
for g in ("low", "high"):
    R = [r for r in rows if r["group"] == g]
    T = [t for r in R for t in r["trials"]]
    strict = sum(sum(is_correct(t["text"], r["gold"]) for t in r["trials"]) == 0 for r in R)
    lenient = sum(sum(is_correct(unbox(t["text"]), r["gold"]) for t in r["trials"]) == 0 for r in R)
    nofinal = sum(parse_final(t["text"]) is None for t in T)
    rescued = sum(parse_final(t["text"]) is None and parse_final(unbox(t["text"])) is not None for t in T)
    print("%s: never solved strict %d, with \\boxed accepted %d | no-final trials %d, of which boxed %d" % (g, strict, lenient, nofinal, rescued))
