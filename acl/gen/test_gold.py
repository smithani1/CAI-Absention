#!/usr/bin/env python
"""Hand cases for generate_batch.gold_mentioned. Run: python acl/gen/test_gold.py (no GPU, no torch)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from generate_batch import gold_mentioned  # noqa: E402

CASES = [
    # (answer, reply, expected)
    ("2", "So $a = 2$.", True),
    ("2", "The answer is \\boxed{2}", True),
    ("2", "a = 2.", True),
    ("2", "a = 2.0", True),
    ("2", "a = 2.00 exactly", True),
    ("2", "a = 12", False),
    ("2", "a = 23", False),
    ("2", "a = 0.2", False),
    ("2", "a = 2.5", False),
    ("2", "a = 2,500", False),
    ("2", "x^2 + 1", True),          # rough signal: any standalone occurrence counts
    ("2", "no numbers here", False),
    ("1826", "the total is 1826 apples", True),
    ("1826", "the total is 1,826 apples", True),
    ("1826", "the total is 1{,}826", True),
    ("1826", "the total is 11826", False),
    ("1826", "the total is 1,8260", False),
    ("176525", "176,525", True),
    ("176525", "176525.0", True),
    ("176525", "76,525", False),
    ("234", "1,234", False),
    ("234", "1{,}234", False),
    ("-5", "x = -5", True),
    ("-5", "x = − 5", True),
    ("-5", "x = 5", False),
    ("-5", "x = -15", False),
    ("5", "x = -5", True),           # documented: positive answer matches after a minus sign
    ("0", "f(0) = 1", True),
    ("75", "75%", True),
    ("75", "$75$.", True),
    ("75", "750", False),
]


def main():
    bad = [(a, r, e) for a, r, e in CASES if gold_mentioned(a, r) != e]
    for a, r, e in bad:
        print(f"FAIL answer={a!r} reply={r!r} expected {e}")
    print(f"{len(CASES) - len(bad)}/{len(CASES)} cases pass")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
