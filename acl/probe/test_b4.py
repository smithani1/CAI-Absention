"""Synthetic tests for batch 4 analysis code. Run: $ACL_PY acl/probe/test_b4.py"""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import b3_utils as b3, b4_utils as b4, clean_direction as cd4, note_contributions as nc
from b3_utils import pu, si


class FakeP:
    def __init__(self, n=60):
        self.items = np.array([f"BM{i:04d}" for i in range(2 * n)]); self.g = np.r_[np.zeros(n, int), np.ones(n, int)]; self.group = np.where(self.g == 1, "low", "high")
        self.half = np.where(np.arange(2 * n) % 2 == 0, "A", "B"); self.folds = si.strat_problem_folds(self.items, self.group, 5, 0); self.W = pu.bootstrap_counts(self.items, 300, 0)


def test_note_contributions():
    P, rng, d = FakeP(), np.random.default_rng(1), 64
    u = np.zeros(d); u[0] = 1; base = rng.standard_normal((120, d)) * 3
    e = lambda: rng.standard_normal((120, d)) * .5  # noqa: E731
    H = {"N0": base + e(), "K-": base + e(), "K+": base + e() + 2 * P.g[:, None] * u, "Kn": base + e()}
    r = {k: nc.one(H[k] - H["N0"], P.g, P.folds, P.W, 200)[0] for k in nc.NOTES}
    assert nc.reading(r)[0] == "key side" and r["K+"]["auroc"] > .9, r["K+"]["auroc"]
    H["K-"] = H["K-"] - 2 * P.g[:, None] * u; r = {k: nc.one(H[k] - H["N0"], P.g, P.folds, P.W, 200)[0] for k in nc.NOTES}
    assert nc.reading(r)[0] == "no-key note contributes"
    print("note_contributions ok")


def test_shift_sign_and_reading():
    P, rng, d = FakeP(), np.random.default_rng(2), 32
    rows, meta = [], None
    for i, g in zip(P.items, P.g):
        for s in (("W", "R") if g == 0 else ("Uk",)):
            for k in (0, 1):
                rows.append({"item_id": i, "state": s, "key": k, "half": P.half[list(P.items).index(i)]})
    m = cd4.meta_of(P, rows); n = len(rows); u = np.zeros(d); u[0] = 1
    D = rng.standard_normal((120, d)) * .3 + (P.g[:, None] * 2 - 1) * u
    X0 = rng.standard_normal((n, d)) * .3; X = {"P0": X0}
    for p in cd4.NEW:
        X[p] = X0 + rng.standard_normal((n, d)) * .1 + (-2 * u if p in cd4.PARA else 0)
    r, _ = cd4.shift_layer(X, X0, D, m, "t", D, n_boot=300, n_null=200)
    assert r["C1_reading"]["reading"] == "WITHHOLD-SPECIFIC" and r["C1"]["all"]["raw"] < 0 and r["C1"]["all"]["gap_units"] < -.8, r["C1"]
    for p in cd4.PARA:
        X[p] = X0 + rng.standard_normal((n, d)) * .1
    r, _ = cd4.shift_layer(X, X0, D, m, "t", D, n_boot=300, n_null=200); assert r["C1_reading"]["reading"] != "WITHHOLD-SPECIFIC"
    print("shift ok")


if __name__ == "__main__":
    test_note_contributions(); test_shift_sign_and_reading()
