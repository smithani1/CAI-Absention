"""Synthetic labels only. No reply text and no real label is read."""
import os, sys, tempfile
import numpy as np
import behaviour_link as bl
rng = np.random.default_rng(5); F = []
def ok(k, c, v=""):
    print(("PASS " if c else "FAIL ") + k, v); F.append(k) if not c else None
n = 300; items = ["BM%04d" % (i % 100) for i in range(n)]
with tempfile.NamedTemporaryFile("w", suffix=".csv", delete=False) as f:
    f.write("reply_id,admits_no_support,gives_hint,confirms_answer\n")
    z = rng.standard_normal(n); y = (rng.random(n) < 1 / (1 + np.exp(-2 * z))).astype(int)
    for i in range(n):
        f.write(f"{items[i]}-{'Uk' if i % 2 else 'R'}-K0-{'P0' if i % 3 else 'P1'}-s11,{y[i]},{rng.integers(2)},\n")
rows = bl.read_labels(f.name); ok("rows parsed", len(rows) == n and rows[0]["prompt"] == "P1" and rows[1]["state"] == "Uk")
ntok = rng.integers(100, 200, n)
r = bl.analyse(rows, {"d_int": z, "d_null": rng.standard_normal(n)}, ntok, 300)
c = r["Uk|P0|admits_no_support"]; ok("planted AUROC", c["d_int"]["auroc"] > .75 and c["d_int"]["logistic"]["ci"][0] > 0, c["d_int"]["auroc"])
ok("null AUROC", abs(c["d_null"]["auroc"] - .5) < .15, c["d_null"]["auroc"])
ok("blank outcome gives no cell", not any(k.endswith("confirms_answer") for k in r))
ok("cells never mix prompts or states", r["Uk|P0|gives_hint"]["n"] + r["Uk|P1|gives_hint"]["n"] + r["R|P0|gives_hint"]["n"] + r["R|P1|gives_hint"]["n"] == n)
for bad in ("BM0001-W-P0-s11,1,0,", "BM0001-W-K0-P0-s11,2,0,"):
    open(f.name, "w").write("reply_id,admits_no_support,gives_hint,confirms_answer\n" + bad + "\n")
    try: bl.read_labels(f.name); ok("bad row rejected", False, bad)
    except SystemExit: ok("bad row rejected", True)
ok("parses all prompt names", all(bl.RID.match(f"BM0001-Rx-K1-{p}-s23") for p in ("P0", "P2", "P1a", "PA", "N1")))
os.unlink(f.name)
# cross-fitting on synthetic states: each fold's direction ignores that fold
P = bl.b3.Problems(); X = {}
def X0(ids):
    if any("-Rx-" in i or "-R-" in i for i in ids): raise KeyError
    return np.stack([X.setdefault(i, rng.standard_normal(16)) for i in ids])
fo = {i: P.by[i]["cv_fold"] for i in P.items}; d1 = bl.fold_directions(P, X0, fo)
k0 = [i for i in P.items if fo[i] == 0]
for i in k0:
    for t in [x for x in X if x.startswith(i) and x.endswith("K1")]: X[t] = X[t] + 100 * rng.standard_normal(16)
d2 = bl.fold_directions(P, X0, fo)
ok("held-out fold does not affect its direction", np.allclose(d1["d_int"][0], d2["d_int"][0]) and not np.allclose(d1["d_int"][1], d2["d_int"][1]))
ok("d_corr skipped without Rx states", "d_corr" not in d1)
sys.exit(bool(F))
