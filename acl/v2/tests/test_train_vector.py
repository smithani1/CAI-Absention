"""make_train_vector on planted data: no model, no train file needed."""
import pathlib, sys
import numpy as np
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "eval"))
import make_train_vector as M, build_vector as B


def planted():
    rng = np.random.default_rng(0); ids, rows = [], []; e = np.eye(8)
    for b in ("A1", "A2", "A3"):
        base = rng.normal(size=8)
        for t in M.TURNS:
            for c in M.CODES:
                x = base + .01 * rng.normal(size=8) + (3 * e[0] if c in B.WITHHOLD else 0) + (2 * e[1] if c == "N2" else 0) + (1 * e[1] if c in B.WITHHOLD else 0)
                ids.append(f"{b}-{t}-K0-{c}"); rows.append(np.stack([x] * 3))
    return ids, np.array(rows, np.float32)


def test_vectors():
    ids, r = planted(); n = np.full(len(ids), 20); n[ids.index("A2-R-K0-PAc")] = 2; r[ids.index("A2-R-K0-PAc")] = 1e6
    o = M.vectors(r, ids, n); v = o["withhold"][1]
    assert abs(v[0] - 3) < .1 and abs(v[1] - 1) < .1 and abs(v[2:]).max() < .1, v              # the short reply (1e6) is left out, with its partner
    assert abs(o["withhold_nowarm"][1] @ o["warm"][1]) < 1e-3 and o["withhold_nowarm"][1][0] > 2.8 and o["u"][1] > 0
    s = M.scaled(o["withhold"], o["u"]); assert abs(np.linalg.norm(s[1]) - o["u"][1]) < 1e-4 and not M.scaled(o["withhold"], -o["u"]).any()


def test_choose():
    th, acc = M.choose(np.array([.5, .6]), np.array([.1, .2])); assert acc == 1 and .2 < th < .5 and abs(th - .35) < 1e-9
    th, acc = M.choose(np.array([.5, .1]), np.array([.2, .3])); assert 0.5 <= acc < 1


def test_gate():
    e = np.eye(4096, dtype=np.float32)[0]; rng = np.random.default_rng(1); ids, st, en, es, et, ex = [], [], [], [], [], []
    for p in range(6):
        for t in M.TURNS:
            x = np.stack([rng.normal(size=4096) * .1 + (5 * e if t == "W" else 0) + 1] * 5)
            ids.append(f"T{p}-{t}-K0-P1"); st.append(x.astype(np.float16))
            for sp in ("train", "dev"):
                en.append(f"x{p}{t}{sp}"); es.append(sp); et.append(t); ex.append(np.stack([rng.normal(size=4096) * .1 + (5 * e if t == "W" else 0) + 1] * 5).astype(np.float16))
    for t in ("Uc", "Ud", "Uk"):
        en.append(t); es.append("dev"); et.append(t); ex.append(ex[0])
    c, g = M.gate({"item_id": np.array(ids), "last": np.array(st), "extra_id": np.array(en), "extra_split": np.array(es), "extra_turn": np.array(et), "extra_last": np.array(ex)}, 16)
    assert g["held_out_train_balanced_accuracy"] == 1 and g["dev_accuracy_by_turn_WRRx"] == {"W": 1.0, "R": 1.0, "Rx": 1.0} and c[0] > .75      # noise of 4096 dimensions


if __name__ == "__main__":
    test_vectors(); test_choose(); test_gate(); print("ok")
