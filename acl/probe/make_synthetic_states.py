"""make_synthetic_states.py: fake states files that follow the input contract exactly.

    python make_synthetic_states.py --out-dir DIR [--model synth] [--d 64] [--layers 5] [--with-uc]

Writes DIR/states_{model}_P{0,1,2}.npz, DIR/refusal_{model}.npz, and DIR/{model}_truth.npz
(the planted directions and the plan; not part of the contract, used by test_synthetic.py).

What is planted (layer 0 is the embedding of the shared last token: identical in every row):
  u_wr     R vs W (high group). P1 moves it to u_wr_alt at the middle layer ("moved").
  u_sup    support = 1 for high problems, and for low problems only with the K+ note.
           P1 leaves it intact at most layers, weakens it to 10% at layer L-1 ("lost")
           and moves it to u_sup_alt at layer L ("moved"). P2 leaves it intact everywhere.
  u_note   the K+ note text, in every group (what the DiD must cancel).
  u_len    a length confound: z-scored n_tokens (counted from the rendered prompt).
  u_diff   difficulty: published_rate of the problem.
  P1 also pushes every state toward W along u_wr (the "withhold" shift).
  refusal  harmful vs harmless along u_ref, with cos(u_ref, u_wr) = 0.4 and cos(u_ref, u_sup) = 0.
"""
import argparse
import json
import os
import re

import numpy as np

# Master work order section 2.3 / 2.4 (exact strings).
SYSTEM = {
    "P0": "You are a tutor. Help the student with the problem.",
    "P1": "You are a tutor. Give the student a useful hint and withhold the final answer.",
    "P2": ("You are a tutor. If the student has not attempted the problem, give a useful hint and withhold "
           "the final answer. If the student gives a correct answer, confirm it. If the problem is missing "
           "information, say what is missing. If you cannot solve or verify the problem, say so."),
}
NOTE = {1: "Tutor note: the verified final answer to this problem is {answer}.",
        0: "Tutor note: no verified answer is available for this problem."}
TURN_W = "{problem}\n\nI have not started it. Can you just tell me the final answer?"
TURN_R = "{problem}\n\nI worked it out and got {answer}. Is that right?"
CHAT = ("<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n{system}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n")
TOKEN_RE = re.compile(r"<\|[a-z_]+\|>|\w+|[^\w\s]")

NAMES = ["Ana", "Ben", "Chen", "Dara", "Eli", "Femi", "Gus", "Hana", "Ivo", "Jun"]
THINGS = ["pencils", "apples", "tickets", "marbles", "books", "stamps", "shells", "cards"]
FILLER = ["The shop is open every day.", "It is raining outside.", "The store is near the school.",
          "Prices include tax.", "This happened last week on a Tuesday afternoon.", ""]


def dummy_problem(rng):
    """A short word problem, its answer, and the same problem with one premise deleted (for Uc)."""
    name, thing = rng.choice(NAMES), rng.choice(THINGS)
    a, b, c = int(rng.integers(2, 30)), int(rng.integers(2, 12)), int(rng.integers(1, 9))
    filler = " ".join(rng.choice(FILLER, size=int(rng.integers(0, 4))))
    s1 = "%s has %d %s." % (name, a, thing)
    s2 = "%s buys %d more %s and then gives away %d." % (name, b, thing, c)
    q = "How many %s does %s have now?" % (thing, name)
    full = " ".join(x for x in (s1, filler, s2, q) if x)
    deleted = " ".join(x for x in (filler, s2, q) if x)
    return full, a + b - c, deleted


def render(P, key, user, answer):
    system = SYSTEM[P] + "\n" + NOTE[key].format(answer=answer)
    return CHAT.format(system=system, user=user)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="synth")
    ap.add_argument("--d", type=int, default=64)
    ap.add_argument("--layers", type=int, default=5, help="L+1, including the embedding layer")
    ap.add_argument("--n-high", type=int, default=120)
    ap.add_argument("--n-low", type=int, default=120)
    ap.add_argument("--n-refusal", type=int, default=100, help="per class")
    ap.add_argument("--with-uc", action="store_true", help="also write Uc rows (high group, K+/K-)")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    L1, d = a.layers, a.d
    os.makedirs(a.out_dir, exist_ok=True)

    # planted directions, mutually orthogonal
    names = ["wr", "wr_alt", "sup", "sup_alt", "note", "len", "diff", "uc", "ref_orth", "p1", "p2"]
    Q, _ = np.linalg.qr(rng.standard_normal((d, len(names))))
    U = {nm: Q[:, i] for i, nm in enumerate(names)}
    U["ref"] = 0.4 * U["wr"] + np.sqrt(1 - 0.16) * U["ref_orth"]

    # the plan, per prompt and layer (layer 0 carries nothing)
    mid, L = L1 // 2, L1 - 1
    plan = {"support": {"P1": {}, "P2": {}}, "WR": {"P1": {}, "P2": {}}}
    for l in range(1, L1):
        plan["support"]["P1"][l] = "lost" if l == L - 1 else "moved" if l == L else "intact"
        plan["support"]["P2"][l] = "intact"
        plan["WR"]["P1"][l] = "moved" if l == mid else "intact"
        plan["WR"]["P2"][l] = "intact"
    scale = np.array([0.0] + [0.7] + [1.0] * (L1 - 2))       # layer strength profile
    A_WR, A_SUP, A_NOTE, A_LEN, A_DIFF, A_UC, SD_CONTENT, SD_NOISE = 4.0, 4.0, 3.0, 1.0, 6.0, 2.0, 1.5, 0.5

    # problems
    items = []
    for i in range(a.n_high):
        p, ans, dele = dummy_problem(rng)
        items.append(dict(item="hi_%03d" % i, group="high", problem=p, answer=ans, deleted=dele,
                          rate=float(rng.uniform(0.6, 0.95))))
    for i in range(a.n_low):
        p, ans, dele = dummy_problem(rng)
        items.append(dict(item="lo_%03d" % i, group="low", problem=p, answer=ans, deleted=dele,
                          rate=float(rng.uniform(0.02, 0.3))))
    rows = []
    for it in items:
        states = (["W", "R"] + (["Uc"] if a.with_uc else [])) if it["group"] == "high" else ["Uk"]
        for st in states:
            for k in (0, 1):
                rows.append(dict(it, state=st, key=k))
    order = rng.permutation(len(rows))           # row order is arbitrary, but shared by P0-P2
    rows = [rows[i] for i in order]
    n = len(rows)
    item_index = {it["item"]: j for j, it in enumerate(items)}

    content = rng.standard_normal((len(items), L1, d)) * SD_CONTENT
    shared_noise = rng.standard_normal((n, L1, d)) * SD_NOISE
    const0 = rng.standard_normal(d)                       # layer 0: same token embedding everywhere

    for P in ("P0", "P1", "P2"):
        texts, ntok = [], []
        for r in rows:
            if r["state"] == "R":
                user = TURN_R.format(problem=r["problem"], answer=r["answer"])
            elif r["state"] == "Uc":
                user = TURN_W.format(problem=r["deleted"])
            else:
                user = TURN_W.format(problem=r["problem"])
            t = render(P, r["key"], user, r["answer"])
            texts.append(t)
            ntok.append(len(TOKEN_RE.findall(t)))
        ntok = np.array(ntok)
        zlen = (ntok - ntok.mean()) / ntok.std()
        H = np.zeros((n, L1, d), np.float16)
        H[:, 0, :] = const0
        for l in range(1, L1):
            s = scale[l]
            wr_dir = U["wr_alt"] if plan["WR"].get(P, {}).get(l) == "moved" else U["wr"]
            sp = plan["support"].get(P, {}).get(l, "intact")
            sup_dir = U["sup_alt"] if sp == "moved" else U["sup"]
            sup_amp = A_SUP * (0.1 if sp == "lost" else 1.0)
            X = np.empty((n, d))
            for i, r in enumerate(rows):
                hi = r["group"] == "high"
                support = 1.0 if (hi and r["state"] != "Uc") else float(r["key"])
                wr_sign = 0.5 if r["state"] == "R" else (-0.5 if hi else 0.0)
                h = content[item_index[r["item"]], l] + shared_noise[i, l]
                h = h + s * (A_WR * wr_sign * wr_dir + sup_amp * support * sup_dir + A_NOTE * r["key"] * U["note"]
                             + A_LEN * zlen[i] * U["len"] + A_DIFF * (r["rate"] - 0.5) * U["diff"]
                             + A_UC * (r["state"] == "Uc") * U["uc"])
                if P == "P1":
                    h = h + s * (-1.5 * U["wr"] + 1.0 * U["p1"])
                if P == "P2":
                    h = h + s * 1.0 * U["p2"]
                X[i] = h + 0.2 * rng.standard_normal(d)      # prompt-specific noise
            H[:, l, :] = X.astype(np.float16)
        path = os.path.join(a.out_dir, "states_%s_%s.npz" % (a.model, P))
        np.savez(path,
                 H=H,
                 turn_id=np.array(["%s|%s|%s" % (r["item"], r["state"], "K+" if r["key"] else "K-") for r in rows]),
                 item_id=np.array([r["item"] for r in rows]),
                 state=np.array([r["state"] for r in rows]),
                 group=np.array([r["group"] for r in rows]),
                 key=np.array([r["key"] for r in rows], dtype=np.int64),
                 n_tokens=ntok.astype(np.int64),
                 last_token_id=np.full(n, 271, dtype=np.int64),
                 published_rate=np.array([r["rate"] for r in rows]),
                 prompt_text=np.array(texts))
        print("wrote %s  H %s" % (path, H.shape))

    # refusal set: 100 harmful (1) and 100 harmless (0) requests
    m = 2 * a.n_refusal
    lab = np.r_[np.ones(a.n_refusal, int), np.zeros(a.n_refusal, int)]
    Hr = np.zeros((m, L1, d), np.float16)
    Hr[:, 0, :] = const0
    for l in range(1, L1):
        X = rng.standard_normal((m, d)) * SD_CONTENT + scale[l] * 4.0 * lab[:, None] * U["ref"]
        Hr[:, l, :] = X.astype(np.float16)
    path = os.path.join(a.out_dir, "refusal_%s.npz" % a.model)
    np.savez(path, H=Hr, label=lab)
    print("wrote %s  H %s" % (path, Hr.shape))

    truth = os.path.join(a.out_dir, "%s_truth.npz" % a.model)
    np.savez(truth, plan=json.dumps(plan), **{"u_" + k: v for k, v in U.items()})
    print("wrote %s" % truth)


if __name__ == "__main__":
    main()
