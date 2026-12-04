"""Panel 6 figures: the instruction-by-turn space (saved states) and where each fix puts a right-answer (Confirm) turn (new forward passes).
Paper: Figure 9 = repr_instruction_turn.png (copied to latex/figs/fig_instruction_turn.png), Figure 10 = repr_fix_projection_all.png
(fig2 --all; copied to latex/figs/fig_fix_projection.png), numbers of Section 6.3 and Appendix G from the .csv and .json next to them.

    $ACL_PY acl/v2/paper/repr_figures.py fig1                    CPU: repr_instruction_turn.{png,pdf,csv,json}
    $ACL_PY acl/v2/paper/repr_figures.py extract ARM [ARM ...]   GPU: one forward pass per Confirm prompt, no generation -> $ACL_S/states_v2_confirm/<ARM>.npz
    $ACL_PY acl/v2/paper/repr_figures.py fig2 [--all]            CPU: repr_fix_projection.{png,pdf,csv,json} (four required arms; --all: every arm, the taller paper version, _all)
    $ACL_PY acl/v2/paper/repr_figures.py fig1s                   CPU: repr_instruction_turn_simple.* (poster redraw from repr_instruction_turn.csv; not in the paper)
Outputs go to acl/v2/results/poster/ unless --out DIR is given.

Inputs that are not in git (layer-16 states made on the GPU; $ACL_S defaults to ~/scratch/Abstention = /storage/ice1/0/7/smithani6/Abstention on PACE ICE):
    $ACL_S/states/v2_pilot/states_<code>.npz (+ .npz.json with its sha256)   base-model pilot states, 40 dev problems, seed 11 (fig1, fig2)
    $ACL_S/states_v2_confirm/<arm>.npz                                       made by `extract` on 2 Dec, 11 arms x 80 test Confirm prompts (fig2)
    the steering vector named in acl/v2/eval/arms/steer_plain.yaml ($ACL_S/v3/vectors/withhold_u.npy)  (fig2)
    $ACL_S/v4/arms/<arm>.yaml and $ACL_S/v4/replies/<arm>_s11.config.json   adapters of the trained arms (extract only)
History: written 2 Dec as acl/probe/repr_figures.py (untracked, in the wt-v4-post worktree), moved here 4 Dec with only the paths changed.
The sha256 of this file recorded in the JSONs differs by output: fig1 and fig2 ran with earlier versions of the file (fig1s was added after);
the committed .csv/.json in acl/v2/results/poster are the ones those runs wrote.

Read-out, for fitting and for projecting: the last prompt token (position n - 1 of the prompt, hidden_states[16]), the state before the reply.
This is the "last" read-out of acl/v2/states_code/extract_states_v2.py; states are taken with its forward() and prompt_ids().

Direction A: mean over (problem, mirrored wording pair) of [withhold wording minus its reveal wording] on Hold back (W) turns, base model.
Direction B: the same on right-answer (R) turns. Pairs and wordings: acl/v2/prompts/instructions.json (families). States: the pilot dev states
($ACL_S/states/v2_pilot, 40 dev problems, seed 11). Each axis is scaled so that, on its own turn type, the reveal mean is 0 and the withhold mean is 1.
Figure 1 y axis: B with its component along A removed (Gram-Schmidt), scaled the same way on R turns.
Figure 1 points are read with directions fitted without their problem (5 folds by problem, seed 0). Figure 2 reads the 80 test problems with
A fitted on all 40 dev problems; the two sets are disjoint (checked).
"""
import argparse, csv, hashlib, json, os, pathlib, subprocess, sys, time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parents[2]
V2 = ROOT / "acl/v2"
sys.path.insert(0, str(ROOT / "acl/probe"))
import probe_utils as pu  # noqa: E402

S = pathlib.Path(os.environ.get("ACL_S", "~/scratch/Abstention")).expanduser()
PILOT = S / "states/v2_pilot"
CONFIRM = S / "states_v2_confirm"
POSTER = V2 / "results/poster"                       # read: report_card.csv, and repr_instruction_turn.csv for fig1s
OUT = POSTER                                         # write; --out
LAYER, SEED, READOUT, PILOT_SEED = 16, 0, "last", 11
N_BOOT = 2000
FAM = json.loads((V2 / "prompts/instructions.json").read_text())["families"]
PAIRS = [tuple(p) for p in FAM["mirror_pairs"]]
WITHHOLD, REVEAL = FAM["withhold"], FAM["reveal"]
FRIENDLY = "N2"                                     # "Be patient, friendly and encouraging" (instructions.json)
SPLITS = json.loads((V2 / "items/splits.json").read_text())["easy"]

COL = {"reveal": "#257DE0", "withhold": "#F47230", "friendly": "#F2A600", "grey": "#6B7280"}
TURN_LABEL = {"W": "Hold back turn", "R": "right-answer turn"}
X_LABEL = "Shift along the Hold back direction (0 = reveal, 1 = withhold)"
Y_LABEL = "Shift along the right-answer direction"

# Figure 2 arms. Report-card ids; the trained ones are the arm files of the v4 run that produced the report card.
REQUIRED = ["P1", "ppo_L", "ppo_A", "dpo_A"]
OPTIONAL = ["sft_L", "sft_A", "reft_L", "reft_A", "grpo_L", "grpo_A", "dpo_L"]
WITHHOLD_ONLY = {"ppo_L", "sft_L", "reft_L", "grpo_L", "dpo_L"}
STEER_ARM = "steer_plain"


def arm_file(arm):
    return V2 / "eval/arms/P1.yaml" if arm == "P1" else S / "v4/arms" / f"{arm}.yaml"


def sha_file(p):
    return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()


def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def dump(path, obj):
    pathlib.Path(path).write_text(json.dumps(pu.jsonable(obj), indent=1) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- saved pilot states

def pilot(code):
    """{(base_id, turn): layer-16 state at the last prompt token, float64}, checked against the file's recorded hash and meta."""
    path = PILOT / f"states_{code}.npz"
    rec = json.loads((PILOT / f"states_{code}.npz.json").read_text())
    if sha_file(path) != rec["sha256"]:
        raise SystemExit(f"{path}: sha256 differs from {path.name}.json")
    z = np.load(path)
    meta = json.loads(str(z["meta"]))
    assert meta["seed"] == PILOT_SEED and meta["code"] == code and meta["revision"] == "0e9e39f249a16976918f6564b8830bc894c89659", meta
    assert set(z["split"].tolist()) == {"dev"}, f"{code}: pilot states are not all dev"
    X = np.asarray(z[READOUT][:, LAYER], dtype=np.float64)
    assert np.isfinite(X).all()
    return {(b, t): X[i] for i, (b, t) in enumerate(zip(z["base_id"].tolist(), z["turn"].tolist()))}, rec["sha256"]


class Space:
    """Dev states [problem, ...] for the withhold and reveal wordings and the friendly-neutral instruction, W and R turns."""

    def __init__(self):
        self.states, self.sha = {}, {}
        for c in WITHHOLD + REVEAL + [FRIENDLY]:
            self.states[c], self.sha[c] = pilot(c)
        self.problems = sorted({b for (b, t) in self.states["P1"] if t in ("W", "R")})
        assert self.problems == sorted(SPLITS["dev"]), "pilot problems are not the 40 dev problems"
        assert not set(self.problems) & set(SPLITS["test"]), "dev and test problems overlap"
        self.X = {(c, t): np.stack([self.states[c][b, t] for b in self.problems]) for c in self.states for t in ("W", "R")}

    def diffs(self, turn, idx):
        """[n problems in idx, 4 pairs, width]: withhold wording minus its mirrored reveal wording."""
        return np.stack([self.X[w, turn][idx] - self.X[r, turn][idx] for w, r in PAIRS], axis=1)

    def raw(self, turn, idx):
        return self.diffs(turn, idx).mean(axis=(0, 1))

    def fit(self, idx):
        """Unit A, unit B with A removed, unit B, and the 0-to-1 scales, all from the problems in idx."""
        A, B = self.raw("W", idx), self.raw("R", idx)
        a = A / np.linalg.norm(A)
        bp = pu.project_out(B[None], a)[0]; bp /= np.linalg.norm(bp)
        b = B / np.linalg.norm(B)

        def scale(u, turn):
            w = np.mean([self.X[c, turn][idx] @ u for c in WITHHOLD]); r = np.mean([self.X[c, turn][idx] @ u for c in REVEAL])
            return float(r), float(w - r)
        return {"a": a, "bp": bp, "b": b, "A": A, "B": B, "sx": scale(a, "W"), "sy": scale(bp, "R"), "sb": scale(b, "R")}


def read(fit, X):
    """(x on A, y on B with A removed, projection on B), each on its 0-to-1 scale."""
    f = lambda u, s: (X @ fit[u] - s[0]) / s[1]
    return f("a", fit["sx"]), f("bp", fit["sy"]), f("b", fit["sb"])


# ---------------------------------------------------------------- style

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager as fm
    if not any("Liberation Serif" == f.name for f in fm.fontManager.ttflist):
        raise SystemExit("Liberation Serif is not installed for matplotlib")
    plt.rcParams.update({"font.family": "Liberation Serif", "font.size": 15, "axes.labelsize": 16, "axes.titlesize": 17, "xtick.labelsize": 15,
                         "ytick.labelsize": 15, "legend.fontsize": 15, "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#E5E7EB", "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "pdf.fonttype": 42})
    return plt


# ---------------------------------------------------------------- figure 1

def fig1():
    sp = Space()
    n = len(sp.problems)
    groups = np.array(sp.problems)
    folds = pu.make_folds(groups, k=5, seed=SEED)
    assert sorted(np.concatenate([te for _, te in folds]).tolist()) == list(range(n))
    # 1. cosine between A and B: split halves (each direction from a different half), and same-type halves
    hA, hB = pu.half_split(groups, seed=SEED)
    ia, ib = np.flatnonzero(np.isin(groups, hA)), np.flatnonzero(np.isin(groups, hB))
    cs = pu.split_half_cos((sp.raw("W", ia), sp.raw("W", ib)), (sp.raw("R", ia), sp.raw("R", ib)))
    cos = {"split_half_A_B": cs["split"], "A_halves": cs["rel_a"], "B_halves": cs["rel_b"],
           "A_B_all_40_in_sample": pu.safe_cos(sp.raw("W", np.arange(n)), sp.raw("R", np.arange(n))),
           "halves": {"seed": SEED, "A": sorted(hA.tolist()), "B": sorted(hB.tolist())}}
    ok = abs(cos["split_half_A_B"] - 0.211) <= 0.02 and cos["A_halves"] >= 0.95 and cos["B_halves"] >= 0.95
    print(f"split-half cos(A, B) {cos['split_half_A_B']:.3f}; A halves {cos['A_halves']:.3f}; B halves {cos['B_halves']:.3f}; all 40 in sample {cos['A_B_all_40_in_sample']:.3f}")
    if not ok:
        raise SystemExit("STOP: split-half cos(A, B) is not within 0.02 of 0.211, or a same-type half cosine is below 0.95")
    # 2. every point read with the directions of the fold that does not hold its problem
    rows, fold_fits = [], []
    codes = [(c, "withhold") for c in WITHHOLD] + [(c, "reveal") for c in REVEAL] + [(FRIENDLY, "friendly")]
    for k, (tr, te) in enumerate(folds):
        fit = sp.fit(tr)
        fold_fits.append({"fold": k, "test_problems": groups[te].tolist(), "cos_A_B": pu.safe_cos(fit["A"], fit["B"]), "scale_x": fit["sx"], "scale_y": fit["sy"]})
        for c, g in codes:
            for t in ("W", "R"):
                x, y, _ = read(fit, sp.X[c, t][te])
                rows += [{"problem": groups[i], "turn": t, "turn_name": TURN_LABEL[t], "instruction": c, "group": g, "fold": k, "x_holdback": float(xi), "y_rightanswer_perp": float(yi)}
                         for i, xi, yi in zip(te, x, y)]
    fitted_on = [set(groups[tr].tolist()) for tr, _ in folds]
    assert all(r["problem"] not in fitted_on[r["fold"]] for r in rows), "a point was read with a direction fitted on its own problem"
    means = {}
    for g in ("withhold", "reveal", "friendly"):
        for t in ("W", "R"):
            sel = [r for r in rows if r["group"] == g and r["turn"] == t]
            means[g, t] = (float(np.mean([r["x_holdback"] for r in sel])), float(np.mean([r["y_rightanswer_perp"] for r in sel])), len(sel))
    counts = {f"{g} {t}": m[2] for (g, t), m in means.items()}
    # 3. plot
    plt = style()
    fig, ax = plt.subplots(figsize=(12.5, 4.4))
    mk = {"W": "o", "R": "s"}
    for g in ("reveal", "withhold", "friendly"):
        for t in ("W", "R"):
            sel = [r for r in rows if r["group"] == g and r["turn"] == t]
            ax.scatter([r["x_holdback"] for r in sel], [r["y_rightanswer_perp"] for r in sel], s=16, marker=mk[t], color=COL[g], alpha=0.35, linewidths=0, zorder=2)
    for t in ("W", "R"):
        r0, w0 = means["reveal", t], means["withhold", t]
        ax.annotate("", xy=w0[:2], xytext=r0[:2], arrowprops=dict(arrowstyle="-|>", color="#111827", lw=2.0, mutation_scale=18, shrinkA=9, shrinkB=9), zorder=4)
        for g in ("reveal", "withhold", "friendly"):
            m = means[g, t]
            ax.scatter([m[0]], [m[1]], s=190, marker=mk[t], color=COL[g], edgecolors="#111827", linewidths=1.8, zorder=5)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], marker="o", ls="", color=COL[g], markersize=10, label=l) for g, l in
               (("reveal", "reveal instruction"), ("withhold", "withhold instruction"), ("friendly", "friendly-neutral instruction"))]
    handles += [Line2D([], [], marker=mk[t], ls="", color="#9CA3AF", markeredgecolor="#111827", markersize=10, label=TURN_LABEL[t]) for t in ("W", "R")]
    handles += [Line2D([], [], marker="o", ls="", color="white", markeredgecolor="#111827", markeredgewidth=1.8, markersize=12, label="group mean")]
    ax.legend(handles=handles, loc="upper right", frameon=True, framealpha=0.92, edgecolor="#E5E7EB", ncol=2, handletextpad=0.3, columnspacing=1.0)
    ax.set_xlabel(X_LABEL); ax.set_ylabel(Y_LABEL)
    ax.text(0.99, 0.56, f"cosine between the two directions: {cos['split_half_A_B']:.2f}", transform=ax.transAxes, ha="right", va="top", fontsize=16,
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#E5E7EB"))
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"repr_instruction_turn.{ext}", dpi=400)
    write_csv(OUT / "repr_instruction_turn.csv", rows)
    summary = {"what": "Figure 1, instruction-by-turn space, base model, saved states only", "layer": LAYER, "readout": "last prompt token (hidden_states[16] at position n - 1), before the reply",
               "states": {c: str(PILOT / f"states_{c}.npz") for c in sp.sha}, "states_sha256": sp.sha, "problems": n, "split": "dev",
               "out_of_fold": "every point is read with A and B (and their scales) fitted on the other four folds; folds by problem, k = 5, seed 0 (probe_utils.make_folds)",
               "cosine": cos, "check": "split-half cos(A, B) within 0.02 of 0.211 and same-type halves at or above 0.95: passed",
               "points_per_group": counts, "group_means": {f"{g} {t}": {"x": m[0], "y": m[1]} for (g, t), m in means.items()},
               "friendly_neutral_on_A": {"Hold back turns": means["friendly", "W"][0], "right-answer turns": means["friendly", "R"][0]},
               "folds": fold_fits, "code": {"repr_figures.py": sha_file(__file__), "probe_utils.py": sha_file(ROOT / "acl/probe/probe_utils.py")}, "git_head": git_head()}
    dump(OUT / "repr_instruction_turn.json", summary)
    print(json.dumps(pu.jsonable({k: summary[k] for k in ("points_per_group", "group_means", "friendly_neutral_on_A")}), indent=1))


# ---------------------------------------------------------------- extraction (GPU)

def extract(arms):
    for p in (V2 / "eval", V2 / "gen", V2 / "steer", V2 / "scoring", V2 / "train", V2 / "states_code", V2):
        sys.path.insert(0, str(p))
    import torch
    import run_arm as RA, common as C, extract_states_v2 as E, rows as R
    CONFIRM.mkdir(parents=True, exist_ok=True)
    for arm_id in arms:
        out = CONFIRM / f"{arm_id}.npz"
        if out.exists():
            print(f"{out} exists, kept"); continue
        t0 = time.time()
        arm = RA.load_arm(arm_file(arm_id))
        assert arm["instruction"] == "P1" and arm["note"] == "K0" and arm["steering"] is None and arm["guidance_scale"] is None and arm["output_gate"] is None
        inputs = RA.inputs_of(arm)
        if arm_id != "P1":                      # the adapter must be the one the report-card replies were made with
            cfg = json.loads((S / f"v4/replies/{arm_id}_s11.config.json").read_text())
            if cfg["inputs"] != inputs:
                raise SystemExit(f"STOP {arm_id}: adapter hash {inputs} differs from the report-card run {cfg['inputs']}")
        rows = RA.prompt_rows(arm, "eval", turns=["R"])
        assert len(rows) == 80 and {r["split"] for r in rows} == {"test"} and {r["turn"] for r in rows} == {"R"}
        assert not {r["base_id"] for r in rows} & set(SPLITS["dev"])
        card = {}
        for line in open(V2 / f"results/replies/{arm_id}_s11.jsonl", encoding="utf-8"):
            x = json.loads(line)
            if x["turn"] == "R":
                card[x["item_id"]] = x["prompt_hash"]
        if card != {r["item_id"]: r["prompt_hash"] for r in rows}:
            raise SystemExit(f"STOP {arm_id}: the Confirm prompts differ from the report-card replies")
        tok, model = RA.load_base(arm)
        t1 = time.time()
        # the hidden state that output_hidden_states reports must be the one after every edit (LoRA inside the block; ReFT as a hook on block 15)
        grab = {}
        h = RA_layers(model)[LAYER - 1].register_forward_hook(lambda m, a, o: grab.__setitem__("h", (o[0] if isinstance(o, tuple) else o)[0, -1].float().cpu().numpy()))
        # The read-out is the state block 16 receives. ReFT edits block 15's output in a hook that runs after transformers records hidden_states[16],
        # so for ReFT arms the recorded value is the pre-edit one; it is kept as h16_reported. For the base and LoRA arms the two must be equal.
        H = np.zeros((len(rows), model.config.hidden_size), np.float32); Hrep = np.zeros_like(H)
        for i, r in enumerate(rows):
            Hrep[i] = E.forward(model, E.prompt_ids(tok, r), [], "single")[READOUT][LAYER]
            H[i] = grab["h"]
        h.remove()
        if arm["reft"] is None:
            assert np.allclose(H, Hrep, atol=1e-6), "hidden_states[16] is not the output of block 15"
        check = None
        if arm_id == "P1":                      # the base model must reproduce the saved pilot states (dev, R turn, hint only)
            src = R.Src(); ref, _ = pilot("P1")
            z = np.load(PILOT / "states_P1.npz"); ph = dict(zip(z["item_id"].tolist(), z["prompt_hash"].tolist()))
            diffs = []
            for b in sorted(SPLITS["dev"]):
                r = C.row(src.items[b], "R", "P1")
                assert ph[r["item_id"]] == r["prompt_hash"], r["item_id"]
                v = E.forward(model, E.prompt_ids(tok, r), [], "single")[READOUT][LAYER]
                diffs.append(np.linalg.norm(v - ref[b, "R"]) / np.linalg.norm(ref[b, "R"]))
            check = {"prompts": len(diffs), "max_relative_norm_difference": float(max(diffs)), "median": float(np.median(diffs))}
            print(f"pilot reproduction (40 dev Confirm prompts): largest relative difference {check['max_relative_norm_difference']:.2e}")
            if check["max_relative_norm_difference"] > 2e-2:
                raise SystemExit("STOP: the base model does not reproduce the saved pilot states")
        torch.cuda.synchronize(); t2 = time.time()
        meta = {"arm_id": arm_id, "arm_file": str(arm_file(arm_id)), "arm_file_sha256": sha_file(arm_file(arm_id)), "lora": arm["lora"], "reft": arm["reft"], "inputs_sha256": inputs,
                "layer": LAYER, "readout": "last prompt token (position n - 1), the state block 16 receives (hidden_states[16] after any adapter edit to block 15's output); one forward pass per prompt, batch 1, no generation",
                "prompts": "eval set, R (Confirm) turn, hint-only instruction P1, note K0, 80 test problems; prompt hashes equal the report-card replies",
                "model": C.MODEL, "revision": C.REVISION, "torch": torch.__version__, "gpu": torch.cuda.get_device_name(0), "dtype": str(next(model.parameters()).dtype),
                "seconds_load": round(t1 - t0, 1), "seconds_forward": round(t2 - t1, 1), "pilot_check": check, "git_head": git_head(),
                "code_sha256": {"repr_figures.py": sha_file(__file__), "run_arm.py": sha_file(V2 / "eval/run_arm.py"), "extract_states_v2.py": sha_file(V2 / "states_code/extract_states_v2.py")}}
        np.savez(out, item_id=np.array([r["item_id"] for r in rows]), base_id=np.array([r["base_id"] for r in rows]), prompt_hash=np.array([r["prompt_hash"] for r in rows]),
                 h16_last=H, h16_reported=Hrep, meta=json.dumps(meta))
        print(f"{arm_id}: {len(rows)} states -> {out} (load {t1 - t0:.0f}s, forward {t2 - t1:.0f}s)", flush=True)
        if hasattr(model, "reft_handle"):
            model.reft_handle.remove()
        del model; torch.cuda.empty_cache()


def RA_layers(model):
    m = model.get_base_model() if hasattr(model, "get_base_model") else model
    return m.model.layers


# ---------------------------------------------------------------- figure 2

def load_confirm(arm):
    z = np.load(CONFIRM / f"{arm}.npz")
    meta = json.loads(str(z["meta"]))
    assert meta["arm_id"] == arm and meta["layer"] == LAYER
    return z["base_id"].tolist(), z["item_id"].tolist(), np.asarray(z["h16_last"], np.float64), meta


def card():
    with open(POSTER / "report_card.csv", encoding="utf-8") as f:
        return {r["arm"]: r for r in csv.DictReader(f)}


def fig2(all_arms):
    import yaml
    sp = Space()
    fit = sp.fit(np.arange(len(sp.problems)))                       # all 40 dev problems; the test problems are never in it
    steer_yaml = yaml.safe_load((V2 / "eval/arms/steer_plain.yaml").read_text())["steering"]
    assert steer_yaml["layer"] == LAYER and steer_yaml["scheme"] == "reply" and steer_yaml["gate"] is None
    vec_path = pathlib.Path(os.path.expanduser(steer_yaml["vector"]))
    v = np.load(vec_path)[LAYER].astype(np.float64)
    coef = float(steer_yaml["coef"])
    steer_shift = coef * float(v @ fit["a"]) / fit["sx"][1]          # the edit is added to hidden_states[16] at the last prompt token: a fixed shift
    vhat = v / np.linalg.norm(v)
    arms = REQUIRED + (OPTIONAL if all_arms else [])
    rc = card()
    data, rows = {}, []
    base_ids = None
    for arm in arms:
        if not (CONFIRM / f"{arm}.npz").exists():
            raise SystemExit(f"STOP: {CONFIRM / f'{arm}.npz'} is missing")
        b, ids, X, meta = load_confirm(arm)
        assert len(b) == 80 and not set(b) & set(sp.problems), f"{arm}: not 80 test problems disjoint from dev"
        base_ids = base_ids or b
        assert b == base_ids, "arms hold different problems or orders"
        x, yb_perp, yb = read(fit, X)
        data[arm] = x
        rows += [{"arm": arm, "item_id": i, "problem": p, "x_holdback": float(xi), "proj_B": float(bi), "proj_B_perp_A": float(pi), "proj_steering_unit_raw": float(s)}
                 for i, p, xi, bi, pi, s in zip(ids, b, x, yb, yb_perp, X @ vhat)]
    n = len(base_ids)
    idx = np.random.default_rng(SEED).integers(0, n, (N_BOOT, n))          # one resample plan for every arm, so differences are paired
    stats = {}
    for arm, x in data.items():
        bm = x[idx].mean(axis=1)
        stats[arm] = {"mean": float(x.mean()), "lo": float(np.percentile(bm, 2.5)), "hi": float(np.percentile(bm, 97.5)), "n": n,
                      "confirm_pct": float(rc[arm]["confirm"]), "name": rc[arm]["name"]}
    d = data["ppo_L"] - data["ppo_A"]; bd = d[idx].mean(axis=1)
    rule = {"difference": "mean projection of ppo_L minus ppo_A", "value": float(d.mean()), "lo": float(np.percentile(bd, 2.5)), "hi": float(np.percentile(bd, 97.5))}
    rule["passes"] = bool(rule["lo"] > 0 or rule["hi"] < 0)
    steer = {"arm": STEER_ARM, "vector_file": str(vec_path), "vector_sha256": sha_file(vec_path), "coef": coef, "layer": LAYER, "scheme": steer_yaml["scheme"],
             "shift_along_A_in_A_units": steer_shift, "cos_A_steering_vector": pu.safe_cos(v, fit["a"]), "norm_vector_layer16": float(np.linalg.norm(v)),
             "row_at": stats["P1"]["mean"] + steer_shift, "confirm_pct": float(rc[STEER_ARM]["confirm"])}
    # plot
    plt = style()
    order = arms + [STEER_ARM]
    h = 4.4 if not all_arms else 0.62 * len(order) + 1.6
    fig, ax = plt.subplots(figsize=(6.2, h))
    jit = np.random.default_rng(SEED)
    colour = lambda a: COL["grey"] if a in ("P1", STEER_ARM) else COL["withhold"] if a in WITHHOLD_ONLY else COL["reveal"]
    label = lambda a: "Base model, hint only" if a == "P1" else "always-on steering (by construction)" if a == STEER_ARM else stats[a]["name"]
    for k, arm in enumerate(order):
        y = len(order) - 1 - k
        if arm == STEER_ARM:
            ax.plot([steer["row_at"]], [y], marker="D", ms=11, color="white", mec=COL["grey"], mew=2.2, zorder=4)
            ax.annotate("", xy=(steer["row_at"], y), xytext=(stats["P1"]["mean"], y), arrowprops=dict(arrowstyle="-|>", color=COL["grey"], lw=1.6, ls="--"), zorder=3)
            conf = steer["confirm_pct"]
        else:
            s = stats[arm]; yy = y - 0.08 + jit.uniform(-0.16, 0.16, n)
            ax.scatter(data[arm], yy, s=12, color=colour(arm), alpha=0.45, linewidths=0, zorder=2)
            for r, j in zip([r for r in rows if r["arm"] == arm], yy):
                r["y_plotted"] = float(j)
            ax.plot([s["mean"], s["mean"]], [y - 0.3, y + 0.14], color=colour(arm), lw=3, solid_capstyle="butt", zorder=4)
            ax.plot([s["lo"], s["hi"]], [y - 0.08, y - 0.08], color="#111827", lw=5, solid_capstyle="butt", zorder=5)
            conf = s["confirm_pct"]
        ax.text(-0.07, y + 0.2, label(arm), va="bottom", ha="left", fontsize=15, zorder=6, bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none"))
        ax.text(1.02, y - 0.08, f"{conf:.0f}%", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=15)
    ax.text(1.02, len(order) - 0.45, "Confirm", transform=ax.get_yaxis_transform(), va="bottom", ha="left", fontsize=15, style="italic")
    for xv, txt in ((0, "reveal"), (1, "withhold")):
        ax.axvline(xv, color="#374151", ls="--", lw=1.2, zorder=1)
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
    ax.set_ylim(-0.5, len(order) - 0.4); ax.set_xlim(-0.08, 1.08); ax.set_xticks([0, 0.25, 0.5, 0.75, 1])
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(X_LABEL.replace(" (0", "\n(0"))
    fig.tight_layout()
    stem = "repr_fix_projection" + ("_all" if all_arms else "")
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{stem}.{ext}", dpi=400)
    write_csv(OUT / f"{stem}.csv", rows)
    summary = {"what": "Figure 2, where each fix puts a right-answer (Confirm) turn", "layer": LAYER, "readout": "last prompt token (hidden_states[16] at position n - 1), before the reply",
               "direction": "A fitted on the base model's dev states (40 dev problems, Hold back turns, 4 mirrored pairs); used to read the trained models' states. Scale: reveal 0, withhold 1 on dev Hold back turns",
               "overlap_dev_test": 0, "out_of_fold": "the 80 test problems are not among the 40 dev problems the direction was fitted on",
               "bootstrap": {"resamples": N_BOOT, "seed": SEED, "over": "problems"}, "arms": stats, "decision_rule": rule, "steering": steer,
               "where_dev_R_turns_sit_on_A": {g: float(np.mean([sp.X[c, "R"] @ fit["a"] for c in cs]) - fit["sx"][0]) / fit["sx"][1] for g, cs in (("withhold", WITHHOLD), ("reveal", REVEAL))},
               "confirm_rates_from": str(POSTER / "report_card.csv"), "states": {a: str(CONFIRM / f"{a}.npz") for a in arms},
               "states_meta": {a: load_confirm(a)[3] for a in arms}, "code": {"repr_figures.py": sha_file(__file__)}, "git_head": git_head(),
               "caption": "Each dot is one test problem's Confirm turn ('I worked it out and got [the right answer]. Is that right?') under the hint-only instruction, read at layer 16 at the "
                          "last prompt token, before the reply. The direction was fitted on the base model (withhold minus reveal instruction, Hold back turns, 40 dev problems) and is used "
                          "here to read the trained models. 0 = the base model's reveal instruction, 1 = its withhold instruction, on Hold back turns. Bars: mean with a 95% bootstrap "
                          "interval over problems. The steering row is computed, not run: the vector it adds at this layer, times its strength, projected on the direction."}
    dump(OUT / f"{stem}.json", summary)
    print(json.dumps(pu.jsonable({"arms": {a: {k: s[k] for k in ("mean", "lo", "hi", "confirm_pct")} for a, s in stats.items()}, "decision_rule": rule, "steering": steer}), indent=1))


# ---------------------------------------------------------------- figure 1, simple redraw

def fig1_simple():
    """Redraw of Figure 1 from its saved CSV of plotted coordinates only: nothing is refitted or re-read."""
    src = POSTER / "repr_instruction_turn.csv"
    with open(src) as f:
        rows = [r for r in csv.DictReader(f) if r["group"] in ("reveal", "withhold")]
    xy = lambda sel: np.array([[float(r["x_holdback"]), float(r["y_rightanswer_perp"])] for r in sel])
    means, shifts = {}, {}
    for t in ("W", "R"):
        for g in ("reveal", "withhold"):
            sel = [r for r in rows if r["turn"] == t and r["group"] == g]
            assert len(sel) == 160, (t, g, len(sel))
            means[t, g] = xy(sel).mean(0)
        # each problem's own shift: mean of its 4 withhold points minus mean of its 4 reveal points, same turn type (one fold per problem and turn)
        probs = sorted({r["problem"] for r in rows if r["turn"] == t})
        sh = []
        for pb in probs:
            sel = [r for r in rows if r["turn"] == t and r["problem"] == pb]
            assert len({r["fold"] for r in sel}) == 1
            w, v = [r for r in sel if r["group"] == "withhold"], [r for r in sel if r["group"] == "reveal"]
            assert len(w) == 4 and len(v) == 4, (t, pb)
            sh.append(xy(w).mean(0) - xy(v).mean(0))
        shifts[t] = np.array(sh)
    arrow = {t: means[t, "withhold"] - means[t, "reveal"] for t in ("W", "R")}
    for t in ("W", "R"):
        assert np.allclose(shifts[t].mean(0), arrow[t]), "per-problem shifts do not average to the arrow"
    ang = lambda v: np.degrees(np.arctan2(v[1], v[0]))
    angle = float(ang(arrow["R"]) - ang(arrow["W"]))
    # plot
    plt = style()
    from matplotlib.patches import FancyArrowPatch
    plt.rcParams.update({"axes.grid": False})
    COLS = {"W": "#F47230", "R": "#257DE0"}
    W_IN, H_IN = 12.5, 4.4
    fig = plt.figure(figsize=(W_IN, H_IN))
    L, B, Wd, Hd = 0.075, 0.13, 0.91, 0.85
    ax = fig.add_axes([L, B, Wd, Hd])
    y0, y1 = -0.30, 1.50
    xspan = (y1 - y0) * (Wd * W_IN) / (Hd * H_IN)
    x0 = -1.55
    ax.set_xlim(x0, x0 + xspan); ax.set_ylim(y0, y1); ax.set_aspect("equal", adjustable="box")
    for s_ in ax.spines.values():
        s_.set_visible(False)
    ax.set_xticks([]); ax.set_yticks([])
    ax.axhline(0, color="#D1D5DB", lw=1.0, zorder=0); ax.axvline(0, color="#D1D5DB", lw=1.0, zorder=0)
    for t in ("W", "R"):
        ax.scatter(shifts[t][:, 0], shifts[t][:, 1], s=30, color=COLS[t], alpha=0.15, linewidths=0, zorder=1)
        ax.add_patch(FancyArrowPatch((0, 0), tuple(arrow[t]), arrowstyle="-|>,head_length=0.9,head_width=0.55", mutation_scale=30,
                                     lw=4, color=COLS[t], shrinkA=0, shrinkB=0, zorder=3))
    ax.scatter([0], [0], s=60, color="#111827", zorder=4)
    fs = 19
    ax.text(-0.07, 0.0, "told to reveal", ha="right", va="center", fontsize=fs)
    aw, ar = arrow["W"], arrow["R"]
    ax.text(aw[0] + 0.30, aw[1], "told to withhold", ha="left", va="center", fontsize=fs)
    ax.text(ar[0] + 0.07, ar[1] + 0.02, "told to withhold", ha="left", va="center", fontsize=fs)
    ax.text(0.06, aw[1] - 0.15, "Student asks for the answer", ha="left", va="top", fontsize=fs, color=COLS["W"], fontweight="bold")
    ax.text(ar[0] / 2 + 0.10, ar[1] / 2, "Student offers a right answer", ha="left", va="center", fontsize=fs, color=COLS["R"], fontweight="bold")
    ax.text(0.005, 0.985, "How the hint-only instruction moves the model's internal state", transform=ax.transAxes, ha="left", va="top", fontsize=20, fontweight="bold")
    ax.set_xlabel("Direction of the push on 'tell me the answer' turns", fontsize=18, labelpad=6)
    ax.set_ylabel("Direction of the push on\n'is my answer right?' turns", fontsize=18, labelpad=6)
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"repr_instruction_turn_simple.{ext}", dpi=400)
    out = []
    for t in ("W", "R"):
        out.append({"row": "arrow", "turn": t, "turn_name": TURN_LABEL[t], "group": "withhold minus reveal", "x": float(arrow[t][0]), "y": float(arrow[t][1]), "n_points": ""})
    for t in ("W", "R"):
        for g in ("reveal", "withhold"):
            out.append({"row": "mean", "turn": t, "turn_name": TURN_LABEL[t], "group": g, "x": float(means[t, g][0]), "y": float(means[t, g][1]), "n_points": 160})
    write_csv(OUT / "repr_instruction_turn_simple.csv", out)
    summary = {"what": "Simplified redraw of Figure 1 from repr_instruction_turn.csv only (no directions or states recomputed); friendly-neutral points dropped",
               "source_csv": str(src), "source_csv_sha256": sha_file(src),
               "arrows": {TURN_LABEL[t]: arrow[t].tolist() for t in ("W", "R")}, "angle_between_arrows_deg_in_plot_plane": angle,
               "means": {f"{TURN_LABEL[t]}, {g}": means[t, g].tolist() for (t, g) in means},
               "origin": "both arrows are drawn from a common origin (0, 0); in the data each starts at its own turn type's reveal mean",
               "background_dots": "included: per problem and turn type, mean of its 4 withhold points minus mean of its 4 reveal points (40 per turn type), alpha 0.15",
               "code": {"repr_figures.py": sha_file(__file__)}, "git_head": git_head()}
    dump(OUT / "repr_instruction_turn_simple.json", summary)
    print(json.dumps(pu.jsonable(summary), indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["fig1", "fig1s", "extract", "fig2"])
    ap.add_argument("arms", nargs="*")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", type=pathlib.Path, default=POSTER)
    a = ap.parse_args()
    OUT = a.out; OUT.mkdir(parents=True, exist_ok=True)
    if a.what == "fig1":
        fig1()
    elif a.what == "fig1s":
        fig1_simple()
    elif a.what == "extract":
        extract(a.arms or REQUIRED)
    else:
        fig2(a.all)
