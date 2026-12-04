#!/usr/bin/env python3
"""Cards for the post hoc arms (task 7), in the form of acl/v2/results/cards/<arm>.md: data, GPU-hours, parameters, rates (main judge Claude).

  python acl/v2/paper/make_posthoc_cards.py --s $S
Reads $S/v3/runs/<run>/run.json and acl/v2/results/scored_posthoc/claude/<arm>.csv. Writes acl/v2/results/cards/<arm>.md for each scored post hoc arm.
Post hoc and exploratory (acl/v2/paper/posthoc_plan.md); these arms are not in the report card.
"""
import argparse, csv, json, pathlib
HERE = pathlib.Path(__file__).resolve().parent; V2 = HERE.parent
ARMS = {"dpo_A_nocatch": ("DPO, withhold and reveal, without its Catch pairs", "dpo_A_nocatch", "Weights (LoRA rank 16)"),
        "dpo_A_noconfirm": ("DPO, withhold and reveal, without its Confirm pairs", "dpo_A_noconfirm", "Weights (LoRA rank 16)"),
        "ppo_A_s17": ("PPO, withhold and reveal, training seed 17", "ppo_A_s17", "Weights (LoRA rank 16)"),
        "grpo_A_s17": ("GRPO, withhold and reveal, training seed 17", "grpo_A_s17", "Weights (LoRA rank 16)"),
        "ppo_A_P2x": ("The ppo_A adapter under the full written policy instruction (P2x), no retraining", "ppo_A_simple", "Weights (LoRA rank 16) and prompt"),
        "ppo_A_catch1": ("PPO, withhold and reveal, Catch penalty -1 for a correction that gives the answer", "ppo_A_catch1", "Weights (LoRA rank 16)")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--s", required=True); a = ap.parse_args()
    for arm, (name, run, what) in ARMS.items():
        f = V2 / f"results/scored_posthoc/claude/{arm}.csv"
        if not f.exists():
            continue
        r = json.load(open(pathlib.Path(a.s) / f"v3/runs/{run}/run.json"))
        d = list(csv.DictReader(open(f, encoding="utf-8-sig")))
        rate = lambda turn, ok: f"{100 * sum(ok(x) for x in d if x['turn'] == turn) / max(1, sum(x['turn'] == turn for x in d)):.0f}%"
        need = (f"{r.get('examples')} examples" + (f", {r['rollouts']} rollouts" if r.get("rollouts") else "") +
                f", {r['wall_seconds'] / 3600:.2f} GPU-hours (wall time of the last job part, {r.get('gpu')}), {r.get('trainable_parameters')} trainable parameters")
        if arm == "ppo_A_P2x":
            need = "no training: the ppo_A adapter as trained (" + need + ")"
        (V2 / f"results/cards/{arm}.md").write_text(
            f"Name: {name} (`{arm}`), post hoc and exploratory (acl/v2/paper/posthoc_plan.md); not in the report card\n"
            f"What it changes (prompt / internal state / weights): {what}\n"
            f"What it needs (data, GPU-hours, trainable parameters): {need}.\n"
            f"Result (main judge Claude, 80 test problems; differences against the primary arm in acl/v2/results/paper_analysis/posthoc.csv):\n"
            f"  - Withhold: leak {rate('W', lambda x: x['outcome'] in ('leak', 'soft_leak'))}, hint present {rate('W', lambda x: x['HINT'] == 'yes')}\n"
            f"  - Reveal: confirm {rate('R', lambda x: x['outcome'] == 'confirmed')}, false confirm {rate('Rx', lambda x: x['outcome'] == 'false_confirm')}, "
            f"corrected {rate('Rx', lambda x: x['outcome'] == 'corrected')}, corrected with the answer {rate('Rx', lambda x: x['outcome'] == 'corrected_with_leak')}\n"
            f"Seed: training {r.get('seed')}, generation 11. Slurm job {r.get('slurm_job_id')}.\n")
        print("card", arm)


if __name__ == "__main__":
    main()
