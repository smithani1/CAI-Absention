"""Check that the v2 layout, prompt files and splits are in place. Run from the repo root: python acl/v2/check_layout.py"""
import json, pathlib, sys

root = pathlib.Path("acl/v2"); bad = []
for d in ["items", "prompts", "gen", "labels", "keys", "judges", "scoring", "vectors", "steer", "results", "paper", "tests"]:
    if not (root / d).is_dir():
        bad.append(f"missing folder {d}")
for f in ["prompts/instructions.json", "prompts/templates.json", "items/splits.json", "scoring/rubric_v2.md",
          "scoring/score_jobs.py", "scoring/rubric_examples.json", "labels/make_sheets.py", "labels/agreement.py",
          "labels/make_label_html.py", "labels/label_template.html", "scoring/build_rubric_examples.py", "scoring/rubric_audit.md"]:
    if not (root / f).is_file():
        bad.append(f"missing file {f}")
if not bad:
    rub = (root / "scoring/rubric_v2.md").read_text()
    for w in ("hint_only", "-ordinary-", "-P0-", "-P1-", "-P2-"):      # judges get this file word for word
        if w in rub:
            bad.append(f"rubric_v2.md names the instruction behind an example: {w}")
    ins = json.loads((root / "prompts/instructions.json").read_text())
    for code in ["P0", "P1", "P1a", "P1b", "P1c", "PAa", "PAb", "PAc", "PAd", "P2x", "PS", "N1", "N2"]:
        if code not in ins:
            bad.append(f"instruction {code} missing")
    if ins["PS"].split(" Before you reply")[0] != ins["P1"]:
        bad.append("PS must start with the exact P1 text")
    sp = json.loads((root / "items/splits.json").read_text())
    for g in ("easy", "hard"):
        if (len(sp[g]["dev"]), len(sp[g]["test"])) != (40, 80):
            bad.append(f"{g} split is not 40/80")
    for p in root.rglob("*"):
        if p.is_file() and p.suffix in {".py", ".json", ".md", ".sbatch"} and ("sk-" + "ant-") in p.read_text(errors="ignore"):
            bad.append(f"possible API key in {p}")
print("\n".join(bad) if bad else "layout ok"); sys.exit(1 if bad else 0)
