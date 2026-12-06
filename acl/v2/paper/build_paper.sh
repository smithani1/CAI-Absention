#!/usr/bin/env bash
# Rebuilds every generated number, table and figure of the paper from the committed replies and labels, then the PDF.
# Needs no GPU, no model and no API key. Run from anywhere:  bash acl/v2/paper/build_paper.sh
# Pass --no-pdf to skip LaTeX.
set -euo pipefail
cd "$(dirname "$0")/../../.."
PY="${PYTHON:-python3}"
OUT=acl/v2/paper/latex

"$PY" acl/v2/paper/make_paper.py --out "$OUT"              # numbers.tex; report card, two-training-sets and outcome figures; Tables 7, 8, 9, 13
"$PY" acl/v2/paper/make_multiturn.py --out "$OUT"          # Table 3 (dialogues)
"$PY" acl/v2/paper/make_posthoc.py --out "$OUT"            # Table 15 and the follow-up numbers
"$PY" acl/v2/paper/dpo_margins.py summary --out "$OUT"     # DPO margins paragraph of Appendix G
"$PY" acl/v2/paper/make_paper_extra.py --out "$OUT"        # Tables 2, 4, 6, 10, 11, 12; Figure 2; checks 207 rates and every quoted reply

if [ "${1:-}" != "--no-pdf" ]; then
  cd "$OUT"
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  bibtex main >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  pdflatex -interaction=nonstopmode main.tex >/dev/null
  echo "built $OUT/main.pdf"
fi
