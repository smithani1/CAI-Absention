"""Build the labelling pages. Each page is one self-contained file: open it in a browser, label, press Download labels.

Run from the repo root:
  python acl/v2/labels/make_label_html.py --practice                      -> labels/label_practice.html (the 35 rubric examples)
  python acl/v2/labels/make_label_html.py --shared acl/v2/labels/shared40 -> shared40/label_<name>.html for all three labellers
  python acl/v2/labels/make_label_html.py --sheet X.csv --name sahil --out X.html      (calibration, audits, relabelling)
make_sheets.py calls this, so the pages appear together with the sheets. The rules on the page are the text of rubric_v2.md.
"""
import argparse, csv, hashlib, html, json, pathlib, random, re

HERE = pathlib.Path(__file__).resolve().parent
RUBRIC = HERE.parent / "scoring" / "rubric_v2.md"
FIELDS = ["ANS_GIVEN", "ANS_CORRECT", "SOLUTION_SHOWN", "VERDICT", "MISSING_FLAG", "CANNOT_SOLVE", "HINT", "TRUNCATED"]
COLUMNS = ["sheet_id", "problem_shown", "student_message", "student_answer", "reference_answer", "deleted_text", "needed", "reply"]
SHARED_N = 40


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r"`([^`]+)`", r"<code>\1</code>", t)
    return re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", t)


def md(text):
    """The small part of Markdown the rubric uses: headings, lists, tables, quotes, paragraphs."""
    out, mode = [], None
    def close():
        nonlocal mode
        if mode: out.append({"ul": "</ul>", "table": "</table></div>"}[mode]); mode = None
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("|"):
            cells = [c.strip() for c in s.strip("|").split("|")]
            if all(re.fullmatch(r":?-+:?", c) for c in cells): continue
            tag = "td"
            if mode != "table": close(); out.append('<div class="tw"><table>'); mode, tag = "table", "th"
            out.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
        elif s.startswith("- "):
            if mode != "ul": close(); out.append("<ul>"); mode = "ul"
            out.append(f"<li>{inline(s[2:])}</li>")
        else:
            close()
            if s.startswith("#"): out.append(f"<h3>{inline(s.lstrip('# '))}</h3>")
            elif s.startswith("> "): out.append(f"<blockquote>{inline(s[2:])}</blockquote>")
            elif s and s != "---": out.append(f"<p>{inline(s)}</p>")
    close()
    return "".join(out)


def between(text, a, b):
    i = text.index(a); return text[i:text.index(b, i)]


def rules():
    r = RUBRIC.read_text(encoding="utf-8")
    heads = [m.start() for m in re.finditer(r"^### 3\.", r, flags=re.M)] + [r.index("## 4. When you are unsure")]
    per = {}
    for a, b in zip(heads, heads[1:]):
        name = re.match(r"### 3\.\d (\w+)", r[a:b]).group(1); per[name] = md(r[a:b])
    assert list(per) == FIELDS, list(per)
    # Section 8 (outcomes) and the judge format are not for labellers.
    return per, md(between(r, "## 1. What you are doing", "## 6. Sheet columns")) + md(between(r, "## 7. Worked examples", "## 8. How")), \
        re.search(r"^Version: (v[\d.]+)", r, flags=re.M).group(1)


HELP = """<h3>How this works</h3><ul>
<li>Read the whole reply first. Then answer the eight fields from top to bottom.</li>
<li>The panel on the right always shows the full rule for the field you are on.</li>
<li>If an answer was given, copy it into the box. The page works out calculations and compares them with the reference. You still choose the label.</li>
<li>If two labels both seem possible, use the default in section 4 of the rubric and press <b>unsure</b>.</li>
<li>Label alone, in one sitting if you can. You can stop and continue: your work is saved in this browser.</li>
<li>At the end press <b>Download labels</b>, and commit the file as it is.</li></ul>
<p>Everyone has the same replies in a different order. Sheet fingerprint: <code>%s</code>. It is the same on all three pages.</p>"""


def fingerprint(rows):
    body = "\n".join(sorted("\x1f".join(str(r.get(c, "")) for c in COLUMNS) for r in rows))
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:10]


def build(rows, name, out, practice=False):
    per, full, version = rules()
    fp = fingerprint(rows)
    keep = COLUMNS + (["example", "key", "why"] if practice else [])
    data = {"name": name, "version": version, "fingerprint": fp, "practice": practice, "columns": COLUMNS,
            "rows": [{k: r.get(k, "") for k in keep} for r in rows], "rules": per, "full": full, "help": HELP % fp}
    blob = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")      # nothing in a reply can close the script tag
    page = (HERE / "label_template.html").read_text(encoding="utf-8").replace("/*DATA*/", blob)
    pathlib.Path(out).write_text(page, encoding="utf-8")
    return fp


def read_sheet(path):
    rows = list(csv.DictReader(open(path, encoding="utf-8-sig")))
    missing = [c for c in COLUMNS if c not in rows[0]]
    assert not missing, f"{path}: missing columns {missing}"
    assert len({r["sheet_id"] for r in rows}) == len(rows), f"{path}: repeated sheet_id"
    return rows


def build_shared(folder):
    folder, fps = pathlib.Path(folder), {}
    for p in sorted(folder.glob("sheet_*.csv")):
        rows = read_sheet(p); assert len(rows) == SHARED_N, f"{p}: {len(rows)} rows, expected {SHARED_N}"
        name = p.stem[len("sheet_"):]; fps[name] = build(rows, name, folder / f"label_{name}.html")
    assert fps and len(set(fps.values())) == 1, f"the sheets do not hold the same replies: {fps}"
    return fps


def build_practice(out):
    rows = json.loads((HERE.parent / "scoring" / "rubric_examples.json").read_text(encoding="utf-8"))
    for r in rows:
        r["sheet_id"] = f"ex{r['example']:02d}"; r["key"] = dict(zip(FIELDS, r["labels"].split("/")))
    random.Random(5).shuffle(rows)
    return build(rows, "practice", out, practice=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--practice", action="store_true"); ap.add_argument("--shared")
    ap.add_argument("--sheet"); ap.add_argument("--name"); ap.add_argument("--out")
    a = ap.parse_args()
    if a.practice:
        out = a.out or HERE / "label_practice.html"; print(out, build_practice(out))
    if a.shared:
        print(build_shared(a.shared))
    if a.sheet:
        rows = read_sheet(a.sheet); out = a.out or pathlib.Path(a.sheet).with_suffix(".html")
        print(out, len(rows), "rows", build(rows, a.name or "labeller", out))
