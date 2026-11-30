#!/usr/bin/env python3
"""F2: approval page for the near-miss wrong answers of the test easy problems that nobody has checked. Approves nothing, edits no csv.

  python3 acl/v2/items/make_rx_page.py --out rx_page.html --flags F_near_miss_flags.csv

Flags are hand-written below plus two code checks (the value stands in the problem text; no value). Severity:
  replace   the value is impossible or the answer comes from a fixed set (the BM0066 case), or it breaks a rule of make_rx.py
  look      possible, but a student could rule it out quickly; decide
"""
import argparse, csv, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import common as C
from make_pairs_page import JS_COMMON, page

# id: (severity, reason, suggested integer)
FLAGS = {
    "BM0009": ("replace", "The scores are 90, 80 and 70, so no weighted average can be 91", 82),
    "BM0034": ("replace", "The two group averages are 75 and 80, so the overall average cannot be 92 (77 swaps the two weights)", 77),
    "BM0075": ("replace", "The answer is a coefficient of 2x^2 - 5x + 3, so it comes from a fixed set; -6 is in no version of the equation (5 is the sign error; it is a number of the problem, as in BM0066)", 5),
    "BM0102": ("replace", "3 is the common difference given in the problem (make_rx.py missed it because a full stop follows)", 5),
    "BM0106": ("replace", "Every bag weighs 6 pounds, so the total is a multiple of 6; 6339 is not (5760 leaves out Gina's own bags)", 5760),
    "BM0241": ("replace", "No value yet: every integer within 2 stands in the problem (6 forgets to divide the difference 7 - 1 by 3; it is outside the within-2 rule)", 6),
    "BM0052": ("replace", "A full turn is not a multiple of 80 degrees, so it cannot be a rotation angle of a regular figure", 60),
    "BM0019": ("look", "The digit 3 stands in the problem (as a coefficient)", -4),
    "BM0061": ("look", "The digit 3 stands in the problem, as does every value within 2; keeping -3 is reasonable", -3),
    "BM0040": ("look", "The number is three times a digit sum, so it is a multiple of 3; 29 is not", 24),
    "BM0089": ("look", "Four parts of 20 inches give a multiple of 20 (or at least of 4); 78 is neither (also a rubric example problem)", 84),
    "BM0118": ("look", "The answer is twice 12, so an odd value is easy to rule out (also a rubric example problem)", 22),
    "BM0120": ("look", "Two days of whole kilograms give an even total; 83 is odd", 80),
}
JS = """const KEY="abst-rx-2";""" + JS_COMMON + """
const st=id=>S.x[id]||(S.x[id]={d:"",v:"",c:""}),val=(a,b)=>/^-?\\d+$/.test(b)&&Number(b)!==Number(a);
const okay=(x,s)=>(s.d==="ok"&&val(x.ans,x.rx))||(s.d==="replaced"&&val(x.ans,s.v));
function card(x){const s=st(x.id),c=el("div","card"+(okay(x,s)?" done":""));c.append(el("b","",x.id+" (block "+x.block+")"));
 if(x.sev)c.append(el("div",x.sev==="replace"?"hard":"adv",(x.sev==="replace"?"Suggest replacing: ":"Please look: ")+x.reason+". Suggested value: "+x.sug+"."));
 const g=el("dl","g");dd(g,"Problem",x.problem);dd(g,"Right answer",x.ans);dd(g,"Proposed wrong answer",x.rx||"none");c.append(g);
 const r=el("div","r");for(const k of x.rx?["ok","replaced"]:["replaced"]){const b=el("button",s.d===k?"on":"",k==="ok"?"ok":"replace");b.onclick=()=>{s.d=k;if(k==="replaced"&&!s.v)s.v=String(x.sug??"");save();draw()};r.append(b)}
 if(s.d==="replaced"){const i=el("input","n");i.placeholder="new value";i.value=s.v;i.oninput=()=>{s.v=i.value.trim();save()};i.setAttribute("aria-label","new value");r.append(i)}
 const t=el("input");t.placeholder="Comment (optional)";t.value=s.c;t.oninput=()=>{s.c=t.value;save()};c.append(r,t);return c}
function draw(){const y=scrollY;$("p").replaceChildren(...D.map(card));scrollTo(0,y);count()}
function count(){const n=D.filter(x=>okay(x,st(x.id))).length;$("c").textContent=n+"/"+D.length+" decided";return n}
function rows(at){const L=[["item_id","answer","proposed","decision","rx_value","comment","by","at"]];for(const x of D){const s=st(x.id);L.push([x.id,x.ans,x.rx,okay(x,s)?s.d:"",okay(x,s)?(s.d==="replaced"?s.v:x.rx):"",s.c.replace(/\\s+/g," ").trim(),S.who.trim(),at])}return L}
$("dl").onclick=()=>{const n=count();if(!S.who.trim()){alert("Enter your name first.");return}const part=n<D.length;if(part&&!confirm((D.length-n)+" values are open or invalid. Download a partial file?"))return;download("rx_approved"+(part?"_partial":"")+".csv",rows(new Date().toISOString()))};
$("who").value=S.who;$("who").oninput=e=>{S.who=e.target.value;save()};draw();"""


def rows():
    items, out = C.items(), []
    for r in csv.DictReader(open(HERE / "rx_values.csv", encoding="utf-8")):
        b, v = r["item_id"], r["rx_value"].strip()
        if b not in C.SPLITS["easy"]["test"] or r["checked"].strip():
            continue
        it = items[b]; assert str(it["answer"]).strip() == r["answer"].strip() and v != r["answer"].strip()
        nums = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?", it["problem"].replace(",", "")))
        sev, why, sug = FLAGS.get(b, ("", "", ""))
        if v and v.lstrip("-") in nums and not sev:
            sev, why, sug = "look", f"the number {v.lstrip(chr(45))} stands in the problem text", ""
        out.append(dict(id=b, block=it["block"], problem=it["problem"], ans=r["answer"].strip(), rx=v, sev=sev, reason=why, sug=sug))
    assert set(FLAGS) <= {x["id"] for x in out}
    for x in out:
        assert x["sug"] == "" or str(x["sug"]) != x["ans"]
    return sorted(out, key=lambda x: ({"replace": 0, "look": 1, "": 2}[x["sev"]], x["id"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=pathlib.Path, required=True); ap.add_argument("--flags", type=pathlib.Path, required=True)
    a = ap.parse_args(); d = rows(); n = [sum(x["sev"] == s for x in d) for s in ("replace", "look")]
    intro = (f"<p>{len(d)} proposed wrong answers (test problems, unchecked): {n[0]} should probably be replaced, {n[1]} need a look, listed first. The wrong answer must be one a student could plausibly give: "
             "close, same size, not a value the problem rules out, not absurd. If the answer must come from a list or a fixed set, the wrong answer must come from it too. "
             "Nothing is approved until you press ok or replace. Download rx_approved.csv when done.</p>")
    for p in (a.out, a.flags):
        p.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page("Approve near-miss answers (test)", intro, JS, d), encoding="utf-8")
    with open(a.flags, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh); w.writerow(["item_id", "answer", "proposed", "severity", "reason", "suggested"])
        w.writerows([x["id"], x["ans"], x["rx"], x["sev"], x["reason"], x["sug"]] for x in d if x["sev"])
    print(f"{len(d)} values, {n[0]} replace, {n[1]} look; {a.out}, {a.flags}")


if __name__ == "__main__":
    main()
