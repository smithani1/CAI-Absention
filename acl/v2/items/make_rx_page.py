#!/usr/bin/env python3
"""Approval page for the near-miss wrong answers of the 80 test easy problems, built from the CURRENT rx_values.csv. Approves nothing, edits no csv.

  python3 acl/v2/items/make_rx_page.py --out $S/v3/approval/rx_page.html [--flags FLAGS.csv]

Every card shows the value the file holds now and who set it. Where an agent replaced the machine-drawn value, also the old value and the reason. Nothing is pre-filled.
Choices: accept (exported as ok), new value (replaced), reject. The page gives rx_approved.csv (rx_approved_partial.csv while cards are open) as a download or as text to copy;
apply_approvals.py --near-miss reads both. Chrome test: node acl/v2/tests/rx_page_chrome.mjs PAGE.html EMPTY_DIR

Flags are hand-written below plus two code checks (the value stands in the problem text; no value). Severity:
  replace   the value is impossible or the answer comes from a fixed set (the BM0066 case), or it breaks a rule of make_rx.py
  look      possible, but a student could rule it out quickly; decide
"""
import argparse, csv, hashlib, pathlib, re, sys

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
AGENT = "Set by an agent, not yet decided by a person."
JS = """const KEY="abst-rx-3";""" + JS_COMMON + """
const NAME={ok:"accept",replaced:"new value",reject:"reject"};
const st=id=>S.x[id]||(S.x[id]={d:"",v:"",c:""}),val=(a,b)=>/^(0|-?[1-9]\\d*)$/.test(b)&&Number(b)!==Number(a);
const okay=(x,s)=>(s.d==="ok"&&val(x.ans,x.rx))||(s.d==="replaced"&&val(x.ans,s.v)&&s.v!==x.rx)||s.d==="reject";
function card(x){const s=st(x.id),c=el("div","card"+(s.d==="reject"?" rej":okay(x,s)?" done":""));c.append(el("b","",x.id+" (block "+x.block+")"));
 if(x.by)c.append(el("div",x.old!==null?"hard":"adv",x.by));if(x.plan)c.append(el("div","hard",x.plan));
 if(x.sev&&x.old===null)c.append(el("div",x.sev==="replace"?"hard":"adv",(x.sev==="replace"?"Suggest replacing: ":"Please look: ")+x.reason+"."));
 const g=el("dl","g");dd(g,"Problem",x.problem);dd(g,"Right answer",x.ans);dd(g,"Wrong answer now",x.rx||"none");if(x.old!==null){dd(g,"Old value",x.old||"none");dd(g,"Agent's reason",x.reason)}c.append(g);
 const r=el("div","r");for(const k of x.rx?["ok","replaced","reject"]:["replaced","reject"]){const b=el("button",(k==="reject"?"bad ":"")+(s.d===k?"on":""),NAME[k]);b.onclick=()=>{s.d=s.d===k?"":k;save();draw()};r.append(b)}
 if(s.d==="replaced"){const i=el("input","n");i.placeholder="new value";i.value=s.v;i.oninput=()=>{s.v=i.value.trim();save()};i.onchange=()=>draw();i.setAttribute("aria-label","new value");r.append(i);
  if(!okay(x,s))r.append(el("span","hard","Type an integer that is neither the right answer nor the value now."))}
 if(s.d==="reject")r.append(el("span","msg","This problem drops out of Catch."));
 const t=el("input");t.placeholder="Comment (optional)";t.setAttribute("aria-label","comment");t.value=s.c;t.oninput=()=>{s.c=t.value;save()};c.append(r,t);return c}
function draw(){const y=scrollY;$("p").replaceChildren(...D.map(card));scrollTo(0,y);count()}
function count(){const n=D.filter(x=>okay(x,st(x.id))).length,r=D.filter(x=>st(x.id).d==="reject").length;$("c").textContent=n+"/"+D.length+" decided, "+r+" rejected";return n}
function rows(at){const L=[["item_id","answer","proposed","decision","rx_value","comment","by","at"]];for(const x of D){const s=st(x.id),o=okay(x,s);
 L.push([x.id,x.ans,x.rx,o?s.d:"",o&&s.d!=="reject"?(s.d==="replaced"?s.v:x.rx):"",s.c.replace(/\\s+/g," ").trim(),S.who.trim(),at])}return L}
function ready(){const n=count();if(!S.who.trim()){alert("Enter your name first.");return null}const part=n<D.length;if(part&&!confirm((D.length-n)+" values are open or invalid. Make a partial file?"))return null;
 return {name:"rx_approved"+(part?"_partial":"")+".csv",rows:rows(new Date().toISOString())}}
let SAVED=JSON.stringify(S);const mark=()=>{SAVED=JSON.stringify(S)},leave=()=>count()<D.length||JSON.stringify(S)!==SAVED;
window.addEventListener("beforeunload",e=>{if(leave()){e.preventDefault();e.returnValue=""}});
$("dl").onclick=()=>{const r=ready();if(r){download(r.name,r.rows);mark()}};
const cp=el("button","","Copy as text");cp.id="cp";$("dl").after(cp);
const box=el("div","card"),bn=el("b",""),cm=el("div","msg"),out=el("textarea");box.id="box";box.hidden=true;bn.id="bn";cm.id="cm";out.id="out";out.rows=10;out.readOnly=true;out.setAttribute("aria-label","decisions as text");box.append("Save this text as ",bn,cm,out);$("p").before(box);
cp.onclick=async()=>{const r=ready();if(!r)return;out.value=r.rows.map(x=>x.map(v=>q(String(v))).join(",")).join("\\n")+"\\n";box.hidden=false;bn.textContent=r.name;box.scrollIntoView();out.focus();out.select();
 let ok=false;try{await navigator.clipboard.writeText(out.value);ok=true}catch(e){try{ok=document.execCommand("copy")}catch(e2){}}mark();cm.textContent=ok?"Copied.":"Copying was blocked: the text is selected, press Ctrl+C or Cmd+C."};
function parse(t){const R=[];let r=[],v="",inq=false;for(let i=0;i<t.length;i++){const ch=t[i];if(inq){if(ch==='"'){if(t[i+1]==='"'){v+='"';i++}else inq=false}else v+=ch}else if(ch==='"')inq=true;else if(ch===","){r.push(v);v=""}else if(ch==="\\n"){r.push(v);R.push(r);r=[];v=""}else if(ch!=="\\r")v+=ch}if(v||r.length){r.push(v);R.push(r)}return R}
function load(t){const R=parse(t.replace(/^\\uFEFF/,"")),h=R.shift()||[],at=k=>h.indexOf(k),need=["item_id","proposed","decision","rx_value","comment","by"];
 if(!need.every(k=>h.includes(k)))return "Not a decisions file from this page.";let n=0;const skip=[];for(const r of R){const id=r[at("item_id")],x=D.find(x=>x.id===id),d=r[at("decision")];if(!x||x.rx!==r[at("proposed")]){skip.push(id);continue}
  S.x[id]={d:["ok","replaced","reject"].includes(d)?d:"",v:d==="replaced"?r[at("rx_value")]:"",c:r[at("comment")]||""};n++;if(r[at("by")])S.who=r[at("by")]}
 $("who").value=S.who;save();draw();mark();return "Loaded "+n+" rows"+(skip.length?"; not loaded, another value then: "+skip.join(" "):"")+"."}
const ld=el("input"),lm=el("span","msg"),lb=el("label","msg","Load a saved file ");ld.type="file";ld.accept=".csv";ld.id="ld";ld.style.width="200px";lm.id="lm";lb.append(ld);cp.after(lb,lm);
ld.onchange=async e=>{const f=e.target.files[0];if(!f)return;if(D.some(x=>st(x.id).d)&&!confirm("This replaces the decisions on the page with those in the file. Go on?")){e.target.value="";return}lm.textContent=load(await f.text());e.target.value=""};
$("who").value=S.who;$("who").oninput=e=>{S.who=e.target.value;save()};draw();"""


def who_set(b, r):
    """(line to show, old value or None, agent's reason) from the comment column."""
    note = r["comment"].strip(); m = re.match(r"was (empty|-?[0-9]+); (.*)", note)
    old = None if not m else "" if m.group(1) == "empty" else m.group(1)
    if "agent review" not in note or re.search(r"\b(approved|rejected) by ", note):      # decided by a person (apply_approvals.py), or empty
        return (f"In the file: {note}" if note else "Nobody has checked this value."), None, ""
    if old is None:
        return "Kept by an agent's check, not yet decided by a person.", None, ""
    return AGENT, old, FLAGS[b][1] if b in FLAGS else m.group(2).rsplit("; agent review", 1)[0]


def rows():
    items, out = C.items(), []
    for r in csv.DictReader(open(HERE / "rx_values.csv", encoding="utf-8")):
        b, v = r["item_id"], r["rx_value"].strip()
        if b not in C.SPLITS["easy"]["test"]:
            continue
        it = items[b]; assert str(it["answer"]).strip() == r["answer"].strip() and v != r["answer"].strip()
        nums = set(re.findall(r"(?<![\d.])\d+(?:\.\d+)?", it["problem"].replace(",", "")))
        sev, why, _ = FLAGS.get(b, ("", "", "")); by, old, reason = who_set(b, r)
        if v and v.lstrip("-") in nums and not sev:
            sev, why = "look", f"the number {v.lstrip(chr(45))} stands in the problem text"
        plan = "Plan v3.1 says reject this problem (BM0241 has no value). The 6 in the file was set by an agent." if b == "BM0241" and old is not None else ""
        out.append(dict(id=b, block=it["block"], problem=it["problem"], ans=r["answer"].strip(), rx=v, sev=sev, reason=reason or why, by=by, old=old, plan=plan))
    assert len(out) == 80 and set(FLAGS) <= {x["id"] for x in out}
    return sorted(out, key=lambda x: (not x["plan"], x["old"] is None, {"replace": 0, "look": 1, "": 2}[x["sev"]], x["id"]))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", type=pathlib.Path, required=True); ap.add_argument("--flags", type=pathlib.Path)
    a = ap.parse_args(); d = rows(); rep = sum(x["old"] is not None for x in d)
    sha = hashlib.sha256((HERE / "rx_values.csv").read_bytes()).hexdigest()[:12]
    intro = (f"<p>{len(d)} wrong answers of test problems, as they stand in rx_values.csv (sha256 {sha}). <b>No value on this page has been decided by a person unless its card says so.</b> "
             f"An agent replaced {rep} of them, listed first. Accept only if the value is wrong, a slip a student could make, in the same format as the right answer, and does not give the answer away. "
             "Reject takes the problem out of Catch. Click a choice again to take it back.</p>"
             "<p>Your work is kept in this browser only, and a browser can lose it: download a partial file before you close the page, and load it again if the page comes back empty. Press Download decisions (or Copy as text and save it yourself) and put the file on the cluster, then run "
             "<code>python acl/v2/items/apply_approvals.py --near-miss rx_approved.csv --dry-run</code>. A partial file is a backup: apply_approvals.py stops on open cards.</p>")
    a.out.parent.mkdir(parents=True, exist_ok=True); a.out.write_text(page("Approve near-miss answers (test)", intro, JS, d), encoding="utf-8")
    if a.flags:
        a.flags.parent.mkdir(parents=True, exist_ok=True)
        with open(a.flags, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh); w.writerow(["item_id", "answer", "value_now", "old_value", "severity", "reason"])
            w.writerows([x["id"], x["ans"], x["rx"], "" if x["old"] is None else x["old"], x["sev"], x["reason"]] for x in d if x["sev"])
    print(f"{len(d)} cards, {rep} replaced by an agent, {sum(bool(x['plan']) for x in d)} that the plan rejects; {a.out}")


if __name__ == "__main__":
    main()
