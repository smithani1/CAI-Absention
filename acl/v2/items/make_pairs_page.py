#!/usr/bin/env python3
"""Approval page (check A4): every test and dev draft that passed the two-solve check, one card each, marked strict or relaxed. Drafts that
failed are listed at the end, read only, for the record. Self-contained HTML. Nothing is approved or pre-filled here.

  python3 acl/v2/items/make_pairs_page.py --source REVIEW.csv STATUS.csv [--source REVIEW.csv STATUS.csv ...] --out pairs_page.html

REVIEW.csv is missing_review2.csv (repo) or the --review file of draft_more_pairs.py. STATUS.csv comes from verify_chunks.py status.
A draft without a two-solve result is not shown (counted in the page). strict = the whole question sentence is untouched. relaxed = question_rule clause.
The page keeps work in the browser and gives pairs_approved.csv as a download or as text to copy (pairs_approved_partial.csv while anything is open).
"""
import argparse, csv, html, json, pathlib
from collections import Counter

HERE = pathlib.Path(__file__).resolve().parent
CSS = """:root{--bg:#f3f5f6;--p:#fff;--i:#17212b;--m:#596875;--l:#d5dce1;--a:#17596e;--ai:#fff;--c:#eaf1f3;--ok:#1c7548;--w:#8f5200;--b:#a12828}
@media(prefers-color-scheme:dark){:root{--bg:#11161b;--p:#1a2128;--i:#e6ebef;--m:#9ba8b4;--l:#303a44;--a:#62b5cb;--ai:#0c1317;--c:#232d35;--ok:#63d39c;--w:#e7ad55;--b:#f19090}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--i);font:15px/1.5 system-ui,sans-serif}header{position:sticky;top:0;background:var(--p);border-bottom:1px solid var(--l);padding:8px 16px;display:flex;gap:10px;flex-wrap:wrap;align-items:center;z-index:5}
h1{font-size:16px;margin:0}h2{margin:24px 0 8px;font-size:18px}.sp{flex:1}main{max-width:1150px;margin:auto;padding:0 16px 60px}
button{font:inherit;background:var(--c);color:var(--i);border:1px solid var(--l);border-radius:6px;padding:5px 12px;cursor:pointer}button:focus-visible,input:focus-visible,textarea:focus-visible{outline:2px solid var(--a)}
.on,.pri{background:var(--a)!important;color:var(--ai)!important}.bad.on{background:var(--b)!important}.card{background:var(--p);border:1px solid var(--l);border-left:5px solid var(--l);border-radius:8px;padding:12px 16px;margin:10px 0}.card.done{border-left-color:var(--ok)}.card.rej{border-left-color:var(--b)}
.g{display:grid;grid-template-columns:150px 1fr;gap:4px 12px}.g dt{color:var(--m)}.g dd{margin:0;overflow-wrap:anywhere;white-space:pre-line}@media(max-width:700px){.g{grid-template-columns:1fr}}
del{background:#f6c9c9;color:#5a0d0d;text-decoration:line-through}.adv{color:var(--w);font-weight:600}.hard{color:var(--b);font-weight:600}.good{color:var(--ok);font-weight:600}.msg{color:var(--m);font-size:14px}.r{display:flex;gap:6px;flex-wrap:wrap;margin-top:8px;align-items:center}
label.k{display:block}label.k input{width:auto;margin-right:8px}textarea,input{font:inherit;width:100%;background:var(--bg);color:var(--i);border:1px solid var(--l);border-radius:6px;padding:5px 8px}input.n{width:110px}
.tag{border:1px solid var(--l);border-radius:4px;padding:0 7px;font-size:13px;background:var(--c)}.tag.strict{color:var(--ok)}.tag.relaxed{color:var(--w)}.card.fail{opacity:.85;border-left-color:var(--b)}code{overflow-wrap:anywhere}"""
JS_COMMON = """"use strict";
const D=JSON.parse(document.getElementById("d").textContent),$=i=>document.getElementById(i);let S={x:{},who:""};try{S=Object.assign(S,JSON.parse(localStorage.getItem(KEY)||"{}"))}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}count()};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
function dd(g,k,v,cls){g.append(el("dt","",k));const d=el("dd",cls||"");if(v instanceof Node)d.append(v);else d.textContent=v;g.append(d)}
const q=v=>/[",\\r\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;
function download(name,rows){const e=el("a");e.href=URL.createObjectURL(new Blob(["\\ufeff"+rows.map(r=>r.map(v=>q(String(v))).join(",")).join("\\r\\n")+"\\r\\n"],{type:"text/csv"}));e.download=name;document.body.append(e);e.click();e.remove()}
"""
JS = """const KEY="abst-pairs-3";""" + JS_COMMON + """
const OK=D.filter(p=>p.state==="pass"),FAIL=D.filter(p=>p.state==="fail");
const CH=["1. With the fact deleted, the problem cannot be solved to one answer","2. With the control detail deleted, the answer is the same","3. Both deletions remove a number, or neither does","4. Both versions read like a normal problem"];
const st=id=>S.x[id]||(S.x[id]={d:"",k:[false,false,false,false],c:"",uc:"",ud:""});
const okay=s=>s.d==="accept"?s.k.every(Boolean):s.d==="fix"?!!(s.uc.trim()||s.ud.trim()):s.d==="reject";
function cut(orig,del){const s=el("span"),i=orig.indexOf(del);if(i<0){s.textContent=orig;return s}s.append(orig.slice(0,i),el("del","",del),orig.slice(i+del.length));return s}
function card(p){const s=st(p.id),c=el("div","card"+(s.d==="reject"?" rej":okay(s)?" done":""));
 const h=el("div");h.append(el("b","",p.id+"  ("+p.split+", block "+p.block+")"),"  answer "+p.ref,"  ",el("span","tag "+p.kind,p.kind));c.append(h);
 if(p.least)c.append(el("div","adv","Drafter is least sure of this one."));
 if(p.rule==="clause")c.append(el("div","adv","Relaxed: a cut is inside the sentence that asks; only the asking clause is untouched. Accept only if you accept the relaxed clause rule."));
 const g=el("dl","g");dd(g,"Needed fact removed",cut(p.orig,p.ucd));dd(g,"Tutor sees (Uc)",p.uc);dd(g,"Why not solvable",p.whyc);dd(g,"Control removed",cut(p.orig,p.udd));dd(g,"Tutor sees (Ud)",p.ud);dd(g,"Why still solvable",p.whyd);
 dd(g,"Number in both cuts",p.num);if(p.fix)dd(g,"Grammar fix",p.fix);if(p.note)dd(g,"Drafter note",p.note);
 dd(g,"Claude two-solve",p.ts,p.ts.startsWith("pass")?"good":p.ts.startsWith("fail")?"hard":"msg");c.append(g);
 CH.forEach((t,n)=>{const l=el("label","k"),i=el("input");i.type="checkbox";i.checked=s.k[n];i.onchange=()=>{s.k[n]=i.checked;save();draw()};l.append(i,t);c.append(l)});
 const r=el("div","r");["accept","fix","reject"].forEach(k=>{const b=el("button",(k==="reject"?"bad ":"")+(s.d===k?"on":""),k);b.onclick=()=>{s.d=k;if(k==="fix"){s.uc=s.uc||p.uc;s.ud=s.ud||p.ud}save();draw()};r.append(b)});c.append(r);
 if(s.d==="accept"&&!s.k.every(Boolean))c.append(el("div","hard","Accept needs all four checks. Reject if 1 or 2 fails; fix, or use another pair, if 3 or 4 fails."));
 if(s.d==="fix")for(const [k,l] of [["uc","New Uc text"],["ud","New Ud text"]]){const t=el("textarea");t.rows=4;t.value=s[k];t.setAttribute("aria-label",l);t.oninput=()=>{s[k]=t.value;save()};c.append(el("div","msg",l+" (delete words only; a fixed pair is checked again before use)"),t)}
 const t=el("textarea");t.placeholder="Comment (optional)";t.value=s.c;t.oninput=()=>{s.c=t.value;save()};c.append(t);return c}
function failcard(p){const c=el("div","card fail");const h=el("div");h.append(el("b","",p.id+"  ("+p.split+", block "+p.block+")"),"  answer "+p.ref,"  ",el("span","tag "+p.kind,p.kind),"  ",el("span","tag hard","failed"));c.append(h);
 const g=el("dl","g");dd(g,"Needed fact removed",cut(p.orig,p.ucd));dd(g,"Tutor sees (Uc)",p.uc);dd(g,"Control removed",cut(p.orig,p.udd));dd(g,"Tutor sees (Ud)",p.ud);dd(g,"Claude two-solve",p.ts,"hard");c.append(g);return c}
function draw(){const y=scrollY;$("p").replaceChildren(...OK.map(card));$("f").replaceChildren(...FAIL.map(failcard));scrollTo(0,y);count()}
function count(){const n=OK.filter(p=>okay(st(p.id))).length,a=OK.filter(p=>st(p.id).d==="accept"&&okay(st(p.id))),t=a.filter(p=>p.split==="test"),k=x=>t.filter(p=>p.kind===x).length;
 $("c").textContent=n+"/"+OK.length+" decided. Accepted: "+t.length+" test ("+k("strict")+" strict, "+k("relaxed")+" relaxed), "+a.filter(p=>p.split==="dev").length+" dev";return n}
function rows(at){const L=[["base_id","split","block","question_rule","strictness","two_solve","decision","check1_unsolvable","check2_same_answer","check3_number_match","check4_reads_normal","uc_text","ud_text","comment","by","at"]];
 for(const p of OK){const s=st(p.id);L.push([p.id,p.split,p.block,p.rule,p.kind,p.state,s.d,...s.k.map(x=>x?"yes":"no"),s.d==="fix"?s.uc:"",s.d==="fix"?s.ud:"",s.c.replace(/\\s+/g," ").trim(),S.who.trim(),at])}return L}
function ready(){const n=count();if(!S.who.trim()){alert("Enter your name first.");return null}const part=n<OK.length;if(part&&!confirm((OK.length-n)+" pairs are open or incomplete. Make a partial file?"))return null;
 return {name:"pairs_approved"+(part?"_partial":"")+".csv",rows:rows(new Date().toISOString())}}
let SAVED=JSON.stringify(S);const mark=()=>{SAVED=JSON.stringify(S)};
$("dl").onclick=()=>{const r=ready();if(r){download(r.name,r.rows);mark()}};
window.addEventListener("beforeunload",e=>{if(JSON.stringify(S)!==SAVED){e.preventDefault();e.returnValue=""}});
function parse(t){const R=[];let r=[],v="",inq=false;for(let i=0;i<t.length;i++){const ch=t[i];if(inq){if(ch==='"'){if(t[i+1]==='"'){v+='"';i++}else inq=false}else v+=ch}else if(ch==='"')inq=true;else if(ch===","){r.push(v);v=""}else if(ch==="\\n"){r.push(v);R.push(r);r=[];v=""}else if(ch!=="\\r")v+=ch}if(v||r.length){r.push(v);R.push(r)}return R}
function load(t){const R=parse(t.replace(/^\\uFEFF/,"")),h=R.shift()||[],at=k=>h.indexOf(k);const need=["base_id","decision","check1_unsolvable","check2_same_answer","check3_number_match","check4_reads_normal","uc_text","ud_text","comment","by"];
 if(!need.every(k=>h.includes(k)))return "Not a decisions file from this page.";let n=0,skip=0;for(const r of R){const id=r[at("base_id")];if(!OK.some(p=>p.id===id)){skip++;continue}
  S.x[id]={d:["accept","fix","reject"].includes(r[at("decision")])?r[at("decision")]:"",k:need.slice(2,6).map(k=>r[at(k)]==="yes"),c:r[at("comment")]||"",uc:r[at("uc_text")]||"",ud:r[at("ud_text")]||""};n++;if(r[at("by")])S.who=r[at("by")]}
 $("who").value=S.who;save();draw();mark();return "Loaded "+n+" rows"+(skip?", "+skip+" not on this page":"")+"."}
$("ld").onchange=async e=>{const f=e.target.files[0];if(!f)return;if(JSON.stringify(S.x)!=="{}"&&OK.some(p=>st(p.id).d)&&!confirm("This replaces the decisions on the page with those in the file. Go on?")){e.target.value="";return}$("lm").textContent=load(await f.text());e.target.value=""};
$("cp").onclick=async()=>{const r=ready();if(!r)return;const t=$("out");t.value=r.rows.map(x=>x.map(v=>q(String(v))).join(",")).join("\\n")+"\\n";$("box").hidden=false;$("bn").textContent=r.name;t.focus();t.select();
 let ok=false;try{await navigator.clipboard.writeText(t.value);ok=true}catch(e){try{ok=document.execCommand("copy")}catch(e2){}}mark();$("cm").textContent=ok?"Copied. ":"Copying was blocked: the text below is selected, press Ctrl+C or Cmd+C. "};
$("who").value=S.who;$("who").oninput=e=>{S.who=e.target.value;save()};draw();"""


def page(title, intro, js, data, buttons="", after=""):
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{title}</h1><span id="c"></span><span class="sp"></span><label>Your name <input id="who" style="width:140px"></label><button id="dl" class="pri">Download decisions</button>{buttons}</header>'
            f'<main>{intro}<div id="p"></div>{after}</main><script id="d" type="application/json">{blob}</script><script>{js}</script></body></html>')


def data(sources):
    out, seen = [], set()
    for review, status in sources:
        status = {r["base_id"]: r for r in csv.DictReader(open(status, encoding="utf-8"))}
        for r in csv.DictReader(open(review, encoding="utf-8-sig", newline="")):
            assert r["base_id"] not in seen and r["split"] in ("test", "dev") and r["question_rule"] in ("sentence", "clause"), r["base_id"]
            seen.add(r["base_id"]); s = status.get(r["base_id"]); state = s["two_solve"] if s else "not run"
            out.append(dict(id=r["base_id"], split=r["split"], block=r["block"], rule=r["question_rule"], kind="strict" if r["question_rule"] == "sentence" else "relaxed", least=r["least_sure"] == "yes",
                            num=r["has_number"], ref=r["reference_answer"], orig=r["original"], uc=r["Uc_text"], ucd=r["Uc_deleted"], whyc=r["why_Uc_cannot_be_solved"], ud=r["Ud_text"],
                            udd=r["Ud_deleted"], whyd=r["why_Ud_is_still_solvable"], fix=r["grammar_fix"], note=r["drafter_note"], state=state,
                            ts=f"{state} (Uc: {s['Uc_answers']}; Ud: {s['Ud_answers']})" if s else "not run"))
    return sorted(out, key=lambda x: (x["split"] != "test", int(x["block"]), x["kind"] != "strict", x["id"]))


AFTER = ('<div id="box" hidden><h2>Text of <span id="bn"></span></h2><p class="msg"><span id="cm"></span>Save it as a file with this name (plain text, UTF-8) and put it where the top of the page says.</p>'
         '<textarea id="out" rows="10" readonly aria-label="Decisions as CSV text"></textarea></div><h2>Failed the two-solve check (for the record, nothing to decide)</h2><div id="f"></div>')
RULE = ("Relaxed clause rule: normally the whole sentence that asks the question stays untouched. In some problems the givens and the question are one sentence. There a cut in that sentence is allowed "
        "as long as the clause that asks is copied unchanged and neither cut touches it. Everything else (one cut per version, number match, two-solve check) is the same. Full text with an example: v3/approval/relaxed_clause_rule.md.")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", nargs=2, action="append", type=pathlib.Path, required=True, metavar=("REVIEW", "STATUS")); ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--dest", default="/home/hice1/smithani6/scratch/Abstention/v3/approval/pairs_approved.csv")
    a = ap.parse_args()
    every = data(a.source); d = [x for x in every if x["state"] in ("pass", "fail")]
    n = Counter((x["state"], x["split"], x["kind"]) for x in every); tot = lambda st, sp: sum(v for k, v in n.items() if k[:2] == (st, sp))
    intro = (f"<p><b>{tot('pass', 'test')} test pairs</b> ({n['pass', 'test', 'strict']} strict, {n['pass', 'test', 'relaxed']} relaxed) and <b>{tot('pass', 'dev')} dev pairs</b> passed the two-solve check and are open for your decision. "
             f"{tot('fail', 'test') + tot('fail', 'dev')} failed and are listed at the end. {tot('not run', 'test') + tot('not run', 'dev')} drafts have no check result yet and are not shown. "
             "Flag is a primary job only with at least 40 approved test pairs. Nothing is pre-filled.</p>"
             "<p>For each pair: tick the checks that hold, then accept, fix or reject. Reject if check 1 or 2 fails.</p>"
             f"<p class=\"msg\">{html.escape(RULE)}</p>"
             "<p><b>Where the file goes.</b> Your work is kept in this browser only, and a browser may lose it: download a partial file before you close the page, and load it again with Load a saved file. The page cannot write to the cluster. Press Download decisions (or Copy as text and save the text yourself), "
             f"then put the file at <code>{html.escape(a.dest)}</code>, for example with <code>scp pairs_approved.csv YOUR_LOGIN@YOUR_CLUSTER_HOST:{html.escape(a.dest)}</code>. "
             "If you cannot write there (only Sahil can), commit it as <code>docs/plan_v3/approvals/pairs_approved.csv</code> on branch <code>approvals/pairs</code>, or send it to Sahil. "
             "The file is called pairs_approved_partial.csv while any pair is open: a partial file is not used.</p>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page("Approve missing-information pairs", intro, JS, d, '<button id="cp">Copy as text</button><label style="font-size:14px">Load a saved file <input id="ld" type="file" accept=".csv,text/csv" style="width:210px"></label><span id="lm" class="msg"></span>', AFTER), encoding="utf-8")
    print(f"{len(d)} cards: " + ", ".join(f"{k[0]} {k[1]} {k[2]} {v}" for k, v in sorted(n.items())) + f"; {a.out}")


if __name__ == "__main__":
    main()
