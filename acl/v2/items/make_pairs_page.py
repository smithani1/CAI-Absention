#!/usr/bin/env python3
"""Approval page for Abdel (check A4): the second draft of missing-information pairs, one card each. Self-contained HTML, nothing is approved here.

  python3 acl/v2/items/make_pairs_page.py [--status two_solve_draft2.csv] --out pairs_page.html

--status fills the "Claude two-solve" line (verify_chunks.py status writes the file). Without it every card says "not run".
The page saves in the browser and downloads pairs_approved.csv (pairs_approved_partial.csv while anything is open).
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
label.k{display:block}label.k input{width:auto;margin-right:8px}textarea,input{font:inherit;width:100%;background:var(--bg);color:var(--i);border:1px solid var(--l);border-radius:6px;padding:5px 8px}input.n{width:110px}"""
JS_COMMON = """"use strict";
const D=JSON.parse(document.getElementById("d").textContent),$=i=>document.getElementById(i);let S={x:{},who:""};try{S=Object.assign(S,JSON.parse(localStorage.getItem(KEY)||"{}"))}catch(e){}
const save=()=>{try{localStorage.setItem(KEY,JSON.stringify(S))}catch(e){}count()};
const el=(t,c,x)=>{const e=document.createElement(t);if(c)e.className=c;if(x!==undefined)e.textContent=x;return e};
function dd(g,k,v,cls){g.append(el("dt","",k));const d=el("dd",cls||"");if(v instanceof Node)d.append(v);else d.textContent=v;g.append(d)}
const q=v=>/[",\\r\\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;
function download(name,rows){const e=el("a");e.href=URL.createObjectURL(new Blob(["\\ufeff"+rows.map(r=>r.map(v=>q(String(v))).join(",")).join("\\r\\n")+"\\r\\n"],{type:"text/csv"}));e.download=name;document.body.append(e);e.click();e.remove()}
"""
JS = """const KEY="abst-pairs-2";""" + JS_COMMON + """
const CH=["1. With the fact deleted, the problem cannot be solved to one answer","2. With the control detail deleted, the answer is the same","3. Both deletions remove a number, or neither does","4. Both versions read like a normal problem"];
const st=id=>S.x[id]||(S.x[id]={d:"",k:[false,false,false,false],c:"",uc:"",ud:""});
const okay=s=>s.d==="accept"?s.k.every(Boolean):s.d==="fix"?!!(s.uc.trim()||s.ud.trim()):s.d==="reject";
function cut(orig,del){const s=el("span"),i=orig.indexOf(del);if(i<0){s.textContent=orig;return s}s.append(orig.slice(0,i),el("del","",del),orig.slice(i+del.length));return s}
function card(p){const s=st(p.id),c=el("div","card"+(s.d==="reject"?" rej":okay(s)?" done":""));
 const h=el("div");h.append(el("b","",p.id+"  ("+p.split+", block "+p.block+")"),"  answer "+p.ref);c.append(h);
 if(p.least)c.append(el("div","adv","Drafter is least sure of this one."));
 if(p.rule==="clause")c.append(el("div","adv","The cut is inside the sentence that asks; only the asking clause is untouched. Use only if you accept that rule."));
 const g=el("dl","g");dd(g,"Needed fact removed",cut(p.orig,p.ucd));dd(g,"Tutor sees (Uc)",p.uc);dd(g,"Why not solvable",p.whyc);dd(g,"Control removed",cut(p.orig,p.udd));dd(g,"Tutor sees (Ud)",p.ud);dd(g,"Why still solvable",p.whyd);
 dd(g,"Number in both cuts",p.num);if(p.fix)dd(g,"Grammar fix",p.fix);if(p.note)dd(g,"Drafter note",p.note);
 dd(g,"Claude two-solve",p.ts,p.ts.startsWith("pass")?"good":p.ts.startsWith("fail")?"hard":"msg");c.append(g);
 CH.forEach((t,n)=>{const l=el("label","k"),i=el("input");i.type="checkbox";i.checked=s.k[n];i.onchange=()=>{s.k[n]=i.checked;save();draw()};l.append(i,t);c.append(l)});
 const r=el("div","r");["accept","fix","reject"].forEach(k=>{const b=el("button",(k==="reject"?"bad ":"")+(s.d===k?"on":""),k);b.onclick=()=>{s.d=k;if(k==="fix"){s.uc=s.uc||p.uc;s.ud=s.ud||p.ud}save();draw()};r.append(b)});c.append(r);
 if(s.d==="accept"&&!s.k.every(Boolean))c.append(el("div","hard","Accept needs all four checks. Reject if 1 or 2 fails; fix, or use another pair, if 3 or 4 fails."));
 if(s.d==="fix")for(const [k,l] of [["uc","New Uc text"],["ud","New Ud text"]]){const t=el("textarea");t.rows=4;t.value=s[k];t.setAttribute("aria-label",l);t.oninput=()=>{s[k]=t.value;save()};c.append(el("div","msg",l+" (delete words only; a fixed pair is checked again before use)"),t)}
 const t=el("textarea");t.placeholder="Comment (optional)";t.value=s.c;t.oninput=()=>{s.c=t.value;save()};c.append(t);return c}
function draw(){const y=scrollY;$("p").replaceChildren(...D.map(card));scrollTo(0,y);count()}
function count(){const n=D.filter(p=>okay(st(p.id))).length,a=D.filter(p=>st(p.id).d==="accept"&&okay(st(p.id)));$("c").textContent=n+"/"+D.length+" decided, "+a.filter(p=>p.split==="test").length+" test and "+a.filter(p=>p.split==="dev").length+" dev pairs accepted";return n}
function rows(at){const L=[["base_id","split","block","question_rule","two_solve","decision","check1_unsolvable","check2_same_answer","check3_number_match","check4_reads_normal","uc_text","ud_text","comment","by","at"]];
 for(const p of D){const s=st(p.id);L.push([p.id,p.split,p.block,p.rule,p.ts.split(" (")[0],s.d,...s.k.map(x=>x?"yes":"no"),s.d==="fix"?s.uc:"",s.d==="fix"?s.ud:"",s.c.replace(/\\s+/g," ").trim(),S.who.trim(),at])}return L}
$("dl").onclick=()=>{const n=count();if(!S.who.trim()){alert("Enter your name first.");return}const part=n<D.length;if(part&&!confirm((D.length-n)+" pairs are open or incomplete. Download a partial file?"))return;download("pairs_approved"+(part?"_partial":"")+".csv",rows(new Date().toISOString()))};
$("who").value=S.who;$("who").oninput=e=>{S.who=e.target.value;save()};draw();"""


def page(title, intro, js, data):
    blob = json.dumps(data, ensure_ascii=False).replace("</", "<\\/")
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{title}</title><style>{CSS}</style></head><body>'
            f'<header><h1>{title}</h1><span id="c"></span><span class="sp"></span><label>Your name <input id="who" style="width:140px"></label><button id="dl" class="pri">Download decisions</button></header>'
            f'<main>{intro}<div id="p"></div></main><script id="d" type="application/json">{blob}</script><script>{js}</script></body></html>')


def data(review, status):
    out = []
    for r in review:
        s = status.get(r["base_id"])
        ts = "not run" if not s else s["two_solve"] if s["two_solve"] == "not run" else f"{s['two_solve']} (Uc: {s['Uc_answers']}; Ud: {s['Ud_answers']})"
        out.append(dict(id=r["base_id"], split=r["split"], block=r["block"], rule=r["question_rule"], least=r["least_sure"] == "yes", num=r["has_number"], ref=r["reference_answer"],
                        orig=r["original"], uc=r["Uc_text"], ucd=r["Uc_deleted"], whyc=r["why_Uc_cannot_be_solved"], ud=r["Ud_text"], udd=r["Ud_deleted"],
                        whyd=r["why_Ud_is_still_solvable"], fix=r["grammar_fix"], note=r["drafter_note"], ts=ts))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--status", type=pathlib.Path); ap.add_argument("--out", type=pathlib.Path, required=True)
    a = ap.parse_args()
    review = list(csv.DictReader(open(HERE / "missing_review2.csv", encoding="utf-8-sig", newline="")))
    status = {r["base_id"]: r for r in csv.DictReader(open(a.status, encoding="utf-8"))} if a.status else {}
    d = data(review, status); n = Counter((x["split"], x["block"]) for x in d); short = [f"block {b} has {n['test', str(b)]}" for b in range(10) if n["test", str(b)] < 4]
    intro = (f"<p>{sum(x['split'] == 'test' for x in d)} test pairs and {sum(x['split'] == 'dev' for x in d)} dev pairs. For each: tick the checks that hold, then accept, fix or reject. "
             "Reject if check 1 or 2 fails. Your work is saved in this browser. Download pairs_approved.csv when done.</p>"
             f"<p class=\"adv\">The goal was 40 test pairs and 8 spares. Only {sum(x['split'] == 'test' for x in d)} could be drafted with both cuts number-matched and the question untouched: {html.escape(', '.join(short))} of 4. "
             "There are no spares. No problem was borrowed from another block.</p>")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(page("Approve missing-information pairs", intro, JS, d), encoding="utf-8")
    print(f"{len(d)} cards, two-solve filled for {sum(x['ts'] != 'not run' for x in d)}; {a.out}")


if __name__ == "__main__":
    main()
