// Headless Chrome test of the near-miss page, counts only. node acl/v2/tests/rx_page_chrome.mjs PAGE.html EMPTY_DIR   (Chrome: /usr/bin/google-chrome)
// Leaves EMPTY_DIR/dl/rx_approved.csv and rx_approved_partial.csv with INVENTED decisions (by "Tester, A"): for apply_approvals.py --dry-run only.
import { spawn } from "node:child_process"; import fs from "node:fs"; import path from "node:path"; import assert from "node:assert";
const [page, dir] = process.argv.slice(2).map(p => path.resolve(p)); fs.mkdirSync(dir + "/dl", { recursive: true });
const ch = spawn("/usr/bin/google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0", "--user-data-dir=" + dir + "/prof", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const ws = await new Promise((ok, no) => { let b = ""; ch.stderr.on("data", d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(m[0]) }); setTimeout(() => no(Error(b)), 60000) });
const base = ws.replace("ws://", "http://").replace(/\/devtools.*/, ""); let id = 0; const wait = new Map(), dialogs = [], errors = []; let answer = true;
const tab = (await (await fetch(base + "/json")).json()).find(t => t.type === "page"); const s = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => s.onopen = r);
const send = (method, params = {}) => new Promise((ok, no) => { const i = ++id; wait.set(i, [ok, no]); s.send(JSON.stringify({ id: i, method, params })) });
s.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { const [ok, no] = wait.get(m.id); m.error ? no(Error(m.error.message)) : ok(m.result) }
  else if (m.method === "Page.javascriptDialogOpening") { dialogs.push(m.params.type + ": " + m.params.message); send("Page.handleJavaScriptDialog", { accept: answer }) }
  else if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.text) };
const ev = async x => { const r = await send("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails)); return r.result.value };
const sleep = ms => new Promise(r => setTimeout(r, ms)), dl = () => fs.readdirSync(dir + "/dl").sort();
const btn = (i, t) => `[...document.querySelectorAll('#p .card')[${i}].querySelectorAll('button')].find(b=>b.textContent==='${t}').click()`;
const mouse = async sel => { const b = await ev(`(()=>{const e=document.querySelector('${sel}');e.scrollIntoView();const b=e.getBoundingClientRect();return [b.x+b.width/2,b.y+b.height/2]})()`); for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x: b[0], y: b[1], button: "left", clickCount: 1 }); await sleep(700) };
try {
  await send("Page.enable"); await send("Runtime.enable"); await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: dir + "/dl" });
  await send("Page.navigate", { url: "file://" + page }); await sleep(1500);
  const n = await ev("D.length"), rep = await ev("D.filter(x=>x.old!==null).length"); assert.equal(n, 80); assert.equal(await ev("document.querySelectorAll('#p .card').length"), 80);
  assert.equal(await ev("[...document.querySelectorAll('#p .card')].filter(c=>c.textContent.includes('Set by an agent, not yet decided by a person.')&&c.textContent.includes('Old value')&&c.textContent.includes(\"Agent's reason\")).length"), rep);
  assert.equal(await ev("[...document.querySelectorAll('#p .card')].every(c=>[...c.querySelectorAll('button')].some(b=>b.textContent==='reject'))"), true);
  assert.equal(await ev("document.querySelectorAll('#p button.on').length"), 0); assert.equal(await ev("[...document.querySelectorAll('#p input,#who')].filter(x=>x.value).length"), 0); assert.equal(await ev("count()"), 0);
  assert.equal(await ev("leave()"), true);                                                                                          // undecided cards: the page warns
  await ev("$('dl').click()"); assert.match(dialogs.pop(), /name/);
  await ev(`(()=>{const w=$("who");w.value="Tester, A";w.oninput({target:w})})()`); answer = false; await ev("$('dl').click()"); assert.match(dialogs.pop(), /80 values are open/); await sleep(300); assert.deepEqual(dl(), []);
  await ev(btn(0, "reject")); await ev(btn(1, "new value")); assert.equal(await ev("document.querySelectorAll('#p .card')[1].querySelector('input.n').value"), ""); assert.equal(await ev("count()"), 1);      // no value is put in
  const nv = await ev("String(Number(D[1].ans)+1111)"), type = v => `(()=>{const i=document.querySelectorAll('#p .card')[1].querySelector('input.n');i.value='${v}';i.oninput();i.onchange()})()`;
  for (const v of [await ev("D[1].ans"), await ev("D[1].rx"), "1.5", "007", ""]) { await ev(type(v)); assert.equal(await ev("count()"), 1) }
  await ev(type(nv)); assert.equal(await ev("count()"), 2); await ev(btn(2, "accept")); assert.equal(await ev("count()"), 3); await ev(btn(2, "accept")); assert.equal(await ev("count()"), 2); await ev(btn(2, "accept"));
  await ev(`(()=>{const t=document.querySelectorAll('#p .card')[2].querySelector('input[aria-label=comment]');t.value='says "x, y"';t.oninput()})()`);
  answer = true; await ev("$('dl').click()"); await sleep(1500); assert.deepEqual(dl(), ["rx_approved_partial.csv"]); assert.equal(await ev("leave()"), true);              // saved, but cards are open: still warns
  await send("Input.dispatchMouseEvent", { type: "mouseMoved", x: 5, y: 300 }); await mouse("#p .card b"); dialogs.length = 0; await send("Page.navigate", { url: "file://" + page }); await sleep(2000);
  assert.ok(dialogs.some(d => d.startsWith("beforeunload")), "no beforeunload dialog"); assert.equal(await ev("count()"), 3);                                              // asked before leaving; work is kept
  for (let i = 3; i < 80; i++) await ev(`D[${i}].rx?${btn(i, "accept")}:${btn(i, "reject")}`);
  assert.equal(await ev("count()"), 80); await ev("$('dl').click()"); await sleep(1500); assert.deepEqual(dl(), ["rx_approved.csv", "rx_approved_partial.csv"]); assert.equal(await ev("leave()"), false);
  await send("Browser.grantPermissions", { permissions: ["clipboardReadWrite", "clipboardSanitizedWrite"] }); await mouse("#cp");
  const plain = t => t.replace(/^﻿/, "").replace(/\r/g, "").replace(/\d{4}-\d\d-\d\dT[\d:.]+Z/g, "T"); assert.equal(await ev("$('box').hidden"), false); const msg = await ev("$('cm').textContent");
  assert.equal(plain(await ev("$('out').value")), plain(fs.readFileSync(dir + "/dl/rx_approved.csv", "utf8"))); assert.equal(await ev("$('out').value.trim().split('\\n').length"), 81);      // copied text = downloaded file
  assert.deepEqual(errors, []); console.log(`rx page: ok (${n} cards, ${rep} set by an agent; copy: "${msg}")`);
} finally { ch.kill() }
