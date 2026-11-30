// Headless Chrome test of the pairs page, counts only. node acl/v2/tests/pairs_page_chrome.mjs PAGE.html EMPTY_DIR   (Chrome: /usr/bin/google-chrome)
import { spawn } from "node:child_process"; import fs from "node:fs"; import path from "node:path"; import assert from "node:assert";
const [page, dir] = process.argv.slice(2).map(p => path.resolve(p)); fs.mkdirSync(dir + "/dl", { recursive: true });
const ch = spawn("/usr/bin/google-chrome", ["--headless=new", "--no-sandbox", "--disable-gpu", "--remote-debugging-port=0", "--user-data-dir=" + dir + "/prof", "about:blank"], { stdio: ["ignore", "ignore", "pipe"] });
const ws = await new Promise((ok, no) => { let b = ""; ch.stderr.on("data", d => { b += d; const m = b.match(/ws:\/\/\S+/); if (m) ok(m[0]) }); setTimeout(() => no(Error(b)), 30000) });
const base = ws.replace("ws://", "http://").replace(/\/devtools.*/, ""); let id = 0; const wait = new Map(), dialogs = []; let answer = true;
const tab = (await (await fetch(base + "/json")).json()).find(t => t.type === "page"); const s = new WebSocket(tab.webSocketDebuggerUrl); await new Promise(r => s.onopen = r);
const send = (method, params = {}) => new Promise((ok, no) => { const i = ++id; wait.set(i, [ok, no]); s.send(JSON.stringify({ id: i, method, params })) });
const errors = [];
s.onmessage = e => { const m = JSON.parse(e.data); if (m.id) { const [ok, no] = wait.get(m.id); m.error ? no(Error(m.error.message)) : ok(m.result) }
  else if (m.method === "Page.javascriptDialogOpening") { dialogs.push(m.params.type + ": " + m.params.message); send("Page.handleJavaScriptDialog", { accept: answer }) }
  else if (m.method === "Runtime.exceptionThrown") errors.push(m.params.exceptionDetails.text) };
const ev = async x => { const r = await send("Runtime.evaluate", { expression: x, awaitPromise: true, returnByValue: true }); if (r.exceptionDetails) throw Error(JSON.stringify(r.exceptionDetails)); return r.result.value };
const sleep = ms => new Promise(r => setTimeout(r, ms)); const go = async () => { await send("Page.navigate", { url: "file://" + page }); await sleep(800) };
try {
  await send("Page.enable"); await send("DOM.enable"); await send("Runtime.enable"); await send("Browser.setDownloadBehavior", { behavior: "allow", downloadPath: dir + "/dl" });
  await go(); const n = await ev("[OK.length,FAIL.length,D.length]");
  assert.equal(n[0] + n[1], n[2]); assert.equal(await ev("document.querySelectorAll('#p .card').length"), n[0]); assert.equal(await ev("document.querySelectorAll('#f .card').length"), n[1]);
  assert.equal(await ev("document.querySelectorAll('#f button,#f input,#f textarea').length"), 0);                                 // failed ones: nothing to decide
  assert.equal(await ev("document.querySelectorAll('#p button.on,#p input:checked').length"), 0);                                  // nothing pre-filled
  assert.equal(await ev("[...document.querySelectorAll('#p textarea,#who')].filter(x=>x.value).length"), 0);
  assert.equal(await ev("document.querySelectorAll('#p .tag.strict,#p .tag.relaxed').length"), n[0]);
  await ev("$('dl').click()"); assert.match(dialogs.pop(), /name/); await sleep(300); assert.equal(fs.readdirSync(dir + "/dl").length, 0);
  const setname = `(()=>{const w=$("who");w.value="Tester, A";w.oninput({target:w})})()`; await ev(setname);
  answer = false; await ev("$('dl').click()"); assert.match(dialogs.pop(), /open/); await sleep(300); assert.equal(fs.readdirSync(dir + "/dl").length, 0);
  // accept all four checks on the first card, accept without checks on the second, fix on the third, reject with a tricky comment on the fourth
  const btn = (i, t) => `[...document.querySelectorAll('#p .card')[${i}].querySelectorAll('button')].find(b=>b.textContent==='${t}').click()`;
  for (let k = 0; k < 4; k++) await ev(`document.querySelectorAll('#p .card')[0].querySelectorAll('input[type=checkbox]')[${k}].click()`);
  await ev(btn(0, "accept")); await ev(btn(1, "accept")); await ev(btn(2, "fix")); await ev(btn(3, "reject"));
  await ev(`(()=>{const t=[...document.querySelectorAll('#p .card')[3].querySelectorAll('textarea')].pop();t.value='says "x, y"\\nsecond line';t.oninput()})()`);
  assert.equal(await ev("count()"), 3);                                                                                             // card 2 is incomplete
  assert.equal(await ev("JSON.stringify(S)!==SAVED"), true);                                                                        // the page warns before it is closed
  answer = true; await ev("$('dl').click()"); await sleep(1200); assert.deepEqual(fs.readdirSync(dir + "/dl"), ["pairs_approved_partial.csv"]);
  // the browser may lose its storage: after a reload with storage emptied, the downloaded partial file restores everything
  assert.equal(await ev("JSON.stringify(S)!==SAVED"), false); const want = await ev("JSON.stringify(OK.map(p=>[p.id,st(p.id)]))");
  await ev("localStorage.clear()"); await go(); assert.equal(await ev("count()"), 0);
  const doc = (await send("DOM.getDocument")).root.nodeId, inp = (await send("DOM.querySelector", { nodeId: doc, selector: "#ld" })).nodeId;
  await send("DOM.setFileInputFiles", { nodeId: inp, files: [dir + "/dl/pairs_approved_partial.csv"] }); await sleep(600);
  assert.equal(await ev("$('who').value"), "Tester, A"); assert.equal((await ev("JSON.stringify(OK.map(p=>[p.id,st(p.id)]))")).replace("\\nsecond", " second"), want.replace("\\nsecond", " second"));
  assert.equal(await ev("count()"), 3); assert.match(await ev("load('a,b\\n1,2')"), /Not a decisions/); assert.equal(await ev("count()"), 3);
  await send("Browser.grantPermissions", { permissions: ["clipboardReadWrite", "clipboardSanitizedWrite"] });
  const box = await ev("(()=>{$('cp').scrollIntoView();const b=$('cp').getBoundingClientRect();return [b.x+b.width/2,b.y+b.height/2]})()");
  for (const type of ["mousePressed", "mouseReleased"]) await send("Input.dispatchMouseEvent", { type, x: box[0], y: box[1], button: "left", clickCount: 1 });
  await sleep(700); assert.equal(await ev("$('box').hidden"), false);
  assert.equal(await ev("$('out').value.trim().split('\\n').length"), n[0] + 1); const msg = await ev("$('cm').textContent"); assert.ok(msg.length > 5);
  const plain = t => t.replace(/^\uFEFF/, "").replace(/\r/g, "").replace(/\d{4}-\d\d-\d\dT[\d:.]+Z/g, "T");
  assert.equal(plain(await ev("$('out').value")), plain(fs.readFileSync(dir + "/dl/pairs_approved_partial.csv", "utf8")));          // copied text = downloaded file
  // finish every card with the first four checks: the full name appears
  for (let i = 0; i < n[0]; i++) { await ev(`OK.slice(${i},${i + 1}).forEach(p=>{const s=st(p.id);if(!okay(s)){s.d="accept";s.k=[true,true,true,true]}});save();draw()`) }
  await ev("$('dl').click()"); await sleep(1200); assert.deepEqual(fs.readdirSync(dir + "/dl").sort(), ["pairs_approved.csv", "pairs_approved_partial.csv"]);
  assert.deepEqual(errors, []); console.log(`pairs page: ok (${n[0]} cards, ${n[1]} failed listed; copy: "${msg.trim().slice(0, 20)}")`);
} finally { ch.kill() }
