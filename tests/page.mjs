// Browser test of the page. Usage: node tests/page.mjs URL  (needs puppeteer-core and a Chrome binary)
import puppeteer from 'puppeteer-core';
const url = process.argv[2] || 'http://localhost:8123/';
const b = await puppeteer.launch({ executablePath: process.env.CHROME || '/usr/bin/google-chrome', args: ['--no-sandbox'], headless: 'new' });
let fails = 0; const ok = (c, m) => { console.log((c ? '  ok   ' : '  FAIL ') + m); if (!c) fails++; };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
for (const [name, w, h] of [['desktop', 1280, 900], ['mobile', 390, 800], ['narrow 320', 320, 700]]) {
  const p = await b.newPage(); await p.setViewport({ width: w, height: h });
  const errs = []; p.on('pageerror', (e) => errs.push(String(e))); p.on('console', (m) => m.type() === 'error' && errs.push(m.text()));
  p.on('requestfailed', (r) => errs.push('request failed ' + r.url()));
  await p.goto(url, { waitUntil: 'networkidle0' });
  console.log(name);
  ok(errs.length === 0, 'no console errors ' + errs.join('|'));
  ok((await p.$$eval('#prompts button', (r) => r.length)) === 4, 'four prompt buttons');
  ok((await p.$$eval('#lanes .lane', (r) => r.length)) === 3, 'three lanes');
  ok((await p.$$eval('#qt tbody tr', (r) => r.length)) === 3, 'quantisation table has 3 rows');
  ok((await p.$$eval('#ledger dd', (r) => r.length)) === 4 && (await p.$eval('#ledger', (e) => e.textContent)).includes('KV cache'), 'ledger filled from data');
  ok((await p.$eval('#hero-text', (e) => e.textContent)).length > 100, 'hero recording loaded');
  ok((await p.$eval('#q-note', (e) => e.textContent)).length > 100, 'quant note filled');
  // slider
  await p.$eval('#c-r', (e) => { e.value = 5; e.dispatchEvent(new Event('input')); });
  ok((await p.$eval('#c-n', (e) => e.textContent)) === '255', 'slider moves chart to 255');
  const px = await p.$eval('#chart', (c) => { const d = c.getContext('2d').getImageData(0, 0, c.width, c.height).data; let n = 0; for (let i = 3; i < d.length; i += 4) if (d[i]) n++; return n; });
  ok(px > 3000, 'chart has drawn pixels (' + px + ')');
  // race
  await p.select('#speed', '10'); await p.click('#go'); await sleep(2500);
  const n = +(await p.$eval('.lane [data-k=n]', (e) => e.textContent)); ok(n > 5, 'race produces tokens (' + n + ')');
  await sleep(5000);
  const nd = await p.$$eval('.tk u', (u) => u.length); ok(nd > 0, 'diverging tokens are underlined (' + nd + ')');
  await p.click('#prompts button:nth-child(2)'); ok((await p.$eval('#prompts button:nth-child(2)', (e) => e.getAttribute('aria-pressed'))) === 'true', 'prompt button toggles pressed state');
  await p.click('#go'); await sleep(300); await p.click('#pause'); const frozen = await p.$eval('.lane [data-k=n]', (e) => e.textContent); await sleep(500); ok(frozen === (await p.$eval('.lane [data-k=n]', (e) => e.textContent)), 'pause freezes the replay');
  const tbl = await p.$eval('#qt', (t) => { const w = t.parentElement; return [t.scrollWidth, w.clientWidth, [...t.querySelectorAll('td')].every((c) => getComputedStyle(c).whiteSpace === 'nowrap')]; }); ok(tbl[2], 'quant table cells do not wrap (scrolls inside its box when narrow)');
  ok(!(await p.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1)), 'no horizontal overflow');
  const bad = await p.evaluate(() => { const W = document.documentElement.clientWidth; const out = []; for (const e of document.querySelectorAll('main *, header *, footer *, section *')) { if (e.closest('.tblwrap')) continue; const r = e.getBoundingClientRect(); if (r.width && (r.right > W + 1 || r.left < -1)) out.push(e.tagName + '.' + e.className + ' ' + Math.round(r.right)); } return out.slice(0, 5); });
  ok(bad.length === 0, 'every element inside viewport ' + bad.join(', '));
  const q = await b.newPage(); await q.setViewport({ width: w, height: h });
  await q.goto(url + '#proof', { waitUntil: 'networkidle0' }); await sleep(600);
  const pos = await q.evaluate(() => ({ t: document.querySelector('#proof h2').getBoundingClientRect().top, n: document.querySelector('.top').getBoundingClientRect().bottom }));
  ok(pos.t >= 0 && pos.t < 300, 'cold #proof deep link lands on the section (' + Math.round(pos.t) + ', bar ' + Math.round(pos.n) + ')');
  await q.close(); await p.close();
}
await b.close(); console.log(fails ? 'PAGE TEST FAILED' : 'PAGE TEST PASS'); process.exit(fails ? 1 : 0);
