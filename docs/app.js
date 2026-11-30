const $ = (s) => document.querySelector(s);
const css = (v) => getComputedStyle(document.documentElement).getPropertyValue(v).trim();
const COL = { f32: css('--f32'), q8: css('--q8'), q4: css('--q4') };
const INK = css('--ink'), MUTE = css('--mute'), RULE = css('--rule');
const NAME = { f32: 'fp32', q8: 'int8', q4: 'int4' };
const REDUCED = matchMedia('(prefers-reduced-motion: reduce)').matches;

const load = async (u) => {
  const r = await fetch(u);
  if (!r.ok) throw new Error('could not load ' + u);
  return r.json();
};

// Small DOM helper: text is always set with textContent, never parsed as HTML.
function el(tag, props = {}, ...kids) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(props)) {
    if (k === 'text') e.textContent = v;
    else if (k === 'class') e.className = v;
    else if (k === 'style') e.style.cssText = v;
    else e.setAttribute(k, v);
  }
  for (const kid of kids) if (kid) e.append(kid);
  return e;
}

function tokenNodes(run, ref, from, to, isLane) {
  const out = [];
  for (let i = from; i < to; i++) {
    const [piece, fromPrompt] = run.tokens[i];
    if (fromPrompt) out.push(el('i', { text: piece }));
    else if (isLane && ref && run.ids[i] !== ref[i]) out.push(el('u', { text: piece }));
    else out.push(document.createTextNode(piece));
  }
  return out;
}

/* ---------- numbers shown in text, all computed from the data files ---------- */
function ledger(bench, quant) {
  const d = Object.fromEntries(bench.decode.map((x) => [x.quant, x]));
  const m = Object.fromEntries(quant.models.map((x) => [x.quant, x]));
  const last = bench.context[bench.context.length - 1];
  const rel = (k) => (d[k].tokens_per_sec / d.f32.tokens_per_sec).toFixed(1) + '×';
  const rows = [
    ['decode speed', `int8 ${rel('q8')}, int4 ${rel('q4')} of fp32 (fp32 ${d.f32.tokens_per_sec.toFixed(0)} tok/s, range ${d.f32.tps_min.toFixed(0)} to ${d.f32.tps_max.toFixed(0)}; int4 ${d.q4.tps_min.toFixed(0)} to ${d.q4.tps_max.toFixed(0)}; median of ${bench.provenance.decode_rounds} rounds, ranges overlap)`],
    ['memory', `${d.f32.weights_mb} MB fp32, ${d.q8.weights_mb} MB int8, ${d.q4.weights_mb} MB int4`],
    ['KV cache', `a token at context ${last.context} takes ${last.ratio.toFixed(0)}× longer to compute without it`],
    ['int8 quality', `${(m.q8.top1_agree_with_f32 * 100).toFixed(1)}% same top token as fp32, perplexity ${m.q8.perplexity.toFixed(3)} vs ${m.f32.perplexity.toFixed(3)}`],
  ];
  const dl = $('#ledger');
  for (const [k, v] of rows) dl.append(el('div', {}, el('dt', { text: k }), el('dd', { text: v })));
}

function quantTable(bench, quant) {
  const d = Object.fromEntries(bench.decode.map((x) => [x.quant, x]));
  const m = Object.fromEntries(quant.models.map((x) => [x.quant, x]));
  const head = ['Weights', 'Memory', 'Decode, median (range)', 'Perplexity', 'Top-1 same as fp32', 'KL from fp32'];
  const t = $('#qt');
  t.append(el('thead', {}, el('tr', {}, ...head.map((h, i) => el('th', { text: h, class: i ? 'n' : '' })))));
  const body = el('tbody');
  for (const k of ['f32', 'q8', 'q4']) {
    const cells = [
      el('td', { style: `color:${COL[k]};font-weight:700`, text: NAME[k] }),
      el('td', { class: 'n', text: `${d[k].weights_mb} MB` }),
      el('td', { class: 'n', text: `${d[k].tokens_per_sec.toFixed(0)} tok/s (${d[k].tps_min.toFixed(0)} to ${d[k].tps_max.toFixed(0)})` }),
      el('td', { class: 'n', text: m[k].perplexity.toFixed(3) }),
      el('td', { class: 'n', text: k === 'f32' ? '-' : (m[k].top1_agree_with_f32 * 100).toFixed(1) + '%' }),
      el('td', { class: 'n', text: k === 'f32' ? '-' : m[k].mean_kl_nats.toFixed(4) + ' nats' }),
    ];
    body.append(el('tr', {}, ...cells));
  }
  t.append(body);
  $('#q-sub').textContent = `Teacher-forced on ${quant.stories} held-out TinyStories stories (${quant.tokens.toLocaleString('en-US')} tokens): feed the real text and compare each model's next-token prediction. Speed comes from a separate 255-token decode, ${bench.provenance.decode_rounds} rounds with the three formats timed in turn, on ${bench.provenance.cpu} with one thread (compiler ${bench.provenance.compiler}, -O3).`;
  const dq8 = ((m.q8.perplexity / m.f32.perplexity - 1) * 100).toFixed(1);
  const dq4 = ((m.q4.perplexity / m.f32.perplexity - 1) * 100).toFixed(0);
  const disagree4 = (100 - m.q4.top1_agree_with_f32 * 100).toFixed(0);
  const speedNote = d.q8.tokens_per_sec / d.f32.tokens_per_sec < 1.15
    ? 'On this machine int8 decodes at about the same speed as fp32. The saving is memory, not time.'
    : `On this machine int8 decodes ${(d.q8.tokens_per_sec / d.f32.tokens_per_sec).toFixed(1)}× as fast as fp32.`;
  $('#q-note').textContent = `Int8 is close to free for quality: perplexity moves ${dq8}% and it picks the same top token as fp32 ${(m.q8.top1_agree_with_f32 * 100).toFixed(1)}% of the time. Int4 is a real trade: perplexity ${dq4}% worse and a different top token ${disagree4}% of the time, which is why its story drifts early in the race above. ${speedNote} The speed ranges are wide because the machine is shared, and the fp32 loop uses eight accumulators so the compiler can vectorise it; a plain running sum would make fp32 look much slower than it needs to be. The sample is 30 stories of one kind of text, so read these as a sketch, not a benchmark.`;
}

/* ---------- player: replays recorded token timing ---------- */
class Player {
  constructor(runs, onFrame, onDone) {
    this.runs = runs; this.onFrame = onFrame; this.onDone = onDone;
    this.cum = runs.map((r) => { let t = 0; return r.ms.map((m) => (t += m)); });
    this.end = Math.max(...this.cum.map((c) => c[c.length - 1]));
    this.t = 0; this.raf = 0; this.last = 0; this.speed = 1;
  }
  counts(t) { return this.cum.map((c) => { let n = 0; while (n < c.length && c[n] <= t) n++; return n; }); }
  get playing() { return this.raf !== 0; }
  play(speed, restart) {
    this.speed = speed;
    if (restart || this.t >= this.end) this.t = 0;
    cancelAnimationFrame(this.raf);
    this.last = performance.now();
    const tick = (now) => {
      this.t += (now - this.last) * this.speed; this.last = now;
      if (this.t >= this.end) { this.raf = 0; this.onFrame(this.runs.map((r) => r.tokens.length)); this.onDone(); return; }
      this.onFrame(this.counts(this.t));
      this.raf = requestAnimationFrame(tick);
    };
    this.raf = requestAnimationFrame(tick);
  }
  pause() { cancelAnimationFrame(this.raf); this.raf = 0; }
  finish() { this.pause(); this.t = this.end; this.onFrame(this.runs.map((r) => r.tokens.length)); this.onDone(); }
}

/* ---------- hero: one recorded fp32 run, looping ---------- */
function heroStream(gens) {
  const run = gens.runs.find((r) => r.quant === 'f32');
  const box = $('#hero-stream');
  $('#hero-text').textContent = run.tokens.map((t) => t[0]).join('');
  const total = run.ms.reduce((a, b) => a + b, 0);
  $('#hs-meta').textContent = `${run.ids.length} tokens, ${(run.ids.length / total * 1000).toFixed(0)} tok/s`;
  let n = 0;
  const draw = () => {
    box.replaceChildren(...tokenNodes(run, null, 0, n, false), el('span', { class: 'cur' }));
  };
  if (REDUCED) { n = run.tokens.length; box.replaceChildren(...tokenNodes(run, null, 0, n, false)); return; }
  let acc = 0, last = performance.now();
  const step = (now) => {
    acc += (now - last) * 2; last = now;  // shown at twice the recorded speed
    let cum = 0, k = 0;
    while (k < run.ms.length && cum + run.ms[k] <= acc) cum += run.ms[k++];
    if (k !== n) { n = k; draw(); }
    if (acc > total + 2500) { acc = 0; n = 0; }
    requestAnimationFrame(step);
  };
  draw(); requestAnimationFrame(step);
}

/* ---------- race ---------- */
class Race {
  constructor(gens, bench) {
    this.gens = gens; this.mb = Object.fromEntries(bench.decode.map((d) => [d.quant, d.weights_mb]));
    this.prompts = [...new Set(gens.runs.map((r) => r.prompt))]; this.cur = 0; this.player = null;
    const chips = $('#prompts');
    this.prompts.forEach((p, i) => chips.append(el('button', { type: 'button', 'aria-pressed': String(i === 0), 'data-i': i, text: p })));
    chips.addEventListener('click', (e) => { const b = e.target.closest('button'); if (b) this.pick(+b.dataset.i); });
    $('#go').addEventListener('click', () => this.start());
    $('#pause').addEventListener('click', () => this.togglePause());
    this.pick(0);
  }
  pick(i) {
    this.cur = i;
    document.querySelectorAll('#prompts button').forEach((b, k) => b.setAttribute('aria-pressed', String(k === i)));
    const p = this.prompts[i];
    this.rs = ['f32', 'q8', 'q4'].map((q) => this.gens.runs.find((r) => r.prompt === p && r.quant === q));
    this.player = new Player(this.rs, (ns) => this.show(ns), () => this.done());
    const lanes = $('#lanes');
    lanes.replaceChildren(...this.rs.map((r) => el('div', { class: 'lane', style: `--c:${COL[r.quant]}`, 'data-q': r.quant },
      el('header', {}, el('b', { text: NAME[r.quant] }), el('span', { text: `${this.mb[r.quant]} MB` })),
      el('div', { class: 'tk' }),
      el('div', { class: 'stat' }, el('div', {}, el('b', { 'data-k': 'n', text: '0' }), 'tokens'), el('div', {}, el('b', { 'data-k': 's', text: '-' }), 'tok/s'), el('div', {}, el('b', { 'data-k': 'd', text: '-' }), 'differ')))));
    $('#go').textContent = 'Run'; $('#pause').disabled = true; $('#pause').textContent = 'Pause'; $('#race-status').textContent = '';
    this.show(this.rs.map((r) => r.tokens.length));  // start on a finished run; Run replays it
  }
  show(ns) {
    const ref = this.rs[0].ids;
    this.rs.forEach((r, k) => {
      const n = ns[k], lane = document.querySelector(`.lane[data-q=${r.quant}]`), box = lane.querySelector('.tk');
      const nodes = tokenNodes(r, ref, 0, n, k > 0);
      if (n < r.tokens.length && !REDUCED) nodes.push(el('span', { class: 'cur', style: `background:${COL[r.quant]}` }));
      box.replaceChildren(...nodes);
      lane.querySelector('[data-k=n]').textContent = n;
      lane.querySelector('[data-k=s]').textContent = n ? (n / this.player.cum[k][n - 1] * 1000).toFixed(0) : '-';
      let d = 0; if (k > 0) for (let i = 0; i < n; i++) d += r.ids[i] !== ref[i];
      lane.querySelector('[data-k=d]').textContent = k === 0 ? '-' : d;
    });
  }
  start() {
    if (REDUCED) { this.player.finish(); return; }
    this.player.play(+$('#speed').value, true); $('#go').textContent = 'Restart'; $('#pause').disabled = false; $('#pause').textContent = 'Pause'; $('#race-status').textContent = '';
  }
  togglePause() {
    if (this.player.playing) { this.player.pause(); $('#pause').textContent = 'Resume'; }
    else { this.player.play(+$('#speed').value, false); $('#pause').textContent = 'Pause'; }
  }
  done() {
    $('#go').textContent = 'Run again'; $('#pause').disabled = true;
    const first = (q) => { const r = this.rs.find((x) => x.quant === q); const i = r.ids.findIndex((v, k) => v !== this.rs[0].ids[k]); return i < 0 ? 'never' : 'at token ' + (i + 1); };
    $('#race-status').textContent = `Finished. int8 first differs from fp32 ${first('q8')}; int4 first differs ${first('q4')}.`;
  }
}

/* ---------- KV cache chart ---------- */
class Cache {
  constructor(bench) {
    this.rows = bench.context; this.cv = $('#chart'); this.sl = $('#c-r'); this.sl.max = this.rows.length - 1;
    this.sl.addEventListener('input', () => this.draw());
    const pick = (e) => {
      const r = this.cv.getBoundingClientRect(); const x = e.clientX - r.left;
      let best = 0, bd = 1e9; this.rows.forEach((row, i) => { const d = Math.abs(this.X(row.context, r.width) - x); if (d < bd) { bd = d; best = i; } });
      this.sl.value = best; this.draw();
    };
    this.cv.addEventListener('pointerdown', pick);
    this.cv.addEventListener('pointermove', (e) => { if (e.pointerType === 'mouse') pick(e); });
    new ResizeObserver(() => this.draw()).observe(this.cv.parentElement);
    const t = $('#ct');
    t.append(el('thead', {}, el('tr', {}, ...['Context', 'With cache', 'Recomputing', 'Ratio', 'Cache size'].map((h, i) => el('th', { text: h, class: i ? 'n' : '' })))));
    t.append(el('tbody', {}, ...this.rows.map((r) => el('tr', {}, el('td', { text: r.context }), el('td', { class: 'n', text: r.cached_ms.toFixed(1) + ' ms' }), el('td', { class: 'n', text: r.no_cache_ms.toFixed(0) + ' ms' }), el('td', { class: 'n', text: r.ratio.toFixed(0) + '×' }), el('td', { class: 'n', text: this.kv(r) })))));
    $('#c-note').textContent = `Medians of ${this.rows[0].reps_cached} cached and ${this.rows[0].reps_no_cache} uncached repetitions per point, fp32, one thread. The ratio is a ratio of times, not of operations. The cached time rises only a little with context because attention still reads every earlier key. The model's context limit is 256 tokens.`;
    this.draw();
  }
  kv(r) { return r.kv_cache_kb >= 1024 ? (r.kv_cache_kb / 1024).toFixed(1) + ' MB' : r.kv_cache_kb + ' KB'; }
  X(n, W) { return 52 + (Math.log2(n / 8) / Math.log2(255 / 8)) * (W - 52 - 16); }
  draw() {
    const R = this.rows, r = R[+this.sl.value];
    $('#c-n').textContent = r.context; $('#c-a').textContent = r.cached_ms.toFixed(1) + ' ms';
    $('#c-b').textContent = r.no_cache_ms >= 1000 ? (r.no_cache_ms / 1000).toFixed(2) + ' s' : r.no_cache_ms.toFixed(0) + ' ms';
    $('#c-x').textContent = r.ratio.toFixed(0) + '×'; $('#c-kv').textContent = this.kv(r);
    this.cv.setAttribute('aria-label', `At ${r.context} tokens of context a token takes ${r.cached_ms.toFixed(1)} ms with the cache and ${r.no_cache_ms.toFixed(0)} ms recomputing the prefix.`);
    const c = this.cv, rc = c.getBoundingClientRect(), d = window.devicePixelRatio || 1;
    if (!rc.width) return;
    if (c.width !== Math.round(rc.width * d) || c.height !== Math.round(rc.height * d)) { c.width = Math.round(rc.width * d); c.height = Math.round(rc.height * d); }
    const x = c.getContext('2d'); x.setTransform(d, 0, 0, d, 0, 0); const W = rc.width, H = rc.height; x.clearRect(0, 0, W, H);
    const L = 52, B = 30, T = 14, lo = Math.log10(2), hi = Math.log10(2000);
    const X = (n) => this.X(n, W), Y = (ms) => T + (1 - (Math.log10(ms) - lo) / (hi - lo)) * (H - T - B);
    x.font = '12px ui-monospace,Menlo,monospace'; x.lineWidth = 1;
    for (const v of [10, 100, 1000]) { x.strokeStyle = RULE; x.beginPath(); x.moveTo(L, Y(v) + .5); x.lineTo(W - 16, Y(v) + .5); x.stroke(); x.fillStyle = MUTE; x.textAlign = 'right'; x.fillText(v >= 1000 ? '1 s' : v + ' ms', L - 8, Y(v) + 4); }
    x.textAlign = 'center'; x.fillStyle = MUTE; for (const e of R) x.fillText(e.context, X(e.context), H - 10);
    const line = (key, col) => { x.strokeStyle = col; x.lineWidth = 3; x.beginPath(); R.forEach((e, k) => { k ? x.lineTo(X(e.context), Y(e[key])) : x.moveTo(X(e.context), Y(e[key])); }); x.stroke(); };
    line('no_cache_ms', COL.q4); line('cached_ms', COL.q8);
    x.strokeStyle = INK; x.lineWidth = 1; x.setLineDash([3, 4]); x.beginPath(); x.moveTo(X(r.context), T); x.lineTo(X(r.context), H - B); x.stroke(); x.setLineDash([]);
    for (const [key, col] of [['no_cache_ms', COL.q4], ['cached_ms', COL.q8]]) { x.fillStyle = col; x.beginPath(); x.arc(X(r.context), Y(r[key]), 6, 0, 7); x.fill(); x.strokeStyle = '#f1ece0'; x.lineWidth = 2; x.stroke(); }
    x.font = '700 13px ui-monospace,Menlo,monospace'; x.textAlign = 'left';
    x.fillStyle = COL.q4; x.fillText('recompute the prefix', L + 8, T + 14); x.fillStyle = COL.q8; x.fillText('with KV cache', L + 8, Y(R[0].cached_ms) - 12);
  }
}

Promise.all([load('data/bench.json'), load('data/quant.json'), load('data/gens.json')]).then(([bench, quant, gens]) => {
  ledger(bench, quant); quantTable(bench, quant); heroStream(gens); new Race(gens, bench); new Cache(bench);
  if (location.hash.length > 1) requestAnimationFrame(() => { try { document.querySelector(location.hash)?.scrollIntoView(); } catch (e) { /* malformed hash: stay at the top */ } });
}).catch((e) => { document.querySelector('main').prepend(el('p', { class: 'sub', role: 'alert', text: 'Could not load the data files: ' + e.message })); });
