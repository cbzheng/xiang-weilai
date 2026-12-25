// The hundred, drawn. Three ways to stand: all together, split in two, or lined up along an amount.
import {amount} from './talk/facts.js';

const NS = 'http://www.w3.org/2000/svg';
const el = (t, a = {}, p) => { const e = document.createElementNS(NS, t); for (const k in a) e.setAttribute(k, a[k]); p?.append(e); return e; };

export function crowd(svg, caption) {
  let people = [], F = null, view = null, W = 0;
  const H = () => W < 560 ? 300 : 340;
  const back = el('g', {class: 'marks'}, svg), layer = el('g', {}, svg), figs = [];
  const marks = el('g', {class: 'marks'}, svg);
  for (let i = 0; i < 100; i++) {
    const g = el('g', {class: 'fig'}, layer);
    el('circle', {cx: 0, cy: -21.5, r: 5}, g);
    el('path', {d: 'M-6.6 -5.5a6.6 8.6 0 0 1 13.2 0v3.2a1.8 1.8 0 0 1-1.8 1.8h-9.6a1.8 1.8 0 0 1-1.8-1.8z', transform: 'translate(0 -.5)'}, g);
    figs.push(g);
  }
  const put = (i, x, y, s, cls) => {
    figs[i].style.transform = `translate(${x.toFixed(1)}px,${y.toFixed(1)}px) scale(${s.toFixed(3)})`;
    figs[i].setAttribute('class', 'fig ' + cls);
  };
  const text = (x, y, t, cls = '', anchor = 'middle') => { const e = el('text', {x, y, 'text-anchor': anchor, class: cls}, marks); e.textContent = t; return e; };

  function together() {
    const h = H();
    for (let i = 0; i < 100; i++) {
      const row = Math.floor(i / 20), n = 20, k = i % n, s = (.78 + row * .15) * Math.min(1.7, W / 640);
      const span = W * (.72 + row * .06), x = (W - span) / 2 + span * (k + .5 + (row % 2 ? .22 : -.22)) / n;
      put(i, x, h * .3 + row * h * .165 + 8, s, 'all');
    }
  }
  function block(ids, x0, x1, cls, h) {
    const w = x1 - x0, n = ids.length;
    if (!n) return;
    let s = 2.1;
    for (; s > .4; s -= .05) if (Math.floor(w / (17 * s)) * Math.floor((h - 78) / (30 * s)) >= n) break;
    const cols = Math.max(1, Math.min(n, Math.floor(w / (17 * s)))), rows = Math.ceil(n / cols), left = x0 + (w - cols * 17 * s) / 2;
    ids.forEach((p, k) => put(p, left + (k % cols + .5) * 17 * s, h - 14 - (rows - 1 - Math.floor(k / cols)) * 30 * s, s, cls));
  }
  function split(id) {
    const o = F.odds[id], h = H(), yes = [], no = [], out = [];
    people.forEach((p, i) => (p[id] === 1 ? yes : p[id] === 0 ? no : out).push(i));
    const pad = 6, gap = 22, share = Math.min(.72, Math.max(.28, yes.length / Math.max(1, yes.length + no.length)));
    const cut = pad + (W - 2 * pad - gap) * share;
    block(yes, pad, cut, 'yes', h); block(no, cut + gap, W - pad, 'no', h);
    out.forEach(i => put(i, W / 2, h + 60, .5, 'gone'));
    label((pad + cut) / 2, cut - pad, yes.length, o.yes); label((cut + gap + W - pad) / 2, W - pad - cut - gap, no.length, o.no);
  }
  function label(x, w, n, words) {
    text(x, 30, n, 'big');
    const max = Math.max(9, Math.floor(w / 6.9)), lines = [''];
    for (const q of words.split(' ')) (lines.at(-1) + ' ' + q).trim().length > max ? lines.push(q) : lines[lines.length - 1] = (lines.at(-1) + ' ' + q).trim();
    lines.slice(0, 3).forEach((l, k) => text(x, 47 + k * 14, l, 'small'));
  }
  function along(id) {
    const s = F.spans[id], h = H(), base = h - 46, has = [], none = [];
    people.forEach((p, i) => (p[id] == null ? none : has).push(i));
    has.sort((a, b) => people[a][id] - people[b][id]);
    const v = has.map(i => people[i][id]), lo = v[Math.floor(v.length * .02)], hi = v[Math.ceil(v.length * .98) - 1];
    const x0 = none.length ? Math.max(70, W * .16) : 26, x1 = W - 30, X = q => x0 + (x1 - x0) * Math.min(1, Math.max(0, (q - lo) / (hi - lo || 1)));
    let sz = 1.5, bins, step;
    for (; sz > .36; sz -= .06) {
      step = 14 * sz; bins = {};
      let top = 0;
      has.forEach(i => { const b = Math.round(X(people[i][id]) / step); (bins[b] ||= []).push(i); top = Math.max(top, bins[b].length); });
      if (top * 27 * sz < base - 62) break;
    }
    el('rect', {x: X(s.lo), y: 44, width: Math.max(2, X(s.hi) - X(s.lo)), height: base - 40, class: 'band'}, back);
    for (const b in bins) bins[b].forEach((i, k) => {
      const q = people[i][id];
      put(i, b * step, base - k * 27 * sz, sz, q >= s.lo && q <= s.hi ? 'yes' : 'no');
    });
    el('line', {x1: x0 - 8, x2: x1 + 8, y1: base + 3, y2: base + 3, class: 'axis'}, marks);
    const m = X(s.mid);
    el('line', {x1: m, x2: m, y1: 44, y2: base + 3, class: 'mid'}, marks);
    text(X(s.lo), base + 21, amount(s.lo, s.unit).split(' ')[0], 'tick'); text(X(s.hi), base + 21, amount(s.hi, s.unit).split(' ')[0], 'tick');
    text(Math.min(W - 60, Math.max(60, m)), base + 38, 'middle: ' + amount(s.mid, s.unit), 'tick strong');
    text((X(s.lo) + X(s.hi)) / 2, 34, W < 460 ? 'the middle 80 of every 100' : 'eighty of every hundred stand in this range', 'small');
    if (none.length) {
      const cols = Math.max(1, Math.floor((x0 - 24) / 12));
      none.forEach((i, k) => put(i, 12 + (k % cols) * 11, base - Math.floor(k / cols) * 19, .62, 'none'));
      text(6, base + 21, `${none.length} ${s.without || 'not counted'}`, 'tick', 'start');
    }
  }
  function draw() {
    W = svg.clientWidth || 600;
    svg.setAttribute('viewBox', `0 0 ${W} ${H()}`); svg.style.height = H() + 'px';
    marks.replaceChildren(); back.replaceChildren();
    if (!F || !view) { together(); caption.textContent = view === null && F ? `A hundred of you, in ${F.then.year}` : ''; return; }
    if (F.odds[view]) { split(view); caption.textContent = cap(F.odds[view].topic); }
    else { along(view); caption.textContent = cap(F.spans[view].topic) + (F.spans[view].among ? `, ${F.spans[view].among}` : ''); }
  }
  const cap = s => s[0].toUpperCase() + s.slice(1);
  const ro = new ResizeObserver(() => { if (Math.abs(svg.clientWidth - W) > 1) draw(); });
  ro.observe(svg);
  draw();
  return {show(id) { view = id; draw(); }, set(p, facts) { people = p; F = facts; draw(); }, get view() { return view; }};
}
