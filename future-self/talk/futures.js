// From the fitted model to a hundred futures. Runs in the browser; nothing the person types leaves the page for this.
//
// The model gives, for each outcome, a chance or a set of quantiles, plus how outcomes move together.
// hundred() draws exactly 100 joint futures whose counts equal those chances (rounded), so everything said can be counted.

const silu = v => v / (1 + Math.exp(-v)), sig = v => 1 / (1 + Math.exp(-v)), softplus = v => v > 30 ? v : Math.log1p(Math.exp(v));

// raw: {id: number | null}. Missing answers are allowed: the model was fitted with answers left out at random.
export function inputs(model, raw) {
  const x = [];
  for (const f of model.x) {
    let v = raw[f.id];
    const gone = v == null || Number.isNaN(v);
    if (!gone && f.f === 'log') v = Math.log(Math.max(v, f.floor ?? 1));
    if (!gone && f.f === 'shift') v = Math.log(Math.max(v, 0) + 2000);
    if (!gone && f.lo != null) v = Math.min(f.hi, Math.max(f.lo, v));
    const never = f.needs != null && raw[f.needs] === 0;      // pay does not apply to someone who did not work
    x.push(gone || never ? 0 : (v - f.m) / f.s);
    if (f.flag) x.push(gone && !never ? 1 : 0);
  }
  return x;
}

function net(n, x) {
  let h = x;
  n.layers.forEach((l, k) => {
    const out = new Float64Array(l.b.length), wide = h.length;
    for (let j = 0; j < out.length; j++) {
      let v = l.b[j];
      for (let i = 0; i < wide; i++) v += h[i] * l.w[i * out.length + j];
      out[j] = k < n.layers.length - 1 ? silu(v) : v;
    }
    h = out;
  });
  return h;
}

// The other half of the model: small decision trees on the same answers as typed. A tree is a run of numbers in reading order:
// a split is input, threshold, whether a blank goes left, right child; a leaf is -1, value.
const ready = new WeakMap();
const nodes = t => {
  if (!ready.has(t)) {
    const n = [];
    for (let p = 0; p < t.length;) if (t[p] === -1) { n.push(t[p + 1]); p += 2; } else { n.push([t[p], t[p + 1], t[p + 2], t[p + 3]]); p += 4; }
    ready.set(t, n);
  }
  return ready.get(t);
};
export function climb(fits, x) {
  let sum = 0;
  for (const f of fits) {
    let v = f.base;
    for (const t of f.t) {
      const n = nodes(t);
      let at = 0;
      while (typeof n[at] !== 'number') { const [i, top, blank, right] = n[at], a = x[i]; at = (a == null || Number.isNaN(a) ? blank : a <= top) ? at + 1 : right; }
      v += n[at];
    }
    sum += v / fits.length;
  }
  return sum;
}
const MEAN = [.075, .075, .1, .1, .1, .1, .1, .1, .1, .075, .075];   // the mean from the eleven quantiles

// One forecast per outcome: {odds: {id: chance}, spans: {id: [quantile at each level]}}
export function forecast(model, raw) {
  const x = inputs(model, raw), outs = model.nets.map(n => net(n, x)), res = {odds: {}, spans: {}}, typed = model.x.map(f => f.f === 'shift' && raw[f.id] != null ? Math.max(raw[f.id], .001) : raw[f.id]);      // no income at all stood as a hair above zero when the trees were fitted
  const tens = (Math.min(36, Math.max(16, raw.age ?? 26)) - 26) / 10, more = (raw.gap ?? 5) - 5;           // some forecasts were lined up by age, between 16 and 36, and by the years ahead
  for (const [j, y] of model.y.entries()) {
    const trees = model.trees?.[j]?.length ? climb(model.trees[j], typed) : null;
    const larger = model.larger?.[j]?.length ? climb(model.larger[j], typed) : null, share = model.share ?? 0;        // a third member in some models
    if (y.kind === 'odds') {
      let z = 0;
      for (const o of outs) z += o[y.at] / outs.length;
      if (trees != null) z = (z + trees) / 2;
      if (larger != null) z = (1 - share) * z + share * larger;
      res.odds[y.id] = sig((y.a ?? 1) * z + (y.b ?? 0) + (y.by_age ?? 0) * tens + (y.by_gap ?? 0) * more);
    } else {
      const L = model.levels.length, q = new Array(L).fill(0);
      for (const o of outs) {
        const mid = (L - 1) / 2, v = new Array(L);
        v[mid] = o[y.at + mid];
        for (let k = mid + 1; k < L; k++) v[k] = v[k - 1] + softplus(o[y.at + k]);
        for (let k = mid - 1; k >= 0; k--) v[k] = v[k + 1] - softplus(o[y.at + k]);
        for (let k = 0; k < L; k++) q[k] += v[k] / outs.length;
      }
      for (const [says, part] of [[trees, .5], [larger, share]])
        if (says != null) { const move = (says - q.reduce((s, v, k) => s + v * MEAN[k], 0)) * part; for (let k = 0; k < L; k++) q[k] += move; }
      // calibration found on people held out of the fit: stretch each side around the middle
      const m = q[(L - 1) / 2];
      res.spans[y.id] = q.map((v, k) => back(y, m + (v - m) * (y.stretch ? (k < (L - 1) / 2 ? y.stretch[0] : y.stretch[1]) : 1), (y.move ?? 0) + (y.by_age ?? 0) * tens));
    }
  }
  return res;
}
const back = (y, v, move = 0) => {
  v = v * (y.s ?? 1) + (y.m ?? 0) + move;
  if (y.f === 'log') v = Math.exp(v);
  if (y.f === 'shift') v = Math.exp(v) - 2000;           // yearly money, which can be zero
  return Math.min(y.hi ?? Infinity, Math.max(y.lo ?? -Infinity, v));
};

// Value at chance u from the quantiles, straight lines between them.
export function at(levels, q, u) {
  if (u <= levels[0]) return q[0];
  for (let k = 1; k < levels.length; k++)
    if (u <= levels[k]) return q[k - 1] + (q[k] - q[k - 1]) * (u - levels[k - 1]) / (levels[k] - levels[k - 1]);
  return q[q.length - 1];
}

function random(seed) { // mulberry32: same person, same hundred
  return () => { seed |= 0; seed = seed + 0x6D2B79F5 | 0; let t = Math.imul(seed ^ seed >>> 15, 1 | seed);
    t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
}
const gauss = r => Math.sqrt(-2 * Math.log(1 - r())) * Math.cos(2 * Math.PI * r());

// No forecast is certain, so a group of any size never shows as all or none.
const never = (k, n) => n < 4 ? k : Math.min(n - 1, Math.max(1, k));

export function hundred(model, fc, seed = 7, N = 100) {
  const ids = model.link.order, C = model.link.chol, D = ids.length, r = random(seed);
  const meta = Object.fromEntries(model.y.map(y => [y.id, y]));
  const draw = n => {
    const Z = [];
    for (let i = 0; i < n; i++) {
      const e = ids.map(() => gauss(r)), z = new Array(D).fill(0);
      for (let a = 0; a < D; a++) for (let b = 0; b <= a; b++) z[a] += C[a][b] * e[b];
      Z.push(z);
    }
    return Z;
  };
  // Give each outcome its exact share by rank: the k lowest of N get the event, where k = N * chance.
  const settle = Z => {
    const n = Z.length, F = Z.map(() => ({}));
    ids.forEach((id, d) => {
      const y = meta[id];
      const pool = y.given ? [...Z.keys()].filter(i => F[i][y.given] === (y.when ?? 1)) : [...Z.keys()];
      const rank = [...pool].sort((a, b) => Z[a][d] - Z[b][d]);
      if (y.kind === 'odds') {
        const k = never(Math.round(pool.length * fc.odds[id]), pool.length);
        rank.forEach((i, j) => { F[i][id] = j >= pool.length - k ? 1 : 0; });
      } else rank.forEach((i, j) => { F[i][id] = at(model.levels, fc.spans[id], (j + .5) / pool.length); });
    });
    return F;
  };
  // Of several draws, keep the hundred whose joint counts look most like a large draw.
  const odds = ids.filter(id => meta[id].kind === 'odds');
  const joint = F => odds.flatMap((a, i) => odds.slice(i + 1).map(b => F.reduce((s, f) => s + (f[a] === 1 && f[b] === 1 ? 1 : 0), 0) / F.length));
  const goal = joint(settle(draw(4000)));
  let best = null, miss = Infinity;
  for (let k = 0; k < 40; k++) {
    const F = settle(draw(N)), j = joint(F);
    const m = j.reduce((s, v, i) => s + (v - goal[i]) ** 2, 0);
    if (m < miss) { miss = m; best = F; }
  }
  return best;
}

const quant = (list, u) => { const s = [...list].sort((a, b) => a - b); const p = u * s.length - .5, i = Math.floor(p);
  return s[Math.max(0, i)] + (s[Math.min(s.length - 1, i + 1)] - s[Math.max(0, i)]) * Math.max(0, p - i); };

// Everything the voice may say, counted from the hundred.
export function facts(model, people, {age, year, you, overall = {}, raw = {}}) {
  const F = {now: {age, year}, then: {age: age + 5, year: year + 5}, you, odds: {}, spans: {}, notes: model.notes, unseen: model.unseen, hundred: people};
  for (const y of model.y) {
    const vals = people.map(p => p[y.id]).filter(v => v != null);
    if (!vals.length || y.quiet) continue;                  // quiet: used to build another count, not said by itself
    if (y.hold && raw[y.hold.when] === 1) {                 // a child already on the way: a count could only add the chance of a loss, so none is given
      F.notes = {...F.notes, [y.id]: {text: y.hold.text, about: y.hold.about, words: y.words}}; F.held = [...(F.held || []), y.id]; continue;
    }
    if (y.kind === 'odds') {
      const o = {n: vals.filter(v => v === 1).length, yes: y.yes, no: y.no, topic: y.topic, words: y.words, ok: y.ok};
      if (y.given) { o.of = vals.length; o.group = y.group; }
      if (overall[y.id] != null) o.all = Math.round(100 * overall[y.id]);
      F.odds[y.id] = o;
    } else {
      F.spans[y.id] = {lo: quant(vals, .1), mid: quant(vals, .5), hi: quant(vals, .9), unit: y.unit, topic: y.topic, among: y.among, words: y.words, ok: y.ok,
        ...(overall[y.id] ? {all: overall[y.id]} : {})};
    }
  }
  // Counts against today's own figure, such as "earn more than you do now".
  for (const d of model.derived || []) {
    if (d.count) {                                          // everyone for whom all of these hold, out of the hundred
      for (const p of people) p[d.id] = Object.entries(d.count).every(([k, v]) => p[k] === v) ? 1 : 0;
      F.odds[d.id] = {n: people.filter(p => p[d.id] === 1).length, yes: d.yes, no: d.no, topic: d.topic, words: d.words, ok: d.ok,
        ...(overall[d.id] != null ? {all: Math.round(100 * overall[d.id])} : {})};
      continue;
    }
    const now = raw[d.than];
    if (now == null) continue;
    const pool = people.filter(p => p[d.from] != null).sort((a, b) => b[d.from] - a[d.from]);
    const k = never(pool.filter(p => p[d.from] > now * (d.times ?? 1)).length, pool.length);
    for (const p of people) p[d.id] = null;
    pool.forEach((p, i) => { p[d.id] = i < k ? 1 : 0; });
    if (pool.length) F.odds[d.id] = {n: k, of: pool.length, yes: d.yes, no: d.no, topic: d.topic, words: d.words, ok: d.ok, group: d.group,
      ...(overall[d.id] != null ? {all: Math.round(100 * overall[d.id])} : {})};
  }
  return F;
}

// The person's own chances beside ours, and how people in the survey who gave the same number fared.
// said: {own_married: 80, ...} out of a hundred; model.guesses: {own_married: {fact, text, bins: [[said, happened, people], ...]}}
export function guesses(model, F, said, raw = {}) {
  const out = [];
  for (const [k, v] of Object.entries(said || {})) {
    const g = model.guesses?.[k];
    if (v == null || !g || !F.odds[g.fact]) continue;
    // people in the same situation today (already married or not, in school or not); if that was not said, no comparison
    const bins = g.by ? g.bins?.[String(raw[g.by])] : g.bins;
    const near = bins?.reduce((a, b) => Math.abs(b[0] - v) < Math.abs(a[0] - v) ? b : a);
    const o = {id: g.fact, text: g.text, said: v, counted: F.odds[g.fact].n, others: near && near[2] >= 60 ? {said: near[0], happened: near[1], people: near[2], who: g.who?.[String(raw[g.by])] ?? 'people'} : null};
    out.push(o);
    F.you.push({id: 'guess_' + g.fact, text: `guessed that ${v} of the hundred would ${g.text}`});
    if (o.others) F.notes = {...F.notes, ['guess_' + g.fact]: {text: `of ${o.others.who}, in the survey, who put it at about ${o.others.said} in 100, ${o.others.happened} in 100 did ${g.text} five years later`.replace('did be ', 'were ').replace('did have had', 'had had').replace('did have ', 'had '),
      about: `how people who gave a number like theirs fared (${g.text})`}};
  }
  return out;
}
