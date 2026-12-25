import {forecast, hundred, facts as makeFacts} from './talk/futures.js';
import {render, spell, CODE, tidy} from './talk/facts.js';
import {speak} from './talk/voice.js';
import {crowd} from './crowd.js';

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const [model, status] = await Promise.all(['model.json', 'status.json'].map(f => fetch(f).then(r => { if (!r.ok) throw Error(f); return r.json(); })));
const YEAR = new Date().getFullYear();
const scene = crowd($('crowd'), $('cap'));
let F = null, people = null, history = [], ask = null, busy = null;

// ---- where they are today, as sentences
const num = (id, w, attrs = '') => `<input id="f_${id}" inputmode="decimal" style="width:${w}em" ${attrs}>`;
const pick = (id, opts) => `<select id="f_${id}">${opts.map(([v, t]) => `<option value="${v}">${t}</option>`).join('')}</select>`;
const SENTENCES = status.form;
$('today').innerHTML = SENTENCES.map(s => s.replace(/\{(\w+)(?::([\d.]+))?\}/g, (m, id, w) => {
  const f = status.fields[id];
  return f.options ? pick(id, f.options) : num(id, w || 3.6, `aria-label="${esc(f.label)}"`);
})).map(s => `<span class="opt-line">${s}</span>`).join(' ') +
  `<div class="row"><button class="go" id="go">Show me the hundred</button><span class="note" id="formnote">${esc(status.formnote)}</span></div>`;
const read = () => Object.fromEntries(Object.entries(status.fields).map(([id, f]) => {
  const v = $('f_' + id)?.value.trim().replace(/[$,]/g, '');
  return [id, v === '' || v == null || Number.isNaN(+v) ? null : +v];
}));
for (const [id, f] of Object.entries(status.fields)) if ($('f_' + id)) $('f_' + id).value = f.start ?? '';
try { const old = JSON.parse(localStorage.getItem('hundred-form') || 'null'); if (old) for (const id in old) if ($('f_' + id)) $('f_' + id).value = old[id] ?? ''; } catch {}

function you(r) {
  const out = [];
  for (const [id, f] of Object.entries(status.fields)) {
    if (r[id] == null) continue;
    const t = f.options ? f.say?.replace('{}', f.options.find(o => +o[0] === r[id])?.[1] ?? r[id]) : f.say?.replace('{}', r[id].toLocaleString('en-US'));
    if (t && !(f.unless0 && r[f.unless0] === 0)) out.push({id, text: t});
  }
  return out;
}
const near = (age, id) => {   // people that age overall, from the survey itself
  const t = model.overall?.[id]; if (!t) return null;
  const k = Object.keys(t).map(Number).sort((a, b) => Math.abs(a - age) - Math.abs(b - age))[0];
  return t[k];
};

function build() {
  const r = read(), note = $('formnote');
  if (r.age == null || r.age < model.ages[0] || r.age > model.ages[1]) {
    note.textContent = `Give an age from ${model.ages[0]} to ${model.ages[1]}. The model has not followed enough people outside that.`;
    $('f_age').focus(); return false;
  }
  note.textContent = status.formnote;
  try { localStorage.setItem('hundred-form', JSON.stringify(r)); } catch {}
  // Pay means nothing without work, so it counts as not given.
  const inp = {...model.fixed, ...r};
  for (const [id, f] of Object.entries(status.fields)) if (f.unless0 && r[f.unless0] === 0) inp[id] = null;
  const fc = forecast(model, inp);
  people = hundred(model, fc, Math.round(r.age * 1000 + (r.hours ?? 0) * 7 + (r.pay ?? 0)));
  F = makeFacts(model, people, {age: Math.round(r.age), year: YEAR, you: you(r), raw: inp,
    overall: Object.fromEntries([...model.y, ...(model.derived || [])].map(y => [y.id, near(r.age, y.id)]).filter(([, v]) => v != null))});
  const all = [...model.y, ...(model.derived || [])];
  for (const y of model.y) if (F.spans[y.id]) F.spans[y.id].without = y.without;
  scene.set(people, F);
  $('views').innerHTML = [['', 'All of you'], ...all.filter(y => F.odds[y.id] || F.spans[y.id]).map(y => [y.id, y.short])]
    .map(([id, t]) => `<button type="button" data-v="${id}" aria-pressed="false">${esc(t)}</button>`).join('');
  $('list').innerHTML = [...Object.entries(F.odds).map(([id, o]) =>
    `<div class="fact"><b>${esc(spell(F, id))}</b> ${esc(o.yes)}${o.all != null ? `<span class="note">For people that age overall: ${o.all} in 100.</span>` : ''}</div>`),
  ...Object.entries(F.spans).map(([id, s]) =>
    `<div class="fact"><b>${esc(spell(F, id))}</b><br>${esc(s.topic)}${s.among ? ', ' + esc(s.among) : ''}<span class="note">Eighty of every hundred are in this range. The middle one: ${esc(spell(F, id, 'mid'))}.</span></div>`)].join('') +
    `<div class="fact"><span class="note">They cannot see: ${esc(F.unseen.join(', '))}.</span></div>`;
  return true;
}
function show(id) {
  scene.show(id || null);
  for (const b of $('views').children) b.setAttribute('aria-pressed', String((b.dataset.v || '') === (id || '')));
}
$('views').onclick = e => { const b = e.target.closest('button'); if (b) show(b.dataset.v); };

// ---- the conversation
function add(who, html, note) {
  const d = document.createElement('div');
  d.className = who; d.innerHTML = html + (note ? `<small>${note}</small>` : '');
  $('log').append(d); return d;
}
// The reply is built from its codes, so each figure can be traced to the figures standing above.
const shown = say => say.map(s => {
  const marks = [];   // print the figures as plain text first, so repeated units can be tidied, then make them buttons
  const t = tidy(s.text.trim().replace(CODE, (m, id, part) => {
    const v = spell(F, id.toLowerCase(), part?.toLowerCase());
    if (v == null) return '';
    marks.push([v, id.toLowerCase()]); return `\u0001${v}`;
  }).replace(/\u0001/g, '\u0001'));
  return esc(t).replace(/\u0001/g, () => '\u0001').split('\u0001').map((piece, k) => {
    if (!k) return piece;
    const [v, id] = marks[k - 1], e = esc(v);
    return piece.startsWith(e) ? `<button type="button" class="n" data-f="${id}">${e}</button>${piece.slice(e.length)}` : piece;
  }).join('');
}).join(' ');
const first = say => { for (const s of say) for (const m of s.text.matchAll(CODE)) return m[1].toLowerCase(); return null; };

function open() {
  history = []; $('log').replaceChildren();
  const id = Object.keys(F.odds)[0];
  const say = [{text: `Hello from ${F.then.year}. We're you at ${F.then.age}, but there are a hundred of us, and we didn't all end up in the same place.`, from: ['thought']},
    {text: `[[${id}]] ${F.odds[id].yes}, and [[${id}.not]] ${F.odds[id].no}.`, from: [id]},
    {text: 'What would you like to ask us?', from: ['ask']}];
  history.push({who: 'us', text: render(say.map(s => s.text).join(' '), F), say});
  add('us', shown(say)); show(id);
  $('ask').innerHTML = status.ask.map(q => `<button type="button">${esc(q)}</button>`).join('');
}
async function send(text) {
  if (!text.trim() || busy) return;
  add('you', esc(text)); $('msg').value = ''; $('msg').style.height = '';
  const wait = add('us', 'Thinking…'), ctl = busy = new AbortController();
  $('send').textContent = 'Stop';
  let out, trouble = '';
  const go = ask && (turns => ask(turns, {cache: false, signal: ctl.signal}).then(r => r.text));
  try { out = await speak({facts: F, history, message: text, ask: go}); }
  catch (e) {
    if (e?.code === 'cancelled') { wait.remove(); return; }
    if (['not_granted', 'sampling_disabled', 'not_declared', 'capability_disabled', 'capability_removed'].includes(e?.code)) { ask = null; how(); }
    trouble = e?.code === 'rate_limited' ? 'Claude is busy or your limit is reached, so this is a short fixed answer.' : 'Claude did not answer, so this is a short fixed answer.';
    out = await speak({facts: F, history, message: text, ask: null});
  } finally { busy = null; $('send').textContent = 'Send'; }
  wait.innerHTML = shown(out.say) + (trouble ? `<small>${trouble}</small>` : out.drafts > 1 ? `<small>${out.by === 'plain' ? 'Two drafts broke the rules, so this is a short fixed answer.' : 'The first draft broke a rule and was rewritten before you saw it.'}</small>` : '');
  history.push({who: 'you', text}, {who: 'us', text: out.text, say: out.say});
  const f = first(out.say); if (f) show(f);
  wait.scrollIntoView({block: 'nearest', behavior: matchMedia('(prefers-reduced-motion:reduce)').matches ? 'auto' : 'smooth'});
}
const how = () => { $('how').textContent = ask ? 'Claude writes the sentences, on your own account. It is told only what is in the form and the list, and what you type here.'
  : 'Claude is not connected in this view, so the answers are short fixed sentences built from the list.'; };
$('say').onsubmit = e => { e.preventDefault(); busy ? busy.abort() : send($('msg').value); };
$('msg').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); if (!busy) send($('msg').value); } };
$('msg').oninput = e => { e.target.style.height = 'auto'; e.target.style.height = e.target.scrollHeight + 2 + 'px'; };
$('ask').onclick = e => { const b = e.target.closest('button'); if (b) send(b.textContent); };
$('log').onclick = e => { const b = e.target.closest('.n'); if (b) { show(b.dataset.f); $('scene').scrollIntoView({block: 'start', behavior: 'smooth'}); } };
$('today').onsubmit = e => { e.preventDefault(); busy?.abort(); if (build()) { open(); $('scene').scrollIntoView({block: 'nearest', behavior: 'smooth'}); } };

// ---- the rest of the page comes from status.json, which is rewritten at every release
for (const k of ['good', 'who', 'need', 'foot']) $(k === 'foot' ? 'foot' : k + 'in').innerHTML = status.html[k];

const boot = d => { if (d?.form) for (const id in d.form) if ($('f_' + id)) $('f_' + id).value = d.form[id] ?? '';
  if (build()) { open(); if (d?.log?.length) { history = d.log; $('log').replaceChildren(); for (const h of history) h.who === 'you' ? add('you', esc(h.text)) : add('us', shown(h.say)); } } $('msg').value = d?.msg ?? ''; };
self.claude?.hot?.snapshot?.(() => ({form: Object.fromEntries(Object.keys(status.fields).map(id => [id, $('f_' + id)?.value])), log: history, msg: $('msg').value}));
self.claude?.hot?.ready ? self.claude.hot.ready(boot) : boot(self.claude?.hot?.data ?? {});
how();
self.claude?.use?.('sample').then(s => { ask = s; how(); }).catch(() => {});
