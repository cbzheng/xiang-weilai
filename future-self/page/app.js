import {forecast, hundred, facts as makeFacts, guesses} from './talk/futures.js';
import {fill, number} from './talk/form.js';
import {render, spell, CODE, tidy} from './talk/facts.js';
import {speak} from './talk/voice.js';
import {crowd} from './crowd.js';

const $ = id => document.getElementById(id);
const esc = s => String(s).replace(/[&<>"']/g, c => ({'&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;'}[c]));
const get = f => fetch(f).then(r => { if (!r.ok) throw Error(f); return r.json(); });
const coming = get('model.json'), status = await get('status.json');      // the model is large: the form and the text do not wait for it
coming.catch(() => {});                                                   // said below, where it is awaited
let model = null;
const YEAR = new Date().getFullYear();
const scene = crowd($('crowd'), $('cap'));
let F = null, people = null, history = [], ask = null, busy = null;

// ---- where they are today, as sentences
const box = (id, f) => f.kind === 'pick' ? `<select id="f_${id}" aria-label="${esc(id)}">${f.options.map(o => `<option value="${esc(o[0])}">${esc(o[1])}</option>`).join('')}</select>`
  : `<input id="f_${id}" inputmode="decimal" style="width:${f.w ?? 3.6}em" aria-label="${esc(f.label)}">`;
$('today').innerHTML = status.form.map(s => s.replace(/\{(\w+)\}/g, (m, id) => box(id, status.fields[id]))).map(s => `<span>${s}</span>`).join(' ') +
  (status.guess?.length ? `<fieldset id="guess"><legend>Before you look: how many of the hundred of you, five years on, will…</legend>${status.guess.map(g =>
    `<label>${esc(g.text)} <input id="f_${g.id}" inputmode="numeric" style="width:3.2em"></label>`).join(' ')}</fieldset>` : '') +
  `<div class="row"><button class="go" id="go">Show me the hundred</button><span class="note" id="formnote">${esc(status.formnote)}</span></div>`;
const ids = [...Object.keys(status.fields), ...(status.guess || []).map(g => g.id)];
const typed = () => Object.fromEntries(ids.map(id => [id, $('f_' + id)?.value ?? '']));
const put = v => { for (const id of ids) if ($('f_' + id) && v?.[id] != null) $('f_' + id).value = v[id]; };
put(Object.fromEntries(Object.entries(status.fields).map(([id, f]) => [id, f.start ?? ''])));
try { put(JSON.parse(localStorage.getItem('hundred-form-2') || 'null')); } catch {}
// Parts of a sentence that do not apply are hidden.
const fit = () => { const {inputs} = fill(status.fields, typed());
  for (const s of $('today').querySelectorAll('[data-if]')) s.hidden = !(inputs[s.dataset.if] > 0); };
$('today').addEventListener('input', fit); fit();

const near = (age, id) => {   // people that age overall, from the survey itself
  const t = model.overall?.[id]; if (!t) return null;
  const k = Object.keys(t).map(Number).sort((a, b) => Math.abs(a - age) - Math.abs(b - age))[0];
  return t[k];
};

function build() {
  if (!model) return false;
  const raw = typed(), {inputs, you} = fill(status.fields, raw), note = $('formnote');
  if (inputs.age == null || inputs.age < model.ages[0] || inputs.age > model.ages[1]) {
    note.textContent = `Give an age from ${model.ages[0]} to ${model.ages[1]}. The model has not followed enough people outside that.`;
    $('f_age').focus(); return false;
  }
  note.textContent = status.formnote;
  try { localStorage.setItem('hundred-form-2', JSON.stringify(raw)); } catch {}
  const said = {};
  for (const g of status.guess || []) { const v = number(raw[g.id]); if (v != null && v >= 0 && v <= 100) said[g.set || g.id] = Math.round(v); }
  const inp = {...model.fixed, ...inputs, born: YEAR - inputs.age};         // the year of birth, for a model that asks for it
  // The survey asked people for their own chances only up to a certain age; beyond it they are shown but not used.
  if (inputs.age <= (model.guess_until ?? 0)) for (const k in said) if (model.x.some(x => x.id === k)) inp[k] = said[k] / 100;
  people = hundred(model, forecast(model, inp), Math.round(inputs.age * 1000 + (inputs.hours ?? 0) * 7 + (inputs.pay ?? 0)));
  F = makeFacts(model, people, {age: Math.round(inputs.age), year: YEAR, you, raw: inp,
    overall: Object.fromEntries([...model.y, ...(model.derived || [])].map(y => [y.id, near(inputs.age, y.id)]).filter(([, v]) => v != null))});
  const G = guesses(model, F, said, inputs), all = [...(model.derived || []), ...model.y];
  for (const y of model.y) if (F.spans[y.id]) F.spans[y.id].without = y.without;
  scene.set(people, F);
  $('views').innerHTML = [['', 'All of you'], ...(status.order || all.map(y => y.id)).map(id => all.find(y => y.id === id)).filter(y => y && (F.odds[y.id] || F.spans[y.id])).map(y => [y.id, y.short])]
    .map(([id, t]) => `<button type="button" data-v="${id}" aria-pressed="false">${esc(t)}</button>`).join('');
  $('yours').innerHTML = G.length ? '<h3>Your guess and theirs</h3>' + G.map(g => `<div class="fact"><b>${g.said}</b> you said would ${esc(g.text)}. <b>${g.counted}</b> of the hundred do.` +
    (g.others ? `<span class="note">In the survey, of ${esc(g.others.who)} and put it at about ${g.others.said} in 100, it came true for ${g.others.happened} in 100.</span>` : '') + '</div>').join('') : '';
  $('list').innerHTML = [...Object.entries(F.odds).map(([id, o]) =>
    `<div class="fact"><b>${esc(spell(F, id))}</b> ${esc(o.yes)}${o.all != null ? `<span class="note">For people that age overall: ${o.all} in 100.</span>` : ''}</div>`),
  ...(F.held || []).map(id => `<div class="fact">${esc(F.notes[id].text[0].toUpperCase() + F.notes[id].text.slice(1))}.</div>`),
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
  if (!text.trim() || busy || !F) return;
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
for (const [k, id] of [['proof', 'proof'], ['good', 'goodin'], ['who', 'whoin'], ['need', 'needin'], ['foot', 'foot']]) $(id).innerHTML = status.html[k];

$('cap').textContent = 'Working out your hundred…';
try { model = await coming; } catch (e) { $('cap').textContent = 'The model did not load. Please load the page again.'; throw e; }
$('cap').textContent = '';
const boot = d => { put(d?.form); fit();
  if (build()) { open(); if (d?.log?.length) { history = d.log; $('log').replaceChildren(); for (const h of history) h.who === 'you' ? add('you', esc(h.text)) : add('us', shown(h.say)); } }
  $('msg').value = d?.msg ?? ''; };
self.claude?.hot?.snapshot?.(() => ({form: typed(), log: history, msg: $('msg').value}));
self.claude?.hot?.ready ? self.claude.hot.ready(boot) : boot(self.claude?.hot?.data ?? {});
how();
self.claude?.use?.('sample').then(s => { ask = s; how(); }).catch(() => {});
