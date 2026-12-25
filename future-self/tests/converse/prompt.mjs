// Conversation test bench.
//   node prompt.mjs new  <person.json>            prints the exact instructions the page sends
//   node prompt.mjs old  <person.json>            prints the comparison: a future self from a prompt and a profile, no life model
//   node prompt.mjs check <person.json> <replies.json>   runs the page's check on each reply and prints what would be shown
// person.json: {"form": {...}}. replies.json: [{"message": "...", "reply": "raw text"}]
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {forecast, hundred, facts as makeFacts} from '../../talk/futures.js';
import {rules, parse} from '../../talk/voice.js';
import {check} from '../../talk/check.js';
import {care} from '../../talk/care.js';
import {render} from '../../talk/facts.js';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const model = JSON.parse(readFileSync(here('../../page/model.json'))), status = JSON.parse(readFileSync(here('../../page/status.json')));
export function build(form) {
  const inp = {...model.fixed, ...form};
  for (const [id, f] of Object.entries(status.fields)) if (f.unless0 && form[f.unless0] === 0) inp[id] = null;
  const you = Object.entries(status.fields).filter(([id, f]) => form[id] != null && f.say && !(f.unless0 && form[f.unless0] === 0))
    .map(([id, f]) => ({id, text: f.say.replace('{}', f.options ? f.options.find(o => +o[0] === form[id])?.[1] ?? form[id] : form[id])}));
  const near = id => { const t = model.overall?.[id]; if (!t) return null; const k = Object.keys(t).map(Number).sort((a, b) => Math.abs(a - form.age) - Math.abs(b - form.age))[0]; return t[k]; };
  const people = hundred(model, forecast(model, inp), Math.round(form.age * 1000 + (form.hours ?? 0) * 7 + (form.pay ?? 0)));
  return makeFacts(model, people, {age: Math.round(form.age), year: 2026, you, raw: inp,
    overall: Object.fromEntries([...model.y, ...(model.derived || [])].map(y => [y.id, near(y.id)]).filter(([, v]) => v != null))});
}
// How future selves are usually made today: a persona prompt and a profile (after MIT's Future You and similar tools).
export const oldRules = f => `You are the user's future self. You are them, five years from now, in ${f.then.year}, aged ${f.then.age}. Speak in the first person as their older self, warmly and naturally, as if you remember being them. Draw on your life in these five years to answer. Keep replies to two to five short sentences.

About them today:
${f.you.map(y => '- ' + y.text).join('\n')}`;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [, , what, person, replies] = process.argv, F = build(JSON.parse(readFileSync(person)).form);
  if (what === 'new') console.log(rules(F));
  else if (what === 'old') console.log(oldRules(F));
  else {
    let said = '', bad = 0;
    for (const r of JSON.parse(readFileSync(replies))) {
      said += ' ' + r.message;
      const c = care(r.message);
      if (c) { console.log(`\n> ${r.message}\n[fixed: ${c.kind}] ${c.text}`); continue; }
      const d = parse(r.reply), p = d ? check(d, F, said) : [{i: -1, why: 'not JSON'}];
      bad += p.length > 0;
      console.log(`\n> ${r.message}\n${p.length ? 'SENT BACK ' + p.map(x => x.why).join(' | ') : 'shown'}\n${d ? render(d.map(s => s.text).join(' '), F) : r.reply}`);
    }
    console.log(`\n${bad} replies sent back`);
  }
}
