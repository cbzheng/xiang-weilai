// Conversation test bench.
//   node prompt.mjs new  <person.json>            prints the exact instructions the page sends
//   node prompt.mjs old  <person.json>            prints the comparison: a future self from a prompt and a profile, no life model
//   node prompt.mjs check <person.json> <replies.json>   runs the page's check on each reply and prints what would be shown
// person.json: {"form": {...}}. replies.json: [{"message": "...", "reply": "raw text"}]
import {readFileSync} from 'node:fs';
import {fileURLToPath} from 'node:url';
import {forecast, hundred, facts as makeFacts, guesses} from '../../talk/futures.js';
import {fill} from '../../talk/form.js';
import {rules, parse} from '../../talk/voice.js';
import {check} from '../../talk/check.js';
import {care} from '../../talk/care.js';
import {render} from '../../talk/facts.js';

const here = p => fileURLToPath(new URL(p, import.meta.url));
const pageModel = JSON.parse(readFileSync(here('../../page/model.json'))), pageStatus = JSON.parse(readFileSync(here('../../page/status.json')));
// person.form: what was picked or typed on the page, by field id; person.guess: {own_married: 80, ...}
export function build(form, guess = {}, model = pageModel, status = pageStatus) {
  const {inputs, you} = fill(status.fields, form), inp = {...model.fixed, ...inputs};
  if (inputs.age <= (model.guess_until ?? 0)) for (const k in guess) if (model.x.some(x => x.id === k)) inp[k] = guess[k] / 100;
  const near = id => { const t = model.overall?.[id]; if (!t) return null; const k = Object.keys(t).map(Number).sort((a, b) => Math.abs(a - inputs.age) - Math.abs(b - inputs.age))[0]; return t[k]; };
  const people = hundred(model, forecast(model, inp), Math.round(inputs.age * 1000 + (inputs.hours ?? 0) * 7 + (inputs.pay ?? 0)));
  const F = makeFacts(model, people, {age: Math.round(inputs.age), year: 2026, you, raw: inp,
    overall: Object.fromEntries([...model.y, ...(model.derived || [])].map(y => [y.id, near(y.id)]).filter(([, v]) => v != null))});
  guesses(model, F, guess, inputs);
  return F;
}
// How future selves are usually made today: a persona prompt and a profile (after MIT's Future You and similar tools).
export const oldRules = f => `You are the user's future self. You are them, five years from now, in ${f.then.year}, aged ${f.then.age}. Speak in the first person as their older self, warmly and naturally, as if you remember being them. Draw on your life in these five years to answer. Keep replies to two to five short sentences.

About them today:
${f.you.map(y => '- ' + y.text).join('\n')}`;

if (process.argv[1] === fileURLToPath(import.meta.url)) {
  const [, , what, person, replies] = process.argv, P = JSON.parse(readFileSync(person)), F = build(P.form, P.guess);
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
