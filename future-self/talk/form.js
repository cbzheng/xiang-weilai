// The short form: what was picked or typed -> model inputs, and the same thing in words for the conversation.
//
// fields = {id: {kind: 'number', set: 'pay', say: 'earns about ${} an hour', needs?: {work: 1}, lo?, hi?}
//          | {kind: 'pick', options: [[value, label, {inputs it sets}, what to say?]]}}
// A field whose `needs` is not met does not apply and is left out.

export function fill(fields, raw) {
  const inputs = {}, you = [];
  for (const [id, f] of Object.entries(fields)) {
    if (f.kind !== 'pick') continue;
    const o = f.options.find(o => o[0] === String(raw[id] ?? ''));
    if (!o || o[0] === '') continue;
    Object.assign(inputs, o[2] || {});
  }
  const applies = f => !f.needs || Object.entries(f.needs).every(([k, v]) => v === '+' ? inputs[k] > 0 : inputs[k] === v);
  for (const [id, f] of Object.entries(fields)) {
    if (!applies(f)) continue;
    if (f.kind === 'pick') {
      const o = f.options.find(o => o[0] === String(raw[id] ?? ''));
      if (o && o[0] !== '' && o[3]) you.push({id, text: o[3]});
      continue;
    }
    const v = number(raw[id]);
    if (v == null) continue;
    const c = Math.min(f.hi ?? Infinity, Math.max(f.lo ?? -Infinity, v));
    if (f.set) inputs[f.set] = c / (f.per ?? 1);
    if (f.say) you.push({id, text: f.say.replace('{}', c.toLocaleString('en-US'))});
  }
  return {inputs, you};
}

export const number = t => {
  const s = String(t ?? '').trim().replace(/[$,%\s]/g, '');
  return s === '' || Number.isNaN(+s) ? null : +s;
};
