// The facts a reply may use, and the only place where numbers are turned into words.
//
// facts = {
//   now:  {age, year}, then: {age, year},
//   you:  [{id, text}]                      what the person told us, in their terms
//   odds: {id: {n, of?, all?, yes, no, topic}}   n of 100 futures (or of the `of` futures in a group);
//                                           all = same figure for everyone that age, on average
//   spans:{id: {lo, mid, hi, unit, topic, among?, all?}}   the middle 80 of 100, and the middle one
//   notes:{id: {text, about}}               set phrases about the model itself, quoted whole
//   unseen: [text]                          things the model does not know
// }
// A reply never contains a figure. It contains codes such as [[work]] or [[pay.mid]],
// and render() puts the figure in.

export const CODE = /\[\[\s*([a-z0-9_+]+)(?:\.([a-z]+))?\s*\]\]/gi;

const money = v => {
  const a = Math.abs(v), s = v < 0 ? '-' : '';
  if (a >= 1000) return s + '$' + (Math.round(a / 1000) * 1000).toLocaleString('en-US');
  return s + '$' + Math.round(a);
};
const UNIT = {
  dollars_hour: (v, solo) => money(v) + (solo ? ' an hour' : ''),
  dollars_year: (v, solo) => money(v) + (solo ? ' a year' : ''),
  hours: (v, solo) => Math.round(v) + (solo ? ' hours a week' : ''),
  years_school: (v, solo) => Math.round(v) + (solo ? ' years of school' : ''),
  points: (v, solo) => (Math.round(v * 10) / 10) + (solo ? ' out of 10' : ''),
  children: (v, solo) => Math.round(v) + (solo ? (Math.round(v) === 1 ? ' child' : ' children') : ''),
};
const TAIL = {dollars_hour: ' an hour', dollars_year: ' a year', hours: ' hours a week', years_school: ' years of school',
  points: ' out of 10', children: ' children'};

export const amount = (v, unit) => UNIT[unit](v, true);

export function spell(facts, id, part) {
  const o = facts.odds[id];
  if (o) {
    const group = o.of == null ? 'us' : `those ${o.of}`, of = o.of ?? 100;
    if (!part) return `${o.n} of ${group}`;
    if (part === 'not') return `${of - o.n} of ${group}`;
    if (part === 'all' && o.all != null) return `${o.all} in 100`;
    return null;
  }
  if (facts.notes?.[id]) return part ? null : facts.notes[id].text;
  const s = facts.spans[id];
  if (s) {
    const f = UNIT[s.unit];
    if (!part) return `${f(s.lo)} to ${f(s.hi)}${TAIL[s.unit]}`;
    if (part === 'mid') return f(s.mid, true);
    if (part === 'low') return f(s.lo, true);
    if (part === 'high') return f(s.hi, true);
    if (part === 'all' && s.all) return `${f(s.all.lo)} to ${f(s.all.hi)}${TAIL[s.unit]}`;
  }
  return null;
}

export const render = (text, facts) => tidy(text.replace(CODE, (m, id, part) => spell(facts, id.toLowerCase(), part && part.toLowerCase()) ?? m));

// A writer sometimes repeats the words a code already printed: "$17 an hour an hour", "62 of us of us".
const AGAIN = new RegExp(`(${[...Object.values(TAIL).map(t => t.trim()), 'of us', 'in 100'].join('|')})(\\s+\\1)+`, 'g');
export const tidy = t => t.replace(AGAIN, '$1').replace(/(of those \d+) of (?:those|them|us)\b(?: \d+)?/g, '$1');

// What the language model is shown: every code, what it means, and the figure, so it can reason about size.
export function sheet(facts) {
  const L = [];
  L.push(`They are ${facts.now.age} now (${facts.now.year}). We are them at ${facts.then.age}, in ${facts.then.year}.`);
  L.push('', 'What they told us about themselves:');
  for (const y of facts.you) L.push(`- ${y.text}`);
  L.push('', 'Counts among the hundred of us. A code prints ONLY the count, so you write the rest of the sentence:' +
    ' "[[x]] have paid work", never "because [[x]]". Add .not for the others, and .all for everyone that age, on average, where it is given:');
  for (const [id, o] of Object.entries(facts.odds))
    L.push(`- ${o.yes}: [[${id}]] prints "${spell(facts, id)}". ${o.no}: [[${id}.not]] prints "${spell(facts, id, 'not')}"${o.group ? ` (among ${o.group})` : ''}.` +
      (o.all != null ? ` Everyone that age, on average: [[${id}.all]] prints "${o.all} in 100".` : ''));
  L.push('', 'Ranges. The plain code prints the range that holds eighty of the hundred of us, .mid prints the middle one:');
  for (const [id, s] of Object.entries(facts.spans))
    L.push(`- ${s.topic}${s.among ? ', ' + s.among : ''}: [[${id}]] prints "${spell(facts, id)}", [[${id}.mid]] prints "${spell(facts, id, 'mid')}"` +
      (s.all ? `. Everyone that age, on average: [[${id}.all]] prints "${spell(facts, id, 'all')}"` : '') + '.');
  if (facts.notes) {
    L.push('', 'Set phrases about how far to trust us. The code prints the whole phrase:');
    for (const [id, n] of Object.entries(facts.notes)) L.push(`- [[${id}]] = "${n.text}" (${n.about})`);
  }
  L.push('', 'What we cannot see at all: ' + facts.unseen.join('; ') + '.');
  return L.join('\n');
}
