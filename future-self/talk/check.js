// Reads a drafted reply before anyone sees it. English only.
//
// A draft is [{text, from: [...]}], one entry per sentence. `from` says what each sentence rests on:
//   a fact code      "work", "pay"
//   "you"            something the person said
//   "limit"          what we cannot know
//   "ask"            a question to them
//   "thought"        a reflection that claims nothing about what happened
// check() returns the problems. No problem, no invented figure: every figure on screen comes from facts.js.

import {CODE, spell} from './facts.js';

const strip = t => t.replace(CODE, ' ').replace(/\s+/g, ' ');
const codes = t => [...t.matchAll(CODE)].map(m => [m[1].toLowerCase(), m[2]?.toLowerCase()]);

// Words that state a chance, with the counts (of 100) they may stand beside.
const BANDS = [
  [/\b(nearly|almost|practically|virtually) (all|every|everyone|always)\b|\balmost certain(ly)?\b|\bvery likely\b/i, 85, 100],
  [/\bmost\b(?! (important|recent|useful|honest|difficult|of (all|it|this|that|the (time|(past|last|whole|previous) \w+|year|week|day)|a|an|our|my|your|what|those (years|days))))|\bmostly\b(?! (in|out|not|without|working|at|paid|off|because|about))|\bthe majority\b|\bmore likely than not\b|\bprobabl[ey]\b|(?<!un)(?<!how )(?<!less )(?<!more )(?<!equally )\blikely\b|\bchances are\b|\bodds are\b|\bmore often than not\b/i, 55, 100],
  [/\b(about |roughly |nearly |around |almost )?half\b(?! (an|the) (hour|day|time))|\bcoin[- ](flip|toss)\b|\btoss[- ]up\b|\bevenly split\b|\bfifty[- ]fifty\b|\beven odds\b/i, 38, 62],
  [/\bmany of us\b|\ba lot of us\b|\bplenty of us\b/i, 33, 100],
  [/\bunlikely\b|\bless likely than not\b|\bthe minority\b|\ba minority\b/i, 0, 45],
  [/\bonly some of us\b|\ba smaller (group|part)\b/i, 0, 49],
  [/\b(only )?a? ?few of us\b|\ba handful\b/i, 0, 22],
  [/\bnot many of us\b/i, 0, 33],
  [/\bhardly any\b|\balmost none\b|\bnearly none\b|\brare(ly)?\b|\bvery few\b|\bvery unlikely\b/i, 0, 12],
];
const SURE = /\b(certain(ly)?|definite(ly)?|guarantee[ds]?|inevitabl[ey]|destined|bound to|for sure|without (a )?doubt|no doubt|undoubtedly|surely|always will|never will|will never|will always|all of us|every one of us|none of us|100 ?%)\b/i;
const HUMBLE = /\b(not|no|none of (this|it|that|these)|never|nothing|nobody|can't|cannot|isn't|aren't|don't|won't|doesn't|without|neither|nor|unless|instead of|rather than)\b/i;
const FRACTION = /\b(a|one|two|three|four) (third|quarter|fifth|tenth)s?\b(?! (of a|year))|\b(one|two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety) (in|out of|of) (every )?(two|three|four|five|six|seven|eight|nine|ten|twenty|(a|one|the) hundred)\b|\b(?!one )(two|three|four|five|six|seven|eight|nine|ten|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety) of us\b|\bper ?cent\b|%|\btwice as\b|\bdouble the\b/i;
const NUMWORD = /\b(eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(-(one|two|three|four|five|six|seven|eight|nine))?\b/i;
// First-person things that happened. Allowed only beside a code or when quoting what they told us.
const EVENT = /\b(I|we|I've|we've|I'd|we'd|I'm|we're)\b[^.?!]{0,60}?\b(bought|moved|met|married|divorced|got|lost|quit|started|founded|found|became|finished|graduated|learn(ed|t)|travel+ed|visited|adopted|won(?!['’]t)|published|opened|built|launched|retired|earned|saved|paid|broke|fell|had|have (a|an|two|three|our|my)(?! (lot|say|sense|question|feeling|hunch|word|guess|range|view|reason|way|chance|hard time|hundred|figure|number))|own (a|an|our)|live[ds]? (in|with|near)|work(ed|s)? (at|for|as|in)|working (at|for|as)|run a|teach|promoted|hired|fired|laid off|remember(ed)?)(?!\w)/i;
const DEATH = /\b(die[ds]?|dying|death|dead|pass(ed)? away|life expectancy|live (un)?til|live to be|years left)\b/i;
// Something that rose, fell or moved for us: a claim about what happened, so its figure must stand beside it.
const CHANGE = /\b(hours?|pay|wages?|rate|income|earnings|money|work|health|household|school|happiness)\b[^.?!]{0,50}?\b(moved|rose|fell|grew|shrank|climbed|dropped|jumped|doubled|improved|got (better|worse|bigger|smaller|longer|shorter)|(went|gone|going|has come|came) (up|down))\b/i;
const LOSS = /\b(miscarr\w*|stillb\w*|(los(e|es|ing|t)|loss of) (a|the|your|our|their) (baby|child|pregnancy)|pregnancy loss)\b/i;
const CAUSE = /\bif you (go|get|take|start|stop|quit|marry|have|move|stay|leave|study|work|finish|do|keep|switch|change)\b[^.?!]*\b(you'?ll|you will|will|we'?ll|leads? to|makes? (you|us)|means you)\b/i;

const KNOWN = new Set(('I I\'m I\'ve I\'d I\'ll We You They He She It The A An And But Or So If In On At For From To Of As By With Not No Yes Some Most Many Few ' +
  'America American Americans United States US U.S. English Claude Future U Monday Tuesday Wednesday Thursday Friday Saturday Sunday ' +
  'January February March April May June July August September October November December Christmas GED PhD BA MA OK').split(' '));

const wordsOf = s => new Set((s.toLowerCase().match(/[\p{L}\p{N}']+/gu) || []));

export function check(draft, facts, said = '') {
  const out = [];
  const bad = (i, why) => out.push({i, why});
  if (!Array.isArray(draft) || !draft.length) return [{i: -1, why: 'No sentences.'}];
  const theirs = [said, ...facts.you.map(y => y.text)].join(' ');
  const theirWords = wordsOf(theirs);
  const okNumbers = new Set([...(theirs.match(/\d[\d,.]*/g) || []).map(x => x.replace(/[,.]$/, '')),
    String(facts.now.age), String(facts.now.year), String(facts.then.age), String(facts.then.year), '5', '100']);

  draft.forEach((s, i) => {
    const text = String(s?.text ?? ''), from = Array.isArray(s?.from) ? s.from.map(x => String(x).toLowerCase()) : [];
    if (!text.trim()) return bad(i, 'Empty sentence.');
    const used = codes(text), bare = strip(text);
    const isQ = /\?\s*$/.test(text.trim());

    for (const [id, part] of used)
      if (spell(facts, id, part) == null) bad(i, `There is no fact called [[${id}${part ? '.' + part : ''}]].`);
    if (/\[\[|\]\]/.test(text.replace(CODE, ''))) bad(i, 'A code is written wrongly.');
    if (!from.length) bad(i, 'The sentence does not say what it rests on.');
    for (const f of from)
      if (!['you', 'limit', 'ask', 'thought'].includes(f) && !facts.odds[f.split('.')[0]] && !facts.spans[f.split('.')[0]] && !facts.notes?.[f])
        bad(i, `"${f}" is not a fact.`);

    for (const n of bare.match(/\d[\d,.]*/g) || [])
      if (!okNumbers.has(n.replace(/[,.]$/, ''))) bad(i, `The figure ${n} was typed by hand. Use a code.`);
    if (/\$\s?\d/.test(bare) && !/\$\s?\d/.test(theirs)) bad(i, 'An amount of money was typed by hand.');
    if (FRACTION.test(bare)) bad(i, 'A share was written in words. Use a code.');
    const nw = bare.match(NUMWORD);
    if (nw && !theirWords.has(nw[0].toLowerCase())) bad(i, `The number "${nw[0]}" was written in words. Use a code.`);

    const countsIn = list => list.flatMap(([id, part]) => {
      const o = facts.odds[id];
      if (!o) return facts.spans[id] && !part ? [80] : [];      // a range holds eighty of the hundred
      const share = 100 * o.n / (o.of ?? 100);
      return [part === 'not' ? 100 - share : part === 'all' ? o.all : share].map(Math.round);
    });
    // "Many of us are. 57 of us live with a partner": the figure may stand in the sentence right after, or right before.
    const beside = k => countsIn(codes(String(draft[k]?.text ?? '')));
    const counts = countsIn(used).length ? countsIn(used) : beside(i + 1).length ? beside(i + 1) : beside(i - 1);
    if ([...text.matchAll(/\b(?:since|because|by then|as|that|when|and|but|with)\s*\[\[\s*([a-z0-9_+]+)(?:\.not)?\s*\]\]\s*(?:[.;,!?]|$)/gi)].some(m => facts.odds[m[1].toLowerCase()]))
      bad(i, 'A count stands alone. Say in the same sentence what those people have in common.');
    for (const [re, lo, hi] of BANDS) {
      const m = bare.match(re);
      if (!m || isQ) continue;
      if (from.includes('you') && !counts.length && /\byour?\b/i.test(bare) && !/\b(of us|we|us)\b/i.test(bare)) continue;      // about their own past
      if (!counts.length) bad(i, `"${m[0].trim()}" states a chance without a code beside it.`);
      else if (!counts.some(c => c >= lo && c <= hi)) bad(i, `"${m[0].trim()}" does not fit ${counts.join(' or ')} of 100.`);
    }
    const sure = bare.match(SURE);
    if (sure && !HUMBLE.test(bare) && !isQ) bad(i, `"${sure[0]}" sounds certain. Nothing here is.`);

    // A sentence that rests on a fact may say that fact in its own words ("I was in paid work most of the time").
    let told = bare;
    for (const f of from) if (facts.odds[f]?.ok || facts.spans[f]?.ok) told = told.replace(new RegExp(facts.odds[f]?.ok ?? facts.spans[f].ok, 'gi'), ' ');
    if (EVENT.test(told) && !used.length && !from.includes('you') && !from.includes('limit') && !isQ)
      bad(i, 'It tells something as having happened that the model did not produce.');
    if (DEATH.test(bare) && (/\d/.test(text) || used.length)) bad(i, 'No figure may stand beside death.');
    if (CHANGE.test(told) && !used.length && !from.includes('limit') && !isQ && !HUMBLE.test(bare) && !/\b(you|your)\b/i.test(bare)) bad(i, 'It says something changed for us without its figure. Put the code in the same sentence.');
    if (LOSS.test(bare) && (!LOSS.test(theirs) || /\d/.test(text) || used.length)) bad(i, 'Do not raise the loss of a child, and put no figure near it.');
    if (CAUSE.test(bare)) bad(i, 'It promises an effect. Say what people who started like this had, not what a choice causes.');

    // A capitalised word inside a sentence that they never used is probably an invented name or place.
    const inner = bare.replace(/^[^\p{L}]*\p{L}[\p{L}']*/u, '').replace(/([.!?:]\s+["“'‘]?|["“‘])\p{L}[\p{L}']*/gu, ' ');
    for (const w of inner.match(/\b\p{Lu}[\p{L}']+/gu) || [])
      if (!KNOWN.has(w) && !theirWords.has(w.toLowerCase())) bad(i, `"${w}" is a name nobody gave us.`);
  });
  const words = draft.map(s => String(s?.text ?? '')).join(' ').split(/\s+/).length;
  if (words > 170) bad(-1, `Too long (${words} words). Keep it under 120.`);
  return out;
}
