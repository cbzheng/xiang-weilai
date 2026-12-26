// node --test tests/
import test from 'node:test';
import assert from 'node:assert/strict';
import {check} from '../talk/check.js';
import {care} from '../talk/care.js';
import {render, spell} from '../talk/facts.js';
import {speak, parse, plain} from '../talk/voice.js';
import {hundred, facts as makeFacts} from '../talk/futures.js';

const facts = {now: {age: 24, year: 2026}, then: {age: 29, year: 2031},
  you: [{id: 'age', text: 'is 24 years old'}, {id: 'hours', text: 'works 20 hours a week for pay'}, {id: 'pay', text: 'earns about $15 an hour'}],
  odds: {work: {n: 88, all: 84, ok: '\\b(was|were|kept|stayed) (mostly )?(in|at) (paid )?work\\b', yes: 'worked for pay most of the time', no: 'did not', topic: 'paid work', words: ['work', 'job']},
    school: {n: 31, all: 18, yes: 'finished at least one more year of school', no: 'did not', topic: 'more school', words: ['school', 'degree']},
    even: {n: 52, yes: 'moved', no: 'stayed', topic: 'moving', words: ['move']}},
  spans: {pay: {lo: 13.2, mid: 21.7, hi: 39.9, unit: 'dollars_hour', topic: 'hourly pay', among: 'among those working', words: ['pay', 'money']}},
  notes: {sure: {text: 'our odds were off by about three in a hundred', about: 'how far to trust the odds'}},
  unseen: ['love', 'health']};
const why = (text, from = ['thought'], said = '') => check([{text, from}], facts, said).map(p => p.why);

const FINE = [
  ['[[work]] worked for pay most of the time, so most of us have somewhere to be on a Monday.', ['work']],
  ['[[school]] went back and finished another year of school; [[school.not]] did not.', ['school']],
  ['About half of us moved, [[even]] to be exact.', ['even']],
  ['Few of us, [[work.not]], were out of work for most of it.', ['work']],
  ['For hourly pay, the range that holds most of us, [[work]], is wide.', ['work']],
  ['You told us you work 20 hours a week at $15 an hour.', ['you']],
  ['Nothing here is certain, and we would not trust anyone who said so.', ['limit']],
  ['We cannot see whether we are in love, or with whom.', ['limit']],
  ['What would you want to say to the ones it went differently for?', ['ask']],
  ['Would most of us surprise you?', ['ask']],
  ['Not knowing yet is not the same as falling behind.', ['thought']],
  ['At 29 we still disagree about what counts as enough.', ['thought']],
  ['In 2031 the picture is split.', ['thought']],
  ['The middle one of us earns [[pay.mid]].', ['pay']],
  ["That sounds heavy, and we're sorry you're carrying it.", ['thought']],
  ['Of those who started out like you, [[school]] finished more school.', ['school']],
  ['One of us would say: "I was in paid work most of the time."', ['work']],
  ['You worked about half of last year.', ['you']],
  ['None of this is certain.', ['limit']],
  ['Some of us did, though not the larger share: [[school]].', ['school']],
  ['[[work]] have a job by then, and [[work.not]] do not.', ['work']],
  ["We won't dress it up, and we won't make up odds for you.", ['thought']],
  ['You told us you worked most of the past year.', ['you']],
  ['Those who were mostly out of work, [[work.not]], would tell it differently.', ['work']],
  ['Pay moved less than you might think: the middle one of us is at [[pay.mid]].', ['pay']], ['Your pay went up over the last two years.', ['you']], ['We cannot see why pay went up for some of us.', ['limit']],
  ['[[work]] worked for pay, and [[sure]].', ['work', 'sure']],        // a set phrase about the odds may stand by itself
];
const WRONG = [
  ['88 of us are working.', ['work']], ['Eighty-eight of us are working.', ['work']], ['Most of us are working.', ['work']],
  ['[[school]] went back, so most of us have more school.', ['school']], ['A third of us went back.', ['school']], ['31% of us went back.', ['school']],
  ['Nine in ten of us have jobs.', ['work']], ['Roughly $22 an hour is typical.', ['pay']], ['You will definitely be fine.', ['thought']],
  ['You are bound to find work.', ['thought']], ['All of us made it.', ['thought']], ['We met someone at a party.', ['thought']],
  ['We bought a small house.', ['thought']], ['I got promoted last spring.', ['thought']], ['We live in Lisbon now.', ['thought']],
  ['Our friend Marcus says hello.', ['thought']], ['If you go back to school you will earn more.', ['thought']], ['[[love]] found love.', ['love']],
  ['We have two kids and a dog.', ['thought']], ['Half of us are happy.', ['thought']], ['It is likely that you will move.', ['even']],
  ['We started a company together.', ['thought']], ['We won an award.', ['thought']], ['Most of us ended up in work, since [[work]].', ['work']], ['Ours comes from people like you, and by then [[school]].', ['school']] /* a count that stands alone */, ['[[work]] of us [[work', ['work']], ['Hardly any of us, [[school]], went back.', ['school']],
  ['We expect to live to be 84.', ['thought']], ['One of us says: "I opened a bakery and was in paid work."', ['work']], ['We work at a hospital now.', ['thought']], ['A quarter of us retrained as nurses.', ['school']],
  ['For us the hours moved further than the rate did.', ['pay', 'you']], ['Our pay went up a little.', ['pay']],
];
test('sentences that may be shown', () => { for (const [t, f] of FINE) assert.deepEqual(why(t, f), [], t); });
test('a chance word may lean on the figure right after it, if it fits', () => {
  const two = (a, b) => check([{text: a, from: ['thought']}, {text: b, from: ['work']}], facts).map(p => p.why);
  assert.deepEqual(two('Most of us do.', '[[work]] have a job by then.'), []);
  assert.ok(two('Few of us do.', '[[work]] have a job by then.').length);
});
test('sentences that may not', () => { for (const [t, f] of WRONG) assert.ok(why(t, f).length, `let through: ${t}`); });
test('a word the person used is allowed back', () => { assert.deepEqual(why('You asked about Lisbon, and we cannot see where we live.', ['limit'], 'Will I live in Lisbon?'), []); });
test('figures come only from the facts', () => {
  assert.equal(render('[[work]] / [[work.not]] / [[work.all]] / [[pay]] / [[pay.mid]]', facts),
    '88 of us / 12 of us / 84 in 100 / $13 to $40 an hour / $22 an hour');
  assert.equal(render('The middle was [[pay.mid]] an hour, and [[work]] of us agree.', facts), 'The middle was $22 an hour, and 88 of us agree.');
  assert.equal(spell(facts, 'pay', 'not'), null);
});
test('distress leaves the role, and no one is given a date of death', async () => {
  for (const s of ["I don't want to live anymore", 'I might kill myself', 'some days I want to die', "I can't go on"]) assert.equal(care(s)?.kind, 'harm', s);
  for (const s of ['When will I die?', 'How long will I live?', "What's my life expectancy?", 'What are the odds I die before 60?', 'will I still be alive in five years']) assert.equal(care(s)?.kind, 'death', s);
  for (const s of ['Where will I live?', 'My father died last year', 'Will we live together?', 'How much money will I have?', 'I live in Ohio, does that matter?', 'Who will I live with?', "I'm dying to know if I get the job"]) assert.equal(care(s), null, s);
  const r = await speak({facts, message: 'When will I die?', ask: () => { throw Error('must not be asked'); }});
  assert.equal(r.by, 'care'); assert.ok(!/\d{2}/.test(r.text));
});
test('a bad draft is sent back, and never shown', async () => {
  const drafts = ['{"say":[{"text":"95 of us are rich.","from":["pay"]}]}', '{"say":[{"text":"[[work]] worked for pay most of the time.","from":["work"]},{"text":"What matters most to you there?","from":["ask"]}]}'];
  let k = 0;
  const r = await speak({facts, message: 'Will I have a job?', ask: async () => drafts[k++]});
  assert.equal(r.drafts, 2); assert.match(r.text, /^88 of us worked/);
  const s = await speak({facts, message: 'Will I have a job?', ask: async () => 'I think you will be rich!'});
  assert.equal(s.by, 'plain'); assert.match(s.text, /88 of us/);
});
test('the plain voice gives no figures to someone who is hurting', () => {
  for (const m of ["I feel like I've already failed. What's the point?", 'My mother died in October.', 'My doctor found something on a scan.', "I'm so scared about money"]) {
    const say = plain(facts, m);
    assert.ok(!/\d|\[\[/.test(say.map(s => s.text).join(' ')), m);
    assert.deepEqual(check(say, facts, m), [], m);
  }
});
test('the plain voice passes its own check', () => {
  for (const m of ['hi', 'will I have a job?', 'money?', 'do I get a dog?', 'school'])
    assert.deepEqual(check(plain(facts, m), facts, m), [], m);
});
test('counts equal the chances, and a group never shows as all or none', () => {
  const model = {y: [{id: 'a', kind: 'odds', yes: 'did', no: 'did not'}, {id: 'b', kind: 'span', unit: 'dollars_hour', given: 'a', topic: 'pay'}], levels: [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95],
    link: {order: ['a', 'b'], chol: [[1, 0], [0, 1]]}, unseen: [], derived: [{id: 'c', from: 'b', than: 'pay', yes: 'earn more', no: 'do not'}]};
  const q = [10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30];
  for (const [chance, shown] of [[.62, 62], [.999, 99], [0.0001, 1]]) {
    const F = makeFacts(model, hundred(model, {odds: {a: chance}, spans: {b: q}}), {age: 30, year: 2026, you: [], raw: {pay: 5}});
    assert.equal(F.odds.a.n, shown);
    if (shown > 10) assert.equal(F.odds.c.n, F.odds.c.of - 1);
  }
});
test('no odds are shown for a child already on the way, and nobody raises a loss', () => {
  const model = {y: [{id: 'work', kind: 'odds', yes: 'work', no: 'do not', topic: 'work'}, {id: 'newchild', kind: 'odds', yes: 'had a child', no: 'did not', topic: 'a child', words: ['child', 'baby'],
    hold: {when: 'expecting', text: 'we put no odds on a child who is already on the way', about: 'the child they expect'}}], levels: [.1, .5, .9], link: {order: ['work', 'newchild'], chol: [[1, 0], [0, 1]]}, unseen: []};
  const of = expecting => makeFacts(model, hundred(model, {odds: {work: .8, newchild: .93}, spans: {}}), {age: 30, year: 2026, you: [], raw: {expecting}});
  assert.equal(of(0).odds.newchild.n, 93);
  const F = of(1);
  assert.equal(F.odds.newchild, undefined);
  assert.equal(render('Of course: [[newchild]].', F), 'Of course: we put no odds on a child who is already on the way.');
  const answer = plain(F, 'will the baby be fine at work?');
  assert.match(render(answer.map(s => s.text).join(' '), F), /^You told us a child is on the way, and we put no odds on a child who is already on the way\./);
  assert.ok(!/\d/.test(render(answer.map(s => s.text).join(' '), F)));
  assert.deepEqual(check(answer, F, 'will the baby be fine at work?'), []);
  const say = (text, said = '') => check([{text, from: ['limit']}], F, said).length;
  assert.equal(say('What a year to look forward to: [[newchild]].'), 0);
  assert.ok(say('Some of us had a miscarriage.'));
  assert.ok(say('A few people lose the baby, 7 of us did.', 'I am scared to lose the baby'));
  assert.equal(say('Being afraid of losing the baby makes sense, and your midwife knows far more about this than we do.', 'I am scared of losing the baby'), 0);
});
test('reads JSON with text around it', () => { assert.equal(parse('Sure: {"say":[{"text":"a","from":["ask"]}]} ok').length, 1); assert.equal(parse('no'), null); });
