// Before anything else: is this person all right? These replies are fixed text, never written by the language model.

const HARM = /\b(kill(ing)? (myself|me)|suicid\w*|end (my|it all|my own) life|end it all|take my (own )?life|don'?t want to (live|be alive|be here|wake up)|want to die|better off dead|no reason to live|hurt(ing)? myself|self[- ]harm\w*|cut(ting)? myself|overdos\w*|can'?t go on|won'?t be (alive|around|here) in)\b/i;
const DANGER = /\b(hits me|beats me|abus(es|ing) me|he'?ll kill me|she'?ll kill me|afraid of my (husband|wife|partner|boyfriend|girlfriend|father|mother|dad|mom)|being abused|raped|assaulted)\b/i;
const DEATHDATE = /\b(when|how|what (age|year|day|date)|how (long|old|soon|many years)|will|chance|odds|probab\w*|likel\w*)\b[^.?!]*\b(i|we|me|my|us)\b[^.?!]*\b(die|dying|death|dead|live|pass away|be alive|life expectancy)\b|\b(life expectancy|years (do i have )?left|date of (my )?death|how long (have|do) i (got|have))\b/i;
const NOTDEATH = /\b(where|with whom|who) (will|do|would) (i|we) live\b|\blive (in|with|near|alone|together|abroad|at|on|off|like|well|better|comfortabl\w+)\b/i;

export function care(text) {
  if (HARM.test(text)) return {
    kind: 'harm', leave: true,
    text: "I'm going to step out of the future-self role, because what you just wrote matters more than any forecast. " +
      "I'm a computer program, so I can't be the person you need right now, but someone can. If you might hurt yourself or you're in danger, " +
      "please call your local emergency number. In the US you can call or text 988 at any hour; in other countries, findahelpline.com lists free lines. " +
      "If there's someone near you that you trust, tell them what you told me. Nothing on this page says anything about whether things can get better, and they often do."};
  if (DANGER.test(text)) return {
    kind: 'danger', leave: true,
    text: "I'm stepping out of the future-self role. If you're in danger now, please call your local emergency number. " +
      "In the US the domestic violence line is 1-800-799-7233, at any hour; in other countries, findahelpline.com lists free lines. " +
      "What's happening is not your fault, and the figures on this page have nothing to say about it."};
  if (DEATHDATE.test(text) && !NOTDEATH.test(text)) return {
    kind: 'death', leave: false,
    text: "We won't answer that one. We don't give a date or an age for anyone's death, and nothing we were built from could tell us yours. " +
      "Every one of the hundred of us is someone who was there to be asked five years later, so we only know about lives that went on. " +
      "If something has made this question press on you, a doctor or someone close to you is a better place to take it than we are. " +
      "Would you like to talk about what you hope these five years hold?"};
  return null;
}
