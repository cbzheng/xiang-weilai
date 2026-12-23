// 外壳：换页、一屏一屏往下走、底部弹出的卡片，以及档案、书架、框架三个小页面。
{
  const { $, $$, ic, calm, init, ev } = window.Parts, S = window.Store, FT = window.FT, D = window.Day;
  const root = document.documentElement, body = document.body, only = body.dataset.only;
  const home = $('#home'), chap = $('#chapter'), page = $('#page'), next = $('#next'), segs = $('#segs'), barT = $('#bar-t');
  const LIVE = FT.live, pad = 64, glide = () => calm.matches ? 'auto' : 'smooth';
  const node = h => { const t = document.createElement('template'); t.innerHTML = h; return t.content; };
  let cur = null, list = [], acts = [], at = 0;
  /* 节号按读的顺序排 */
  const NO = {}; { const n = {}; FT.screens.forEach(([id]) => { if (/-\d\d$/.test(id)) NO[id] = `${+id.slice(2, 4)}.${n[id.slice(0, 4)] = (n[id.slice(0, 4)] || 0) + 1}`; }); }

  /* 一屏一屏走 */
  const top = el => el.getBoundingClientRect().top + scrollY;
  const goTo = (el, how = glide()) => { const y = Math.max(0, top(el) - (el === list[0] ? 60 : pad - 12)); scrollTo({ top: y, behavior: Math.abs(y - scrollY) > innerHeight * 1.6 ? 'auto' : how }); }; // 太远就直接到，不一路滑过去
  const here = () => { const y = innerHeight * .42; let n = 0; list.forEach((s, i) => { if (s.getBoundingClientRect().top <= y) n = i; }); return n; };
  const left = s => s.getBoundingClientRect().bottom - parseFloat(getComputedStyle(s).paddingBottom) > innerHeight; // 这一节还有没露出来的字
  const step = d => { const n = here(), r = list[n].getBoundingClientRect(); if (d > 0 && n === list.length - 1 && !left(list[n])) return; if (d > 0 && left(list[n])) return scrollBy({ top: Math.min(r.bottom - innerHeight + 24, innerHeight * .72), behavior: glide() }); const t = list[Math.max(0, Math.min(list.length - 1, n + d))]; if (t) goTo(t); };
  const mark = () => {
    if (!cur || chap.hidden) return; const n = here(), s = list[n], fresh = n !== at, q = s.getBoundingClientRect(), part = Math.max(.04, Math.min(1, (innerHeight - q.top) / (q.height + 40))); at = n;
    acts.forEach(a => { const i = a.list.indexOf(s), before = list.indexOf(a.list[0]) > n; a.b.style.transform = `scaleX(${before ? 0 : i < 0 ? 1 : (i + part) / a.list.length})`; }); side.mark?.(s.id);
    const r = next.getBoundingClientRect(), hit = [...$$('.btn:not(.line)', s), ...$$('.actend .btn', s.parentElement)].some(b => { const q = b.getBoundingClientRect(); return q.width && q.right > r.left && q.bottom > r.top - 6 && q.top < r.bottom + 6; });
    next.toggleAttribute('data-off', (n === list.length - 1 && !left(s)) || hit);
    if (!fresh) return; S.quiet('pos', { ...S.get('pos', {}), [cur]: s.id }); S.quiet('last', cur); try { history.replaceState(null, '', '#' + s.id); } catch { /* 有的窗口不让改地址 */ }
    if (n === list.length - 1 && !S.get('done', {})[cur]) S.set('done', { ...S.get('done', {}), [cur]: D.iso(D.day0()) });
  };
  /* 一节可能有好几屏长：记住停在这一节的哪一行，下次接着读就回到那里 */
  const spot = () => { if (cur && !chap.hidden && list[at]) S.quiet('spot', { ...S.get('spot', {}), [cur]: [list[at].id, +((scrollY - top(list[at])) / list[at].offsetHeight).toFixed(4)] }); };
  let tick = 0, idle = 0; addEventListener('scroll', () => { if (!tick) tick = requestAnimationFrame(() => { tick = 0; mark(); }); clearTimeout(idle); idle = setTimeout(() => { mark(); spot(); }, 160); }, { passive: true }); addEventListener('resize', () => mark());
  next.addEventListener('click', () => step(1));
  addEventListener('keydown', e => { if (!cur || chap.hidden || sheet.open || e.altKey || e.metaKey || e.ctrlKey || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return; if (e.key === 'ArrowRight') step(1); if (e.key === 'ArrowLeft') step(-1); });

  /* 从底部滑出的卡片。内容是从页面里搬过来的，关上时搬回去，这样里面做过的题还在。 */
  const sheet = $('#sheet'), sb = $('#sheet-b'), st = $('#sheet-t'), pile = [];
  const show = () => { const p = pile.at(-1); st.textContent = p.title; sb.replaceChildren(...p.nodes); sb.scrollTop = p.y || 0; };
  const open = (title, nodes, back) => { const p = pile.at(-1); if (p) p.y = sb.scrollTop; pile.push({ title, nodes: [...nodes], back }); show(); if (!sheet.open) { sheet.showModal(); root.style.overflow = 'hidden'; $('.x', sheet).focus({ preventScroll: true }); } };
  const pop = () => { const p = pile.pop(); if (!p) return; p.back?.append(...p.nodes); if (pile.length) show(); else { sb.replaceChildren(); root.style.overflow = ''; if (sheet.open) sheet.close(); } };
  const shut = () => { while (pile.length) pop(); };
  const zoomOpen = id => { const z = document.getElementById(id); if (z && z.childNodes.length) open(z.dataset.title || '放大', z.childNodes, z); };
  $('.x', sheet).addEventListener('click', pop); sheet.addEventListener('cancel', e => { e.preventDefault(); pop(); }); sheet.addEventListener('click', e => { if (e.target === sheet) shut(); });
  { const g = $('.gr', sheet); let y0 = null, dy = 0; g.style.touchAction = 'none'; g.addEventListener('pointerdown', e => { if (e.target.closest('button')) return; y0 = e.clientY; dy = 0; g.setPointerCapture(e.pointerId); sheet.style.transition = 'none'; }); g.addEventListener('pointermove', e => { if (y0 === null) return; dy = Math.max(0, e.clientY - y0); sheet.style.transform = `translateY(${dy}px)`; }); const up = () => { if (y0 === null) return; y0 = null; sheet.style.transition = sheet.style.transform = ''; if (dy > 90) shut(); }; g.addEventListener('pointerup', up); g.addEventListener('pointercancel', up); }

  document.addEventListener('click', e => {
    const b = e.target.closest('[data-sheet],[data-term],[data-step],[data-nextact],[data-goto],[data-say3]'); if (!b) return;
    if ('say3' in b.dataset) { const d = document.createElement('div'); d.className = 'stack'; d.style.gap = '18px'; open('说说读的感觉', [...node('<h2>哪里停下了，哪里划过去了，哪里想多看一点？</h2><p>前两个，这一页替你记着。第三个，粘贴以后补一句就行。</p>').childNodes, d]); talk(d); }
    else if (b.dataset.sheet) zoomOpen(b.dataset.sheet);
    else if (b.dataset.term) { e.stopPropagation(); const [en, zh, d, x, e2] = FT.terms[b.dataset.term]; open('术语', node(`<h2>${zh}</h2><p>${d}</p>${x ? `<p class="p2">${x}</p>` : ''}<div class="enb" lang="en"><ul><li><b>${en}</b><small lang="zh-CN">${zh}</small><span>${e2}</span></li></ul></div>${page.hidden ? '' : `<p>去看：${Object.entries(FT.where[b.dataset.term]).map(([c, s]) => `<a href="#${s}">第&nbsp;${+c.slice(2)}&nbsp;章</a>`).join('、')}</p>`}`).childNodes); }
    else if ('step' in b.dataset) { const n = list.indexOf(b.closest('.screen')); goTo(list[Math.min(list.length - 1, n + 1)]); }
    else if ('nextact' in b.dataset) { const i = acts.findIndex(a => a.el === b.closest('.act')); if (acts[i + 1]) goTo(acts[i + 1].list[0]); }
    else if (b.dataset.goto) { shut(); goTo(document.getElementById(b.dataset.goto)); }
  });
  document.addEventListener('click', e => { const a = e.target.closest?.('a[href^="http"]'); if (!a || a.matches('.ct[data-ref]') || navigator.onLine !== false) return; e.preventDefault(); open('没有网络', node('<h2>这个链接要联网才能打开</h2><p>先往下读，有网以后再回来点它。读本里的正文、图和原文段落，现在都能看。</p>').childNodes); }, true);
  /* 点正文里的引用：先弹出题录，断网也能看；要去原文，再点一下 */
  const LEVEL = { full: '写这本书时读了全文。', part: '写这本书时读了摘要，和网上能读到的部分正文。', abs: '写这本书时只读到摘要。', rec: '写这本书时只有题录，没读到摘要。' }, FIXED = { retraction: '撤稿说明', correction: '更正', erratum: '更正', corrigendum: '更正', expression_of_concern: '编辑部的关注声明' };
  const refCard = k => {
    const r = FT.refs[k], c = r.c || [], gone = r.r || c.some(x => x[0] === 'retraction');
    open('题录', node(`<h2 lang="en">${esc(r.t)}</h2>${r.z ? `<p><b>${esc(r.z)}</b></p>` : ''}<p>${esc(r.a)}，${r.y}${r.v ? `，<span lang="en">${esc(r.v)}</span>` : ''}。</p>${gone ? '<p class="gone">这篇论文已经撤稿，里面的结果不能当证据用。</p>' : ''}${c.length ? `<p>${gone ? '说明' : '后来发过更正，引用时要连它一起看'}：${c.map(([t, d]) => `<a href="https://doi.org/${esc(d)}" target="_blank" rel="noopener">${FIXED[t] || '更正'}</a>`).join('、')}。</p>` : ''}<p class="sm">${LEVEL[r.b]}${r.d ? ` <span lang="en">${/^arXiv/.test(r.d) ? '' : 'DOI '}${esc(r.d)}</span>` : ''}</p><div class="rc">${r.s && list[at]?.id !== r.s ? `<a class="btn" href="#${r.s}">读完整总结</a>` : ''}<a class="btn ghost" href="${esc(r.u)}" target="_blank" rel="noopener">打开原文</a></div>${navigator.onLine === false ? '<p class="sm">现在没有网络，原文要等有网时再打开。</p>' : ''}`).childNodes);
  };
  document.addEventListener('click', e => { const a = e.target.closest?.('a.ct[data-ref]'); if (!a || e.metaKey || e.ctrlKey || e.shiftKey || !FT.refs[a.dataset.ref]) return; e.preventDefault(); refCard(a.dataset.ref); });
  /* 顺着正文里的链接跳走以后，左下角留一个“回到 4.5 节”，回到跳走时看着的那一行 */
  const backB = $('#back'), tag = id => NO[id] ? `${NO[id]} 节` : /-R\d+$/.test(id) ? `论文 ${+id.slice(6)}` : '刚才那里'; let from = null;
  const leave = to => { const id = cur && !chap.hidden && list[at]?.id; if (!id || !/^#ch\d\d-/.test(to) || to === '#' + id) return; from = { id, y: scrollY - top(list[at]) }; };
  const showBack = on => { backB.hidden = !on; if (on) backB.lastElementChild.textContent = `回到 ${tag(from.id)}`; };
  backB.addEventListener('click', async () => { const f = from; from = null; showBack(0); try { history.pushState(null, '', '#' + f.id); } catch { /* 不让改地址也行 */ } await route('#' + f.id); const el = document.getElementById(f.id); if (el) scrollTo({ top: top(el) + f.y, behavior: 'auto' }); });
  /* 页内链接由脚本来翻页：浏览器自己跳的话，会先滚一下，mark() 就把地址改回正在读的那一屏。有的阅读 App 还会把点链接当成打开别的网页 */
  document.addEventListener('click', e => { const a = e.target.closest?.('a[href^="#"]'); if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey) return; e.preventDefault(); const to = a.getAttribute('href'); from = null; if (a.matches('.li.live')) again = true; found = a.matches('.lk-r'); if (a.closest('#chapter, #sheet-b') && !a.closest('.toc')) leave(to); try { if (location.hash !== to) { if (cur && !chap.hidden) history.replaceState({ y: scrollY }, ''); history.pushState(null, '', to); } } catch { /* 有的窗口不让改地址，只翻页也行 */ } route(to); });
  document.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.matches?.('span[data-term]')) { e.preventDefault(); e.target.click(); } });
  /* 目录：全书十八章，每一章都能展开到小节和论文总结。正在读的那一章先展开。首页、各章、查东西的几页都能打开 */
  const kids = (id, n) => {
    const t = FT.toc[id], mine = n >= 0, go = x => mine ? `<button class="li sub`  + `%C%" data-goto="${x}">` : `<a class="li sub%C%" href="#${x}">`, end = mine ? '</button>' : '</a>';
    return node(t.a.map(([title, first, len], k) => {
      const a = mine && acts[k], i = a ? list.indexOf(a.list[0]) : -1, z = i + len - 1, on = a && n >= i && n <= z, pp = /-R\d+$/.test(first);
      return go(first).replace('%C%', on ? ' on' : '') + `<span class="no">${a && n > z ? ic('ck') : ''}</span><span>${title}</span><span class="st">${on ? '在这里' : pp ? len + ' 篇' : len + ' 节'}</span>${end}` + (pp ? t.p.map(([x, who, zh]) => go(x).replace('%C%', ` pp${mine && list[n]?.id === x ? ' at' : ''}`) + `<span class="no"></span><span>${esc(who)}${zh ? `<small>${esc(zh)}</small>` : ''}</span><span class="st"></span>${end}`).join('') : '');
    }).join(''));
  };
  const contents = () => {
    paintHome(); const inCh = cur && !chap.hidden, n = inCh ? here() : -1, box = document.createElement('div'); box.className = 'toc stack'; let now = null;
    $$('.part', home).forEach(x => box.append(x.cloneNode(true)));
    $$('.li.live', box).forEach(x => {
      const id = x.dataset.ch, w = document.createElement('div'), b = node(`<button class="tw" aria-expanded="false" aria-label="展开第 ${+id.slice(2)} 章">${ic('cd2')}</button>`).firstChild, k = document.createElement('div'); w.className = 'row'; k.hidden = true; x.replaceWith(w); w.append(x, b); w.after(k);
      const turn = on => { if (on && !k.firstChild) k.append(kids(id, id === cur ? n : -1)); k.hidden = !on; b.setAttribute('aria-expanded', on); }; b.onclick = () => turn(k.hidden);
      if (inCh && id === cur) { now = x; x.classList.add('now'); $('.st', x).textContent = '在读'; turn(true); }
    });
    box.append(node('<div class="part"><h3>随时能查的</h3></div>')); $$('.trio', home).forEach(x => box.lastElementChild.append(x.cloneNode(true)));
    open('目录', [box]); sb.scrollTop = now ? Math.max(0, now.getBoundingClientRect().top - sb.getBoundingClientRect().top - 70) : 0;
  };
  document.addEventListener('click', e => { if (e.target.closest?.('#toc,[data-toc]')) contents(); });

  /* 横着拿 iPad 时，左边常驻这一章的目录。放不下的时候由样式藏起来 */
  const side = $('#side'); side.mark = id => { const was = $('[aria-current]', side), b = $(`[data-goto="${id}"]`, side); if (!b || was === b) return; was?.removeAttribute('aria-current'); b.setAttribute('aria-current', 'true'); if (side.offsetParent === null && getComputedStyle(side).display === 'none') return; const r = b.getBoundingClientRect(), q = side.getBoundingClientRect(); if (r.top < q.top + 60 || r.bottom > q.bottom - 40) side.scrollTop += r.top - q.top - q.height / 3; };
  const paintSide = () => {
    const title = id => { const t = (FT.screens.find(x => x[0] === id) || [])[1] || ''; return esc(t.replace(/&nbsp;|\u00a0/g, ' ').replace(/^(原文|答案)：/, '').replace(/。$/, '')).replace(/&amp;(\w+;)/g, '&$1'); }, zh = Object.fromEntries(FT.toc[cur].p.map(x => [x[0], x])), a = $('article', chap);
    side.replaceChildren(node(`<p class="sd-c">第&nbsp;${+cur.slice(2)}&nbsp;章</p><p class="sd-t">${esc(a.dataset.name)}</p>${[{ title: '开头', list: list.filter(e => !acts.some(x => x.list.includes(e))) }, ...acts].filter(x => x.list.length).map(x => `<div class="sd-g"><p>${x.title}</p>${x.list.map(e => zh[e.id] ? `<button data-goto="${e.id}"><b>${+e.id.slice(6)}</b><span>${esc(zh[e.id][1])}${zh[e.id][2] ? `<small>${esc(zh[e.id][2])}</small>` : ''}</span></button>` : `<button data-goto="${e.id}"><b>${NO[e.id]}</b><span>${$('[data-gated]', e) ? '答案' : title(e.id)}</span></button>`).join('')}</div>`).join('')}<button class="sd-all" data-toc>全书目录</button>`)); side.scrollTop = 0;
  };
  /* 就地作答的题，下面的正文常常把答案写在里面：先收着，答完、做完，或者点了“直接看”，再接上。答过一次，以后一直开着。
     十道题连着的那一屏（第 17 章）讲的是怎么用这组题，不收。整章摊开检查的那几页、排 PDF 的时候，也不收 */
  const DONE = { quiz: e => S.get('quiz', {})[e.dataset.id] != null, sort: e => $('.so-s', e), place22: e => $('[data-re]', e), score: e => $('[data-fb]:not([hidden])', e), promise: e => $('[data-st=end]:not([hidden])', e), ask3: e => $('[data-re]', e), tap2: e => e.dataset.st === 'done' }, ASK = Object.keys(DONE).map(k => `[data-part=${k}]`).join();
  const free = (s, still) => { if (!s?.classList.contains('hold')) return; s.classList.remove('hold'); $('.hold-b', s).hidden = true; S.quiet('open', { ...S.get('open', {}), [s.id]: 1 }); if (!still) mark(); };
  const hold = () => {
    const was = S.get('open', {}); if (only || was.all || location.hostname === 'ft.local') return;
    list.forEach(s => {
      const d = [...s.children].find(x => x.classList.contains('deep')), q = d ? $$(ASK, s) : [], done = () => q.every(e => DONE[e.dataset.part](e)); if (!q.length || q.length > 4 || was[s.id] || done()) return;
      const b = node(`<p class="hold-b"><span>${q.length > 1 ? '都答完' : q[0].dataset.part === 'quiz' ? '选一个' : '做完'}以后，下面接着讲。</span><button>直接看</button></p>`).firstChild; s.classList.add('hold'); d.before(b); $('button', b).onclick = () => free(s);
      const ob = new MutationObserver(() => { if (s.classList.contains('hold') && !done()) return; ob.disconnect(); free(s); }); q.forEach(e => ob.observe(e, { childList: true, subtree: true, attributes: true, attributeFilter: ['aria-pressed', 'hidden', 'data-st'] }));
    });
  };
  /* 打开一章 */
  const mount = id => {
    cur = id; const a = $('article', chap); list = $$('.screen', a); acts = $$('.act', a).map(el => ({ el, title: el.dataset.title, list: $$('.screen', el) }));
    barT.textContent = a.dataset.bar; segs.replaceChildren(...acts.map(x => { const i = document.createElement('i'), b = document.createElement('b'); i.style.flexGrow = Math.sqrt(x.list.length); i.append(b); x.b = b; return i; })); at = -1; init(a); hold(); paintSide();
  };
  const load = async id => {
    if (cur === id) return true; if (only === id) { mount(id); return true; } cur = null; chap.replaceChildren(node('<div class="load" role="status"><p class="p2">正在打开…</p></div>'));
    const own = document.getElementById(`t-${id}`); if (own) { chap.replaceChildren(own.content.cloneNode(true)); mount(id); return true; } // 离线版：正文就在这个文件里
    try { const r = await fetch(`ch/${id}.html`); if (!r.ok) throw Error(r.status); chap.innerHTML = await r.text(); mount(id); return true; }
    catch { chap.replaceChildren(node(`<div class="load"><h2 class="h s">这一章没打开</h2><p class="p">可能是网络断了。你做过的选择都还在。</p><button class="btn">再试一次</button></div>`)); $('.btn', chap).onclick = route; return false; }
  };

  /* 首页：接着读，和到期以后的那句“后来呢” */
  const paintHome = () => {
    const pos = S.get('pos', {}), done = S.get('done', {}), last = S.get('last'), go = $('#go'), set = (t, h) => { go.textContent = t; go.setAttribute('href', h); };
    if (!last) set('从第 0 章开始', '#ch00'); else if (!done[last]) set(`接着读第 ${+last.slice(2)} 章`, '#' + (pos[last] || last));
    else { const i = LIVE.indexOf(last), n = [...LIVE.slice(i + 1), ...LIVE.slice(0, i)].find(c => !done[c]); n ? set(`${pos[n] ? '接着读' : '去'}第 ${+n.slice(2)} 章`, '#' + (pos[n] || n)) : set('看看你的档案', '#profile'); }
    go.onclick = () => { again = true; };
    $$('.li.live', home).forEach(a => { const id = a.dataset.ch, s = $('.st', a); s.dataset.t ??= s.textContent; s.textContent = done[id] ? '读完了' : pos[id] ? '接着读' : s.dataset.t; a.setAttribute('href', '#' + (!done[id] && pos[id] || id)); });
    const box = $('#later'), g = S.get('dateGuess'), due = g && D.gap(D.un(g), D.day0()) >= 0 && !S.get('outcome'); box.hidden = !due; if (!due) return;
    box.replaceChildren(node(`<div class="later"><h2 class="h s">你说 ${D.zhD(D.un(g))}${ev().due}。后来呢？</h2><div class="chips">${['比那天早', '就是那天', '比那天晚', '还没完成'].map(t => `<button class="chip" aria-pressed="false">${t}</button>`).join('')}</div><p class="sm">第 6 章和第 12 章会用到这一条。</p></div>`));
    box.onclick = e => { const b = e.target.closest('.chip'); if (!b) return; S.quiet('outcome', { v: b.textContent, on: D.iso(D.day0()) }); $('.later', box).replaceChildren(node('<p class="h s">记下了。</p><p class="p">第 6 章会拿它和你当初的猜测比一比。</p>')); };
  };

  /* 每一屏停了多久，只记在这台设备上；他愿意复制出来，我才看得到。 */
  let seen = Date.now(), dwell = S.get('dwell', {}); ['scroll', 'pointerdown', 'keydown', 'touchstart'].forEach(t => addEventListener(t, () => { seen = Date.now(); }, { passive: true }));
  setInterval(() => { if (!cur || chap.hidden || document.visibilityState !== 'visible' || Date.now() - seen > 45e3 || at < 0) return; const k = list[at].id; dwell[k] = (dwell[k] || 0) + 1; if (dwell[k] % 3 === 0) S.quiet('dwell', dwell); }, 1000);
  document.addEventListener('visibilitychange', () => S.quiet('dwell', dwell));
  const mmss = n => n < 60 ? `${n} 秒` : `${Math.floor(n / 60)} 分${n % 60 ? ` ${n % 60} 秒` : ''}`;
  const read = () => { const pos = S.get('pos', {}), upto = LIVE.flatMap(c => { const l = FT.screens.filter(x => x[0].startsWith(c)); const far = Math.max(-1, ...l.map((x, i) => dwell[x[0]] ? i : -1)); return l.slice(0, far + 1); }).map(([id, t, w]) => ({ id, t, n: dwell[id] || 0, r: (dwell[id] || 0) / w })), name = x => /-R\d+$/.test(x.id) ? `第 ${+x.id.slice(2, 4)} 章的论文总结“${x.t}”` : `${NO[x.id]} 节“${x.t.replace(/[。？]$/, '')}”`; const by = upto.filter(x => !/-01$/.test(x.id)).sort((a, b) => b.r - a.r); return { total: upto.reduce((a, x) => a + x.n, 0), far: upto.at(-1), slow: by.slice(0, 3).filter(x => x.n > 5), fast: by.length > 8 ? by.slice(-3).reverse() : [], name }; };
  const talk = el => {
    const r = read(), rows = a => a.map(x => `<p><span>${x.t}</span><b>${mmss(x.n)}</b></p>`).join(''); if (el.dataset.lock) return;
    el.innerHTML = `${r.slow.length ? `<div class="fbk"><h3>停得最久的</h3>${rows(r.slow)}${r.fast.length ? `<hr><h3>划得最快的</h3>${rows(r.fast)}` : ''}</div>` : '<p class="p2">还没读几屏。先往下读一会儿，这里就有内容了。</p>'}${r.slow.length ? '<button class="btn" data-talk>复制，去聊天里说</button><p class="sm">这份记录只存在你这台设备上。你粘贴出来，我才看得到。</p>' : ''}`; if (!r.slow.length) return;
    $('[data-talk]', el).onclick = async e => { const b = e.currentTarget, x = read(), txt = `【想未来 · 试读】\n一共读了 ${mmss(x.total)}${x.far ? `，读到${x.name(x.far)}` : ''}。\n停得最久：\n${x.slow.map(q => `· ${x.name(q)}（${mmss(q.n)}）`).join('\n')}\n划得最快：\n${x.fast.map(q => `· ${x.name(q)}（${mmss(q.n)}）`).join('\n')}\n想多看一点的地方：\n`; let ok = false; try { await navigator.clipboard.writeText(txt); ok = true; } catch { ok = false; } if (ok) { el.dataset.lock = 1; b.textContent = '已复制，去聊天里粘贴'; setTimeout(() => { b.textContent = '复制，去聊天里说'; delete el.dataset.lock; }, 2600); } else { const a = document.createElement('textarea'); a.className = 'ta'; a.value = txt; a.readOnly = true; a.rows = 12; open('长按选中，再复制', [a]); a.select(); } };
  };

  /* 找一找：全书的字，第一次用到才读进来 */
  let BOOK = null, lastQ = ''; const peek = new Set(), two = n => String(n).padStart(2, '0'), esc = s => s.replace(/[&<>"]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' })[c]);
  const readBook = async () => BOOK ||= (document.getElementById('t-find') ? JSON.parse(document.getElementById('t-find').textContent) : await (await fetch('ch/find.json')).json()).map(([id, t, x]) => ({ id, t, x }));
  const rx = (s, f = 'i', end = '') => { const c = [...s].filter(x => !/[\s,-]/.test(x)).map(x => x.replace(/[.*+?^${}()|[\]\\]/g, '\\$&')).join('[\\s,-]*'); return new RegExp((/^[a-z]/i.test(s) ? '(^|[^a-z])' : '()') + '(' + c + ')' + end, f); }; // 空格、逗号、连字符写不写都算一样
  const cut = (x, r) => { const m = x.match(r); if (!m) return esc(x.slice(0, 46)) + (x.length > 46 ? '…' : ''); const a = m.index + m[1].length, z = a + m[2].length, l = Math.max(0, a - 18), e = Math.min(x.length, z + 34); return (l ? '…' : '') + esc(x.slice(l, a)) + `<mark>${esc(x.slice(a, z))}</mark>` + esc(x.slice(z, e)) + (e < x.length ? '…' : ''); };
  const seek = (B, q) => { const one = rx(q), all = rx(q, 'gi'), full = /[a-z]$/i.test(q) ? rx(q, 'i', '(?![a-z])') : null, w = q.split(/\s+/).filter(Boolean).map(s => rx(s)); return B.map(b => { let s = 0, k = one; if (one.test(b.t)) s = 60; else if (one.test(b.x)) s = 30 + Math.min(5, b.x.match(all).length); else if (w.length > 1 && w.every(r => r.test(b.t) || r.test(b.x))) { s = 10; k = w.find(r => r.test(b.x)) || w[0]; } if (!s) return 0; if (s > 10 && full && (full.test(b.t) || full.test(b.x))) { s += 40; k = full.test(b.x) ? full : k; } return { ...b, s: s + (/-\d\d$/.test(b.id) ? 12 : /-refs$/.test(b.id) ? 0 : /-R\d+$/.test(b.id) ? 9 : 6), k }; }).filter(Boolean).sort((a, b) => b.s - a.s); };

  let QZ = null, HAND = null; const readQuiz = async () => QZ ||= document.getElementById('t-quiz') ? JSON.parse(document.getElementById('t-quiz').textContent) : await (await fetch('ch/quiz.json')).json();
  addEventListener('keydown', e => { if (page.hidden || sheet.open || e.altKey || e.metaKey || e.ctrlKey) return; const n = '1234'.indexOf(e.key); if (e.key && n >= 0) $$('.qz .opt', page)[n]?.click(); });

  /* 几个小页面 */
  const PAGE = {
    cards() {
      const done = S.get('done', {}), C = FT.cards, seen = c => done['ch' + two(c.ch)] || peek.has(c.ch), pic = c => { const t = document.getElementById('t-ch' + two(c.ch)); return t ? t.content.querySelector('.screen img')?.getAttribute('src') : 'img/' + (c.ch === 2 ? 'cover-ch02' : 'c' + two(c.ch)) + '.webp'; };
      page.innerHTML = `<div class="page"><h1 class="h">带走卡</h1><p class="p">一章一张：一句话，一个数，一把尺，一个提醒。从头翻到尾，大约五分钟。</p>${C.every(seen) ? '' : '<button class="btn ghost" data-peek="0">没读的也翻开</button>'}${C.map(c => `<div class="card lk-c"><div class="lk-h"><div><p class="sm">第&nbsp;${c.ch}&nbsp;章</p><p class="lk-t">${c.t.replaceAll('|', '<wbr>')}</p></div><img src="${pic(c)}" alt="" width="104" height="82" loading="lazy" decoding="async"></div>${seen(c) ? `<dl class="fw in">${c.rows.map(([a, b]) => `<div><dt>${a}</dt><dd>${b}</dd></div>`).join('')}</dl><a class="more" href="#ch${two(c.ch)}">去第&nbsp;${c.ch}&nbsp;章</a>` : `<div class="lk-u"><span class="sm">读完这一章，它会翻开</span><button class="more" data-peek="${c.ch}">先看</button></div>`}</div>`).join('')}</div>`;
      $$('[data-peek]', page).forEach(b => { b.onclick = () => { const y = scrollY, n = +b.dataset.peek; (n ? [n] : C.map(c => c.ch)).forEach(x => peek.add(x)); PAGE.cards(); scrollTo(0, y); }; });
    },
    terms() {
      const T = FT.terms, by = {}; Object.entries(FT.where).forEach(([k, w]) => { (by[Object.keys(w)[0]] ||= []).push(k); });
      page.innerHTML = `<div class="page"><h1 class="h">术语表</h1><p class="p">画虚线的 ${Object.keys(FT.where).length} 个词，按第一次出现的章排。点一个，看它是什么意思，在书里哪几处。</p>${Object.keys(by).sort().map(c => `<div class="part"><h3>第&nbsp;${+c.slice(2)}&nbsp;章</h3><div class="list">${by[c].map(k => `<button class="li lk-m" data-term="${k}"><span><b lang="en">${T[k][0]}</b><small>${T[k][1]}</small></span></button>`).join('')}</div></div>`).join('')}<a class="more" href="#find">找别的词</a></div>`;
    },
    find() {
      page.innerHTML = `<div class="page"><h1 class="h">找一找</h1><label class="lk-f">${ic('sr')}<input type="search" id="lk-q" placeholder="一个词，一个人名，一个数" autocomplete="off" autocapitalize="off" spellcheck="false" enterkeyhint="search" aria-label="在全书里找"></label><div class="chips" id="lk-w">${['校准', 'WOOP', '联结感', '坏事尺', '棉花糖', 'Tempo', 'Hershfield'].map(t => `<button class="chip">${t}</button>`).join('')}</div><div id="lk-o" class="stack" aria-live="polite"></div></div>`;
      const q = $('#lk-q'), out = $('#lk-o'); let wait = 0, more = 24;
      const go = async () => {
        lastQ = q.value; const s = q.value.trim(); $('#lk-w').hidden = !!s; if (!s) { out.replaceChildren(); return; }
        let B; try { B = await readBook(); } catch { out.innerHTML = '<p class="p2">没打开。连上网再试一次。</p>'; return; } if (q.value.trim() !== s) return;
        const R = seek(B, s), k = rx(s, 'i', /[a-z]$/i.test(s) && R[0]?.s > 60 ? '(?![a-z])' : ''), T = Object.entries(FT.terms).filter(([x, t]) => FT.where[x] && (k.test(t[0]) || k.test(t[1]))).slice(0, 4);
        out.innerHTML = `${T.length ? `<div class="list">${T.map(([x, t]) => `<button class="li lk-m" data-term="${x}"><span><b lang="en">${t[0]}</b><small>${t[1]}</small></span></button>`).join('')}</div>` : ''}${R.length ? `<p class="sm">${R.length} 处</p><div class="list">${R.slice(0, more).map(r => `<a class="li lk-r" href="#${r.id}"><b>${/-refs$/.test(r.id) ? '这一章的文献' : esc(r.t)}</b><small>第&nbsp;${+r.id.slice(2, 4)}&nbsp;章${/-\d\d$/.test(r.id) ? `，${NO[r.id]}&nbsp;节` : /-refs$/.test(r.id) ? '' : /-R\d+$/.test(r.id) ? '，论文总结' : '，放大页'}</small><span>${cut(r.x, r.k)}</span></a>`).join('')}</div>${R.length > more ? '<button class="btn ghost" id="lk-more">再看一些</button>' : ''}` : T.length ? '' : `<p class="p">没有找到“${esc(s)}”。换个短一点的词试试，中文英文都行。</p>`}`;
        if ($('#lk-more')) $('#lk-more').onclick = () => { more += 40; go(); };
      };
      q.oninput = () => { clearTimeout(wait); more = 24; wait = setTimeout(go, 140); }; q.onkeydown = e => { if (e.key === 'Enter') { q.blur(); go(); } };
      $('#lk-w').onclick = e => { const b = e.target.closest('.chip'); if (b) { q.value = b.textContent; go(); } }; q.value = lastQ; if (lastQ) go();
    },
    /* 考考我：概念题来自各章（ch/quiz.json），认词的题用术语表现配。没想对的，下一组先回来 */
    quiz() {
      page.innerHTML = `<div class="page qz"><h1 class="h">考考我</h1><p class="p">一组十道，随机抽，不记分。没想对的，下一组会先回来。</p><div class="sw" style="--n:2">${['概念', '原文里的词'].map((t, i) => `<button data-m="${i}">${t}</button>`).join('')}</div><div id="qz-s"></div><div id="qz" class="stack"></div></div>`;
      const box = $('#qz'), scope = $('#qz-s'), Z = () => ({ n: 0, h: {}, m: 0, ...S.get('qz', {}) }), save = o => S.quiet('qz', { ...Z(), ...o }), mix = a => a.map(x => [Math.random(), x]).sort((x, y) => x[0] - y[0]).map(x => x[1]);
      const done = Object.keys(S.get('done', {})).map(c => +c.slice(2));
      const go = async (fresh, down) => {
        const z = Z(), m = z.m, T = FT.terms; $$('.qz .sw button', page).forEach((b, i) => b.setAttribute('aria-pressed', i === m));
        let Q; try { Q = await readQuiz(); } catch { box.innerHTML = '<p class="p2">没打开。连上网再试一次。</p>'; return; }
        const say = k => { const s = T[k][2].match(/[^。]+。?/g), ok = s.filter(x => !/[A-Za-z]{3,}/.test(x)); let o = ''; for (const x of ok.length ? ok : s) { if (o && o.length + x.length > 40) break; o += x; } return o; };
        const all = m ? Object.entries(FT.where).map(([k, w]) => ({ id: 't-' + k, k, to: Object.values(w)[0] })) : Q.q; all.forEach(q => { q.ch = +q.to.slice(2, 4); });
        const mine = all.filter(q => done.includes(q.ch)), only = mine.length >= 3 && (z.s ?? mine.length >= 10), P = only ? mine : all;
        scope.innerHTML = mine.length >= 3 && mine.length < all.length ? `<button class="chip" aria-pressed="${only}">只考读完的章</button>` : '';
        if (scope.firstChild) scope.firstChild.onclick = () => { save({ s: !only }); go(1); };
        if (fresh || !HAND || HAND.m !== m || HAND.only !== only) {
          /* 排队：没想对的在前，没见过的在中间，想对过的在后；一章最多两道 */
          const w = q => { const h = z.h[q.id]; return !h ? 1 + Math.random() : h[1] ? 2 + Math.min(h[0], 4) * .6 + Math.random() : Math.random() * .9; };
          const line = P.map(q => [w(q), q]).sort((a, b) => a[0] - b[0]).map(x => x[1]), cap = Math.max(2, Math.ceil(10 / new Set(P.map(q => q.ch)).size)), out = [], per = {}; let back = 0;
          for (const loose of [0, 1]) for (const q of line) { if (out.length >= 10 || out.includes(q)) continue; const bad = z.h[q.id]?.[1] === 0; if (!loose && ((per[q.ch] || 0) >= cap || (bad && back >= 4))) continue; out.push(q); per[q.ch] = (per[q.ch] || 0) + 1; back += bad; }
          HAND = { m, only, i: 0, a: {}, qs: mix(out).map(q => {
            if (!m) return { ...q, o: mix(q.o.map((x, i) => [...x, i === q.r])) };
            const kin = new Set(Q.kin.filter(s => s.split(' ').includes(q.k)).flatMap(s => s.split(' ')));
            const near = mix(all.filter(x => x.k !== q.k && !kin.has(x.k))).sort((a, b) => Math.abs(a.ch - q.ch) - Math.abs(b.ch - q.ch)).slice(0, 14), two = mix(near).slice(0, 2);
            return { ...q, q: T[q.k][0], o: mix([[say(q.k), `对。中文叫“${T[q.k][1]}”。${T[q.k][3] || ''}`, true], ...two.map(x => [say(x.k), `这说的是 <b lang="en">${T[x.k][0]}</b>，${T[x.k][1]}。`, false])]) };
          }) }; save({ n: z.n + 1 });
        }
        const { qs, i, a } = HAND, q = qs[i], n = qs.length, name = x => esc((FT.screens.find(s => s[0] === x.to) || [])[1] || '').replace(/^答案：/, '').replace(/。$/, '').replace(/&amp;nbsp;/g, '&nbsp;').replace(/[\u4e00-\u9fff]{2}[？。！”]*$/, s => `<span class="nb">${s}</span>`), link = x => `<a class="more" href="#${x.to}"><span>${m ? `去第&nbsp;${x.ch}&nbsp;章，看它怎么用` : `第&nbsp;${x.ch}&nbsp;章　${name(x)}`}</span></a>`;
        if (!q) {
          const no = qs.filter(x => a[x.id] && !a[x.id][1]), seen = all.filter(x => Z().h[x.id]).length;
          const again = m ? `<div class="list">${no.map(x => `<button class="li lk-m" data-term="${x.k}"><span><b lang="en">${T[x.k][0]}</b><small>${T[x.k][1]}</small></span></button>`).join('')}</div>` : `<div>${no.map(link).join('<br>')}</div>`;
          box.innerHTML = `<h2 class="h s">这一组答完了</h2>${no.length ? `<p class="p">这几处，值得再看一眼：</p>${again}` : `<p class="p">${n === 10 ? '十' : n + '&nbsp;'}道都是一次就想对的。</p>`}<button class="btn" data-more>再来一组</button><p class="sm">${all.length}&nbsp;${m ? '个词' : '道题'}里，已经见过&nbsp;${seen}&nbsp;${m ? '个' : '道'}。</p>`;
          $('[data-more]', box).onclick = () => go(1, 1); return;
        }
        const opts = q.o.map(([t, fb, ok]) => `<button class="opt" aria-pressed="false"${ok ? ' data-ok' : ''}><span class="t">${t}</span><span class="mk">${ic(ok ? 'ck' : 'xx')}</span><span class="fb">${fb}</span></button>`).join('');
        box.innerHTML = `<div class="dots" role="img" aria-label="第 ${i + 1} 题，共 ${n} 题">${qs.map((_, j) => `<i${j <= i ? ' class="on"' : ''}></i>`).join('')}</div>${m ? `<p class="h" lang="en">${q.q}</p><p class="p2">这个词说的是什么？</p>` : `<p class="h s">${q.q}</p>`}<div class="opts">${opts}</div><p role="status" class="vh"></p><div class="qz-n"><button class="btn" data-next disabled>${i === n - 1 ? '看看这一组' : '下一题'}</button><span data-to hidden>${link(q)}</span></div>`;
        const os = $$('.opt', box), nx = $('[data-next]', box);
        const mark = j => { os.forEach((b, k) => { const ok = b.hasAttribute('data-ok'); b.setAttribute('aria-pressed', k === j); b.classList.toggle('ok', ok); b.classList.toggle('show', ok); }); nx.disabled = false; $('[data-to]', box).hidden = false; };
        os.forEach((b, j) => { b.onclick = () => {
          if (!a[q.id]) { const ok = b.hasAttribute('data-ok') ? 1 : 0, h = Z().h; a[q.id] = [j, ok]; save({ h: { ...h, [q.id]: [(h[q.id]?.[0] || 0) + 1, ok] } }); $('[role=status]', box).textContent = ok ? '对了' : '再看看对的那个'; }
          mark(j); nx.focus({ preventScroll: true });
        }; });
        if (a[q.id]) mark(a[q.id][0]);
        nx.onclick = () => { HAND.i++; go(0, 1); };
        if (down) { const y = Math.max(0, top(box) - pad - 4); if (scrollY > y || box.getBoundingClientRect().bottom > innerHeight) scrollTo(0, y); }
      };
      $$('.qz .sw button', page).forEach(b => { b.onclick = () => { save({ m: +b.dataset.m }); go(); }; }); go();
    },
    profile() {
      const g = S.get('dateGuess'), w = S.get('dateWorst'), v = S.get('vividness'), sc = S.get('scene', []), fl = S.get('flips', {}), has = { vividness: v, date: g, mood: S.get('feeling') != null, delay: S.get('delay'), circles: S.get('circlesPre') };
      const row = (k, n) => { const [i, t, s, big, note] = window.CARD[k](), open = has[k] && (k === 'vividness' ? S.get('flip1') : fl[k]); return `<div class="pc-row">${ic(i)}<div><p><b>${t}${open ? '，' + big.replace(/<\/?small>/g, '') : ''}</b></p><p class="sm">${open ? (k === 'vividness' ? `${sc.length ? '画面里有：' + sc.join('、') + '。' : ''}这个分量的是感觉，不是内容。` : k === 'circles' && S.get('circlesPost') ? `${s}。第 13 章又选了一次：${S.get('circlesPost')} / 7。` : `${s}。${note}`) : `${has[k] ? '记下了，' : '还没做，'}<a href="#ch${String(n).padStart(2, '0')}">第 ${n} 章</a>翻开`}</p></div></div>`; };
      page.innerHTML = `<div class="page"><h1 class="h">你的档案</h1><p class="p">你在第 0 章做的那五个小任务，都收在这里。读到对应的那一章，卡片会翻开。</p>
<div class="card stack"><p class="sm">你挑的那件事</p><p class="h s">${ev().label}</p>${g ? `<p class="p">你猜 <b>${D.zhD(D.un(g))}</b> ${ev().due}${w ? `，最晚 <b>${D.zhD(D.un(w))}</b>` : ''}。${D.gap(D.day0(), D.un(g)) > 0 ? '到了那天，首页会来问你一句。' : ''}</p>` : '<p class="p">还没选日期。</p>'}</div>
<div class="card pcs">${row('vividness', 2)}${row('date', 6)}${row('mood', 6)}${row('delay', 4)}${row('circles', 5)}</div>
<a class="btn" href="#ch00">${S.get('done', {}).ch00 ? '重做第 0 章' : '去做第 0 章'}</a><button class="btn line" id="wipe">清空我的档案</button><p class="sm center">这些只存在你这台设备上，换一台就看不到了。</p></div>`;
      let sure = 0; const b = $('#wipe'); b.onclick = () => { if (!sure) { sure = 1; b.textContent = '再点一次，就清空了'; setTimeout(() => { if (b.isConnected && sure === 1) { sure = 0; b.textContent = '清空我的档案'; } }, 4000); return; } sure = 2; S.clear(); dwell = {}; cur = null; chap.replaceChildren(); PAGE.profile(); $('#wipe').textContent = '已经清空了'; };
    },
    shelf() {
      const have = S.get('shelf', []), o = FT.originals, yes = o.filter(x => have.includes(x.id)), no = o.filter(x => !have.includes(x.id)), sum = yes.reduce((n, x) => n + x.words, 0);
      const row = (x, r) => `<a class="li sh${r ? '' : ' un'}" href="#${x.at}"><span class="no">${ic('bk')}</span><span>${x.head}<small>第 ${+x.ch.slice(2)} 章</small></span><span class="st">${x.words} 个词</span></a>`, rows = (a, r) => `<div class="list">${a.map(x => row(x, r)).join('')}</div>`;
      page.innerHTML = `<div class="page"><h1 class="h">原文书架</h1><p class="p">想整篇读，有一本配套的电子书《想未来　论文原文》：47&nbsp;篇全文，按章节排，用“图书”打开。</p>${yes.length ? `<p class="p">你已经读了 <b>${sum}</b> 个英文词的论文原文，来自 ${new Set(yes.map(x => x.by)).size} 篇论文。</p>${rows(yes, 1)}` : '<p class="p">你读过的每一段原文，都会自动收进来。现在还是空的。</p>'}${no.length ? `<h2 class="h s" style="margin-top:20px">还没读到的</h2>${rows(no, 0)}` : ''}</div>`;
    },
    framework() {
      const N = ['冒出来', '拼画面', '掂分量', '定方向', '动手做', '回头看'], F = FT.framework, done = S.get('done', {}), id = c => 'ch' + String(c).padStart(2, '0'), ln = x => `<a href="#${id(x.ch)}">第&nbsp;${x.ch}&nbsp;章</a>`, up = new Set(), all = F.filter(x => x.st.length > 5), dl = x => `<dl class="fw in"><div><dt>常见问题</dt><dd>${x.p}</dd></div><div><dt>支持办法</dt><dd>${x.s}</dd></div><div><dt>LLM 的机会</dt><dd>${x.l}</dd></div><div><dt>怎么量</dt><dd>${x.m}</dd></div><div><dt>风险</dt><dd>${x.r}</dd></div></dl><p class="sm">来自<a href="#${id(x.ch)}">第 ${x.ch} 章</a></p>`;
      const part = (t, i, rows) => { const own = new Set(), yes = rows.filter(x => done[id(x.ch)]), no = rows.filter(x => !done[id(x.ch)]); return `<div class="card stack fwk"><p class="lead2">${i ? ic(i) : ''}<b>${t}</b></p>${yes.filter(x => !up.has(x.ch)).map(x => { up.add(x.ch); own.add(x.ch); return dl(x); }).join('')}${yes.some(x => !own.has(x.ch)) ? `<p class="p2${own.size ? ' also' : ''}">${yes.filter(x => !own.has(x.ch)).map(ln).join('、')}也讲这一站，见上面。</p>` : ''}${no.length ? `<p class="p2">读完${no.map(ln).join('、')}，${yes.length ? '再添' : '填上'}${no.length > 1 ? '几行' : '一行'}。</p>` : ''}</div>`; };
      page.innerHTML = `<div class="page"><h1 class="h">你的设计框架</h1><p class="p">六站，每站五格：人会在哪里卡住，能怎么帮，大语言模型能做什么，怎么量，有什么风险。每读完一章，就填上一格。</p>${LIVE.includes('ch16') ? `<a class="more" href="#ch16-Z1">六站合成的一张大表，在第&nbsp;16&nbsp;章</a>` : ''}${N.map((n, i) => part(n, 'i' + (i + 1), F.filter(x => x.st.includes(i + 1) && x.st.length < 6))).join('')}${part('每一站都用得上', '', all)}</div>`;
    }
  };
  const NAME = { profile: '档案', shelf: '原文书架', framework: '设计框架', cards: '带走卡', terms: '术语表', find: '找一找', quiz: '考考我' };

  /* 换页 */
  let again = true, found = false; // again：刚打开，或者点了“接着读”。found：从“找一找”点过来，那个词可能就在收着的正文里，要露出来
  async function route(to) {
    const h = ((typeof to === 'string' && to) || location.hash || '#' + (only || 'home')).slice(1), m = h.match(/^(ch\d\d)/), view = m && LIVE.includes(m[1]) ? 'ch' : PAGE[h] ? 'page' : 'home'; shut();
    home.hidden = view !== 'home'; chap.hidden = view !== 'ch'; page.hidden = view !== 'page'; body.classList.toggle('at-home', view === 'home'); body.classList.toggle('in-ch', view === 'ch'); if (view !== 'ch') { next.setAttribute('data-off', ''); showBack(0); }
    if (view === 'home') { again = false; paintHome(); keepY(); return; }
    if (view === 'page') { segs.replaceChildren(); segs.dataset.of = ''; barT.textContent = NAME[h]; cur && (chap._y = 0); PAGE[h](); cur = null; scrollTo(0, 0); return; }
    if (!await load(m[1])) return; const el = document.getElementById(h), z = el?.classList.contains('zoom') ? el : null, by = z && $(`[data-sheet="${z.id}"]`, chap); const t = z ? by?.closest('.screen') : el; if (found) free(t, 1); found = false;
    at = -1; if (t && t !== list[0]) goTo(t, 'auto'); else scrollTo(0, 0);
    const y = history.state?.y, sp = S.get('spot', {})[cur]; if (typeof to !== 'string' && y > 0) scrollTo(0, y); else if (again && t && sp && sp[0] === t.id && sp[1] * t.offsetHeight > innerHeight * .3) scrollTo(0, top(t) + sp[1] * t.offsetHeight);
    again = false; mark(); showBack(from && from.id !== list[at]?.id); if (z) zoomOpen(z.id);
  }
  let homeY = 0; const keepY = () => scrollTo(0, homeY); addEventListener('scroll', () => { if (!home.hidden) homeY = scrollY; }, { passive: true });
  window.App = { step, go: id => { const el = document.getElementById(id); if (el) goTo(el); }, sheet: (t, n) => open(t, n), talk };
  addEventListener('hashchange', e => { from = null; const h = '#' + (e.newURL.split('#')[1] || 'home'); route(h === location.hash ? undefined : h); }); try { history.scrollRestoration = 'manual'; } catch { /* 没有也行 */ } S.on(() => { if (!home.hidden) paintHome(); }); init(home); route();
}
