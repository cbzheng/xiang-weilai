// 第二批互动零件，给第 1 章和第 3 章以后用：先猜后看、分类、换状态、拖着看、翻卡、计时。写法和 parts.js 一样。
window.PARTB = ({ $, $$, S, FT, calm, buzz, ic, pic, Day }) => {
  const at = (v, d) => (v - +(d.min || 0)) / (+d.max - +(d.min || 0)) * 100;
  const guess = id => S.get('guess', {})[id], keep = (id, v) => S.quiet('guess', { ...S.get('guess', {}), [id]: v });
  const unit = () => { const e = S.get('delay')?.ed50 ?? 182.6; return e < 1 ? [Math.max(1, Math.round(e * 24)), '小时'] : e < 60 ? [Math.round(e), '天'] : e < 730 ? [Math.round(e / 30.4375), '个月'] : [Math.round(e / 365.25), '年']; };
  const SMALL = { '年': [12, '个月'], '个月': [30, '天'], '天': [24, '小时'], '小时': [60, '分钟'] };
  const span = x => { let [n, u] = unit(), v = n * x; if (v < .95 && SMALL[u]) { v *= SMALL[u][0]; u = SMALL[u][1]; } return `${v >= 3 || Math.abs(v - Math.round(v)) < .06 ? Math.round(v) : v.toFixed(1)} ${u}`; };
  const fillG = root => $$('[data-g]', root).forEach(e => { e.textContent = span(+e.dataset.g); });
  const el1 = h => { const t = document.createElement('template'); t.innerHTML = h.trim(); return t.content.firstElementChild; };

  /* 翻卡：第 0 章做过的五个小任务。每张卡给出 [图标, 名字, 小字, 大字, 说明] */
  const CARD = {
    vividness: () => { const v = S.get('vividness'); return ['c1', '一个画面', '那个画面有多清楚', `${v ?? 5}<small> / 7</small>`, v ? '你在第 0 章打的分' : '这是示例，第 0 章还没做']; },
    delay: () => { const d = S.get('delay'); return ['c4', '一把耐心尺', '等多久，1000 欧在你心里只值 500 欧', unit().join(' '), d ? '由你在第 0 章的五次选择算出来' : '这是示例，第 0 章还没做']; },
    circles: () => { const c = S.get('circlesPre'); return ['c5', '两个圆', '五年后的你，离现在的你有多近', `${c ?? 4}<small> / 7</small>`, c ? '你在第 0 章选的那一对' : '这是示例，第 0 章还没做']; },
    date: () => { const g = S.get('dateGuess'), w = S.get('dateWorst'), f = s => { const d = Day.un(s); return `${d.getMonth() + 1}/${d.getDate()}`; }; return ['c2', '一个日期', '你猜的那天，和最晚的那天', g ? `${f(g)}<small> 到 </small>${w ? f(w) : '？'}` : '14<small> 天后</small>', g ? '你在第 0 章选的' : '这是示例，第 0 章还没做']; },
    mood: () => { const m = S.get('feeling'), l = S.get('feelingLast'); return ['c3', '一种心情', '你猜那时会有多高兴', `${m ?? 7}<small> / 10</small>`, m != null ? (l ? `你猜会留${/^[一两几]|天|周|月/.test(l) ? ' ' : ''}${l}` : '你在第 0 章打的分') : '这是示例，第 0 章还没做']; }
  };
  window.CARD = CARD;

  /* 复制；没有权限，就摊开来让他自己选 */
  const copy = async (b, t, yes, no) => { let ok = false; try { await navigator.clipboard.writeText(t); ok = true; } catch { ok = false; } if (ok) { b.textContent = yes; setTimeout(() => { if (b.isConnected) b.textContent = no; }, 2600); } else { const x = document.createElement('textarea'); x.className = 'ta'; x.value = t; x.readOnly = true; x.rows = 14; window.App.sheet('长按选中，再复制', [x]); x.select(); } };
  /* 岗位说明：站 × 坐法 */
  const jobLines = (Q, s, r, l) => { const H = Q.h[l], [g, how, no, open] = Q.t[s][l]; return [[H.h[0], Q.ro[r][l]], [H.h[1], g], [H.h[2], how], [H.h[3], no], [H.h[4], H.r], [H.h[5], open]]; };
  const jobStr = (Q, s, r, l) => jobLines(Q, s, r, l).map(([a, b]) => { const t = Array.isArray(b) ? '\n' + b.map((x, i) => `${i + 1}. ${x}`).join('\n') : b; return l === 'zh' ? `【${a}】${t}` : `${a}: ${t}`; }).join('\n');
  /* 第 17 章的卡：题目和选项都存在 #g17 上。没挑过，就先用第三道当例子 */
  const EX17 = 2; let q17 = null; const Q17 = () => q17 ??= JSON.parse($('#g17').dataset.q), P17 = () => ({ g: null, c: [], r: null, d: null, m: [], ...S.get('plan17', {}) }), G17 = p => Q17().gaps[p.g ?? EX17];
  const cell17 = (p, i) => { const Q = Q17(), g = G17(p), end = t => /[。？”]$/.test(t) ? t : t + '。'; return [
    () => Q.n[g.s], () => g.p, () => g.l, () => g.rt || Q.seat[g.r],
    () => p.c.map((c, j) => (j ? '再加一组：' : '') + end(c === 2 ? g.m[0] : Q.cmp[c][0])).join(''),
    () => p.r ? [p.r.n && `近的：${g.nr[0]}。`, p.r.f && `远的：${g.fr[0]}。`, p.r.b != null && `坏事尺：${Q.bad[p.r.b][0]}。`].filter(Boolean).join('') : '',
    () => p.d == null ? '' : end(Q.dur[p.d][0]), () => p.m.map(m => end(Q.mind[m][0])).join('或者，')][i](); };
  /* 假摘要：e 是哪种结局（0 赢了，1 打平，2 更糟） */
  const abs17 = (p, e, l) => {
    const Q = Q17(), g = G17(p), x = l === 'en' ? 1 : 0, c = p.c.length ? p.c : [1], B = p.r?.b, bad = B != null ? Q.bad[B] : null, d = Q.dur[p.d ?? g.d], ms = p.m.filter(m => Q.mind[m][2] === e).map(m => Q.mind[m][3 + x]), gap = t => `<i>[${t}]</i>`;
    const who = i => i === 2 ? g.m[x] : Q.cmp[i][2 + x], beat = i => i === 0 && c.length > 1 ? ['它比不管强。', 'It beat doing nothing.'][x] : Q.cmp[i][4][x];
    if (x) return [g.bg[1], `${gap('N')} adults were randomly assigned to ${c.length > 1 ? 'three' : 'two'} groups. One group ${g.arm[1]}. ${c.length > 1 ? `A second ${who(c[0])}. A third ${who(c[1])}.` : `The other ${who(c[0])}.`}`, `${d[3]} We registered the plan in advance. We measured ${g.nr[1]} and, at the last contact, ${g.fr[1]}${bad ? `, and checked ${bad[1]}` : ''}.`,
      [`${g.a[1]} came out ahead on the last measure ${gap('d = __')}. ${c.map(beat).join(' ')}`, `On the last measure the groups did not differ ${gap('d = __, 95% CI __ to __')}. ${c.map(i => Q.cmp[i][5][1]).join(' ')} ${ms.join(' ') || 'We had not said in advance what a tie would mean.'}`, `On the last measure the first group did worse ${gap('d = –__')}. ${bad ? bad[3] : 'We had not planned a harm check, so we cannot say why.'} ${ms.join(' ')}`][e]];
    const oth = (i, t) => i === 2 ? `${t}换成：${who(i)}。` : `${t}${who(i)}。`;
    return [g.bg[0], `找 ${gap('N')} 个成年人，随机分成${c.length > 1 ? '三' : '两'}组。一组${g.arm[0]}。${c.length > 1 ? oth(c[0], '第二组') + oth(c[1], '第三组') : oth(c[0], '另一组')}`, `${d[2]}方案事先登记。量${g.nr[0]}，最后一次再看${g.fr[0]}${bad ? `，还查了${bad[0]}` : ''}。`,
      [`最后一次量，“${g.a[0]}”那组领先 ${gap('d = __')}。${c.map(beat).join('')}`, `最后一次量，几组没有拉开 ${gap('d = __，95% CI __ 到 __')}。${c.map(i => Q.cmp[i][5][0]).join('')}${ms.join('') || '打平算什么，我们没有事先写过。'}`, `最后一次量，“${g.a[0]}”那组反而更差 ${gap('d = –__')}。${bad ? bad[2] : '我们没有带坏事尺，说不出为什么。'}${ms.join('')}`][e]];
  };

  return {
    /* 先猜一个数 */
    num(el) {
      const r = $('.rng', el), y = $('[data-y]', el), id = el.dataset.gate, draw = () => { y.style.left = at(+r.value, el.dataset) + '%'; $('b', y).textContent = r.value + (el.dataset.unit || ''); };
      r.value = guess(id) ?? el.dataset.def; draw(); r.addEventListener('input', draw); r.addEventListener('change', () => keep(id, +r.value));
    },
    /* 先选一个（或几个），再看答案 */
    pick1(el) {
      const id = el.dataset.gate, multi = 'multi' in el.dataset, os = $$('.opt', el); let on = new Set([].concat(guess(id) ?? []));
      const draw = () => os.forEach((b, i) => b.setAttribute('aria-pressed', on.has(i))); draw();
      el.addEventListener('click', e => { const b = e.target.closest('.opt'); if (!b) return; const i = os.indexOf(b); if (multi) on.has(i) ? on.delete(i) : on.add(i); else on = new Set([i]); keep(id, multi ? [...on] : i); draw(); buzz(6); });
    },
    /* 一个一个分类。放错了当场说为什么，不记分 */
    sort(el) {
      const cats = el.dataset.cats.split('|'), its = $$('li', el).map(l => ({ t: $('span', l).innerHTML, r: +l.dataset.r, w: l.dataset.w })), box = document.createElement('div'); let n = 0;
      box.className = 'so'; $('ol', el).hidden = true; el.append(box); el.style.setProperty('--n', cats.length > 3 ? 2 : cats.length);
      const dots = k => `<div class="dots" aria-label="第 ${k + 1} 个，共 ${its.length} 个">${its.map((_, i) => `<i class="${i <= k ? 'on' : ''}"></i>`).join('')}</div>`;
      const ask = () => { box.innerHTML = `${dots(n)}<p class="so-q"><span>${its[n].t}</span></p><div class="so-c">${cats.map((c, i) => `<button class="so-b" data-c="${i}">${c}</button>`).join('')}</div><div class="so-f" role="status"></div>`; };
      const sum = () => { box.innerHTML = `<div class="so-s">${cats.map((c, i) => `<div class="card"><p class="sm"><b>${c}</b></p>${its.filter(x => x.r === i).map(x => `<p>${x.t}</p>`).join('')}</div>`).join('')}</div><button class="btn line" data-re>再分一遍</button>`; $$('[data-after="sort"]', el.closest('.screen')).forEach(x => { x.hidden = false; }); };
      el.addEventListener('click', e => {
        if (e.target.closest('[data-re]')) { n = 0; return ask(); } if (e.target.closest('[data-nx]')) { n++; n < its.length ? ask() : sum(); return; }
        const b = e.target.closest('.so-b'); if (!b || $('[data-nx]', box)) return; const x = its[n], c = +b.dataset.c, ok = c === x.r; $$('.so-b', box).forEach((k, i) => { k.classList.toggle('ok', i === x.r); k.classList.toggle('no', i === c && !ok); k.classList.toggle('dim', i !== x.r && i !== c); });
        $('.so-f', box).innerHTML = `<p class="p"><b>${ok ? '对。' : `放进“${cats[x.r]}”更合适。`}</b>${x.w}</p><button class="btn" data-nx>${n < its.length - 1 ? '下一个' : '看看分好的样子'}</button>`; buzz(ok ? 12 : 6);
      }); ask();
    },
    /* 一张图，几种状态。动画全部交给 CSS：[data-s="1"] … */
    sw(el) {
      const bs = $$('.sw button', el), cs = $$('[data-cap]', el); el._n = bs.length;
      el._frame = i => { el.dataset.s = i; bs.forEach((b, k) => b.setAttribute('aria-pressed', k === i)); cs.forEach(c => { c.hidden = !c.dataset.cap.split(',').includes(String(i)); }); };
      const k = el.dataset.key; bs.forEach((b, i) => b.addEventListener('click', () => { el._frame(i); if (k) S.set(k, i); buzz(6); })); el._frame(k ? S.get(k) ?? 0 : +(el.dataset.s || 0));
    },
    /* 拖着看：每个会动的东西把每一格的样子写在自己身上（构建时算好） */
    slide(el) {
      const r = $('.rng', el), n = +el.dataset.n, J = (q, k) => $$(`[data-${q}]`, el).map(x => [x, JSON.parse(x.dataset[k || q])]);
      const tr = J('tr'), tx = J('tx'), op = J('op'), wd = J('wd'), hy = J('hy'), dd = J('dd'), seg = $$('[data-seg]', el).map(x => [x, x.dataset.seg.split(',').map(Number)]);
      el._frame = i => { el.dataset.i = i; r.value = i; r.style.setProperty('--p', i / (n - 1) * 100 + '%'); tr.forEach(([x, a]) => { x.style.transform = `translate(${a[i][0]}px,${a[i][1]}px)`; }); tx.forEach(([x, a]) => { x.textContent = String(a[i]).replace(/\{([\d.]+)\}/g, (_, q) => span(+q)); }); op.forEach(([x, a]) => { x.style.opacity = a[i]; }); wd.forEach(([x, a]) => x.setAttribute('width', Math.max(0, a[i]))); hy.forEach(([x, a]) => { x.setAttribute('y', a[i][0]); x.setAttribute('height', Math.max(0, a[i][1])); }); dd.forEach(([x, a]) => x.setAttribute('d', a[i])); seg.forEach(([x, [a, b]]) => { x.hidden = i < a || i > b; }); };
      fillG(el.closest('.screen')); if (/\{[\d.]+\}/.test(el.innerHTML)) S.on(k => { if (k === 'delay' || k === '*') { fillG(el.closest('.screen')); el._frame(+r.value); } });
      const k = el.dataset.key; el._frame(k ? S.get(k) ?? +el.dataset.i : +el.dataset.i); r.addEventListener('input', () => el._frame(+r.value)); if (k) r.addEventListener('change', () => S.set(k, +r.value));
    },
    /* 换我来猜你：两道题，等的时间一样长，一道近，一道远。单位是他自己的耐心尺 */
    flip2(el) {
      const qs = $$('.q2', el), rv = $('.rv', el), key = el.dataset.key;
      const draw = () => { fillG(el); const v = S.get(key, []); qs.forEach((q, i) => $$('.ch', q).forEach((b, j) => b.setAttribute('aria-pressed', v[i] === j))); const ok = v[0] != null && v[1] != null; rv.hidden = !ok; if (ok) $$('[data-o]', rv).forEach(p => { p.hidden = p.dataset.o !== v.slice(0, 2).join(''); }); };
      el.addEventListener('click', e => { const b = e.target.closest('.ch'); if (!b) return; const q = b.closest('.q2'), v = [...S.get(key, [])]; v[qs.indexOf(q)] = $$('.ch', q).indexOf(b); S.set(key, v); draw(); buzz(8); }); S.on(k => { if (k === 'delay' || k === '*') draw(); }); draw();
    },
    /* 贴标签：几张卡，几个标签，每个标签只能贴在一张卡上 */
    tags(el) {
      const k = el.dataset.key, cs = $$('.tgc', el), n = $$('.tgs button', cs[0]).length;
      const draw = () => { const v = S.get(k, {}); cs.forEach((c, i) => $$('.tgs button', c).forEach(b => b.setAttribute('aria-pressed', v[b.dataset.t] === i))); if (Object.keys(v).length === n) $$(`[data-after="${k}"]`, el.closest('.screen')).forEach(x => { x.hidden = false; }); };
      el.addEventListener('click', e => { const b = e.target.closest('.tgs button'); if (!b) return; const i = cs.indexOf(b.closest('.tgc')), v = { ...S.get(k, {}) }; if (v[b.dataset.t] === i) delete v[b.dataset.t]; else v[b.dataset.t] = i; S.set(k, v); draw(); buzz(8); }); draw();
    },
    /* 几个滑块一起定 */
    trio(el) {
      const k = el.dataset.key, rs = $$('.rng', el), os = $$('output', el), u = el.dataset.unit, v = S.get(k), save = () => S.set(k, rs.map(r => +r.value));
      rs.forEach((r, i) => { if (v) r.value = v[i]; const d = () => { os[i].textContent = r.value + u; r.style.setProperty('--p', r.value / r.max * 100 + '%'); }; d(); r.addEventListener('input', d); r.addEventListener('change', save); });
      $(`[data-open="${k}"]`, el.closest('.screen'))?.addEventListener('click', save);
    },
    /* 按他刚才的答案，换一句话 */
    when(el) {
      const k = el.dataset.of, ws = $$('[data-w]', el), ok = (v, c) => { const [, a, o, b] = c.match(/^(\d)([<>=])(\d)$/), x = v[a], y = v[b]; return o === '>' ? x > y : o === '<' ? x < y : x === y; };
      const draw = () => { const v = S.get(k); let hit = !v; ws.forEach(w => { const c = w.dataset.w, y = v && !hit && (c === 'else' || ok(v, c)); w.hidden = !y; hit ||= y; }); }; S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 把他前面选过的词放进一句话里 */
    echo(el) {
      const k = el.dataset.of, draw = () => { const v = S.get(k); el.hidden = v == null || v === ''; if (!el.hidden) el.textContent = el.dataset.t.replace('{}', [].concat(v).join('、')); }; S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 他自己的两个日期：从选的那天算起，再照论文的比例换算一条 */
    mydate(el) {
      const f = d => `${d.getMonth() + 1} 月 ${d.getDate()} 日`, add = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n, 12);
      const draw = () => {
        const g = S.get('dateGuess'), w = S.get('dateWorst'), at = S.get('at', {}).dateGuess, t0 = Day.day0(at && g ? new Date(at) : new Date()), a = g ? Math.max(1, Day.gap(t0, Day.un(g))) : 14, b = g ? w ? Math.max(a, Day.gap(t0, Day.un(w))) : a : 21, c = Math.round(a * 55.5 / 33.9), M = Math.max(b, c);
        const row = (t, n, k) => `<div class="myr ${k}"><div class="l"><span>${t}</span><b>${n} 天</b></div><div class="tr"><i style="width:${n / M * 100}%"></i></div></div>`;
        el.innerHTML = `${row('你猜的那天', a, '')}${row('你最坏的打算', b, 'lt')}${row('要是你也像他们', c, 'dsh')}<p class="p">照他们的比例换算，会是 <b>${f(add(t0, c))}</b>${c > b ? '，比你最坏的打算还晚' : ''}。只图一乐，不是预测。</p>${g ? '' : '<p class="sm">这里用的是示例。<a href="#ch00-05">去第 0 章选两个日期</a>，就会换成你的。</p>'}`;
      }; S.on(x => { if (/^date|^\*$/.test(x)) draw(); }); draw();
    },
    /* 三个旋钮：每点一下，拧一格 */
    knobs(el) {
      const k = el.dataset.key, bs = $$('.knb', el), say = $('.kn-s', el), c0 = S.get('circlesPre'); let v = S.get(k) || [c0 ? Math.round((c0 - 1) / 6 * 4) : 2, 2, 2];
      const SAY = [[[-1, 1, 1], '像一个偶像：看得清，也喜欢，可那是别人。'], [[1, 1, 1], '像一个老朋友。'], [[1, 1, -1], '是我，也看得清，可我不喜欢。这一种，大概最难受。'], [[1, -1, 0], '那是我。可他现在什么样，我看不清。'], [[-1, -1, -1], '像街上擦肩而过的人。'], [[-1, 1, -1], '像一个我不想变成的人。'], [[-1, -1, 1], '听说他过得不错，可我们没见过。']];
      el._frame = a => { v = a; el.style.cssText = `--a:${v[0]};--b:${v[1]};--c:${v[2]}`; bs.forEach((b, i) => b.setAttribute('aria-label', `${$('b', b).textContent}，五档里的第 ${v[i] + 1} 档，点一下拧一格`)); const t = SAY.find(([p]) => p.every((x, i) => x === 0 || (x > 0 ? v[i] >= 3 : v[i] <= 1))); say.textContent = t ? t[1] : '还在中间。接着拧。'; };
      bs.forEach((b, i) => b.addEventListener('click', () => { const n = [...v]; n[i] = (n[i] + 1) % 5; el._frame(n); S.quiet(k, n); buzz(8); })); el._frame(v);
    },
    /* 未来锥：九张卡，点一张，再改它的位置 */
    cone(el) {
      const its = $$('ol > li', el).map(l => ({ t: l.textContent, z: +l.dataset.z, w: +l.dataset.w })), key = el.dataset.key, svg = $('svg', el), g = $('.cdots', svg), box = $('.cpan', el); let v = S.get(key) || its.map(x => [x.z, x.w]), cur = 2;
      const NS = 'http://www.w3.org/2000/svg', ds = its.map((_, i) => { const a = document.createElementNS(NS, 'g'); a.setAttribute('class', 'cd'); a.setAttribute('role', 'button'); a.setAttribute('tabindex', '0'); a.setAttribute('aria-label', `第 ${i + 1} 张，${its[i].t}`); a.innerHTML = `<circle r="19" fill="transparent"/><circle class="o" r="11"/><text y="4.5" text-anchor="middle">${i + 1}</text>`; g.append(a); return a; });
      const place = () => { const q = {}; v.forEach(([z, w], i) => (q[z + '-' + w] ||= []).push(i)); for (const [k2, is] of Object.entries(q)) { const [z, w] = k2.split('-').map(Number), x0 = w ? 214 : 168, x1 = w ? 306 : 324, m = [112, 66, w ? 20 : 17][z], n = is.length, st = Math.min(28, (x1 - x0) / Math.max(1, n - 1)); is.forEach((i, j) => { const x = (x0 + x1) / 2 + (j - (n - 1) / 2) * st, y = 150 + (w ? -1 : 1) * m * (x - 14) / 322; ds[i].style.transform = `translate(${x}px,${y}px)`; }); } };
      const draw = () => {
        place(); const own = S.get(key); ds.forEach((d, i) => { d.classList.toggle('on', i === cur); d.classList.toggle('me', !!own && (own[i][0] !== its[i].z || own[i][1] !== its[i].w)); }); g.append(ds[cur]);
        const [z, w] = v[cur], n = v.filter(x => x[1] && x[0] < 2).length;
        box.innerHTML = `<div class="cp-h"><button class="rb" data-go="-1" aria-label="上一张">${ic('cl')}</button><p class="h s"><span>${cur + 1}</span>${its[cur].t}</p><button class="rb" data-go="1" aria-label="下一张">${ic('cr')}</button></div><div class="sw" style="--n:3">${['有可能', '说得通', '很可能'].map((t, i) => `<button data-z="${i}" aria-pressed="${i === z}">${t}</button>`).join('')}</div><button class="chip" data-w aria-pressed="${!!w}">我想要它</button>`;
        $('[data-n]', el).textContent = n;
      };
      const put = (a, b) => { v = v.map((x, i) => i === cur ? [a, b] : x); S.set(key, v); draw(); buzz(8); };
      box.addEventListener('click', e => { const go = e.target.closest('[data-go]'), z = e.target.closest('[data-z]'), w = e.target.closest('[data-w]'); if (go) { cur = (cur + +go.dataset.go + its.length) % its.length; draw(); } if (z) put(+z.dataset.z, v[cur][1]); if (w) put(v[cur][0], v[cur][1] ? 0 : 1); });
      const hit = e => { const d = e.target.closest?.('.cd'); if (d) { cur = ds.indexOf(d); draw(); buzz(6); } }; g.addEventListener('click', hit); g.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); hit(e); } }); draw();
    },
    /* 翻开第 0 章的一张卡 */
    card(el) {
      const id = el.dataset.card, b = $(`[data-turn="${id}"]`, el.closest('.screen'));
      const draw = () => { const [i, t, s, big, note] = CARD[id](); el.innerHTML = `<div class="bd"><div class="f">${ic(i)}<b>${t}</b></div><div class="b"><p class="sm">${s}</p><p class="n">${big}</p><p class="sm">${note}</p></div></div>`; }; draw();
      const go = () => { if (!el.classList.contains('on')) draw(); requestAnimationFrame(() => requestAnimationFrame(() => el.classList.toggle('on'))); S.set('flips', { ...S.get('flips', {}), [id]: 1 }); buzz(10); $$(`[data-after="${id}"]`, el.closest('.screen')).forEach(n => { n.hidden = false; }); };
      const label = b?.textContent; b?.addEventListener('click', () => { go(); later2(() => { b.textContent = el.classList.contains('on') ? '翻回去' : label; }); }); el.addEventListener('click', () => (b || el)._go ? 0 : b ? b.click() : go());
      function later2(f) { requestAnimationFrame(() => requestAnimationFrame(() => requestAnimationFrame(f))); }
      S.on(k => { if (k === '*') { el.classList.remove('on'); draw(); } });
    },
    /* 歇会儿，还是动手：两次想象各拖一次 */
    feel(el) {
      const k = el.dataset.key, i = +el.dataset.i, r = $('.rng', el), d = () => r.style.setProperty('--p', r.value + '%'), v = S.get(k, []);
      r.value = v[i] ?? 50; d(); r.addEventListener('input', d); r.addEventListener('change', () => { const a = [...S.get(k, [])]; a[i] = +r.value; S.set(k, a); });
    },
    feel2(el) {
      const k = el.dataset.of, ps = $$('[data-p]', el), ms = $$('[data-m]', el);
      const draw = () => { const v = S.get(k, []), ok = v[0] != null && v[1] != null; el.hidden = !ok; if (!ok) return; ps.forEach((p, i) => { p.style.left = Math.max(5, Math.min(95, v[i])) + '%'; }); const d = v[1] - v[0], m = d > 6 ? 'up' : d < -6 ? 'dn' : 'eq'; ms.forEach(x => { x.hidden = x.dataset.m !== m; }); };
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 愿望、结果、障碍、计划：每步挑一个，挑完往下走，最后拼成一句话 */
    woop(el) {
      const Q = JSON.parse(el.dataset.q), KEY = ['wish', 'best', 'obstacle', 'plan_then'], OWN = '我心里有别的', ev = () => S.get('event', 'paper'), val = () => { const w = S.get('woop'); return w && w.e === ev() ? w.v : []; }; let n = val().length >= 4 ? 4 : 0;
      const opts = i => { const a = [...FT.events[ev()][KEY[i]]]; if (i === 3) { const o = FT.events[ev()].obstacle.indexOf(val()[2]); if (o > 0) a.unshift(...a.splice(o, 1)); } return [...a, OWN]; };
      const line = v => `如果${v[2] === OWN ? '那块石头冒出来' : v[2]}，<wbr>${v[3] === OWN ? '我就用我想好的那个办法' : (/^(今天|现在)就/.test(v[3]) ? '我' : '我就') + v[3]}。`;
      const draw = () => {
        const v = val(); el.innerHTML = `<div class="wp-t" role="group" aria-label="四步">${Q.map(([l, t], i) => `<button data-go="${i}" class="${v[i] ? 'ok' : ''}" aria-pressed="${i === n}"${i > v.length ? ' disabled' : ''}><b>${l}</b><span>${t}</span></button>`).join('')}</div>` + (n < 4
          ? `<p class="h s">${Q[n][2]}</p><p class="sm">${Q[n][3]}</p><div class="opts">${opts(n).map(t => `<button class="opt" data-v="${t}" aria-pressed="${v[n] === t}"><span class="t">${t}</span><span class="mk">${ic('ck')}</span></button>`).join('')}</div>`
          : `<div class="card wp-r"><p class="sm">你想要的</p><p class="p">${v[0] === OWN ? '你心里的那一个' : v[0]}</p><p class="sm">最好的那一刻</p><p class="p">${v[1] === OWN ? '你心里的那一刻' : v[1]}</p><p class="sm">路上的石头，和你的绕路</p><p class="h s">${line(v)}</p></div><button class="btn line" data-re>再走一遍</button>`);
        if (n === 4) $$('[data-after="woop"]', el.closest('.screen')).forEach(x => { x.hidden = false; });
      };
      el.addEventListener('click', e => {
        const g = e.target.closest('[data-go]'), o = e.target.closest('[data-v]'); if (g && !g.disabled) { n = +g.dataset.go; return draw(); } if (e.target.closest('[data-re]')) { n = 0; return draw(); } if (!o) return;
        const v = [...val()]; v[n] = o.dataset.v; if (n === 2) v.length = 3; S.quiet('woop', { e: ev(), v }); if (v.length === 4 && v[3]) S.set('ifthen', line(v).replace('<wbr>', '').replace(/。$/, '')); $$('.opt', el).forEach(b => b.setAttribute('aria-pressed', b === o)); buzz(8);
        setTimeout(() => { n = Math.min(4, n + 1); draw(); $('.wp-t button[aria-pressed=true], .wp-r', el)?.focus?.({ preventScroll: true }); }, calm.matches ? 0 : 320);
      });
      S.on(x => { if (x === 'event' || x === '*') { n = val().length >= 4 ? 4 : 0; draw(); } }); draw();
    },
    /* 藏着的蓝点：只说过一次，点到就记下，不提醒 */
    pm(el) {
      const i = el.dataset.i, demo = i === 's', on = () => el.classList.toggle('on', demo ? false : !!S.get('pm', {})[i]); on();
      el.addEventListener('click', () => { if (demo) { el.classList.add('on'); setTimeout(() => el.classList.remove('on'), 1400); } else { S.set('pm', { ...S.get('pm', {}), [i]: 1 }); on(); } buzz(10); }); S.on(k => { if (k === '*') on(); });
    },
    pmsum(el) {
      const n = +el.dataset.n, is = $$('.pms i', el), draw = () => { const v = S.get('pm', {}), c = [...Array(n).keys()].filter(i => v[i]).length; is.forEach((x, i) => x.classList.toggle('on', !!v[i])); $('[data-c]', el).textContent = c; $$('[data-m]', el).forEach(m => { m.hidden = m.dataset.m !== (c === n ? 'all' : c ? 'some' : 'none'); }); };
      S.on(k => { if (k === 'pm' || k === '*') draw(); }); draw();
    },
    /* 桥：点一块，补一块；四块都补上，小人走过去 */
    bridge(el) {
      const k = el.dataset.key, all = $$('[data-b]', el), fx = $$('[data-fix]', el), first = $('[data-say]', el), end = $('[data-end]', el); let v = S.get(k, []);
      const draw = cur => { all.forEach(b => { const on = v.includes(+b.dataset.b); b.classList.toggle('on', on); b.setAttribute('aria-pressed', on); }); first.hidden = v.length > 0; fx.forEach((p, i) => { p.hidden = i !== cur; }); const ok = v.length === fx.length; el.classList.toggle('ok', ok); end.hidden = !ok; };
      el._frame = a => { v = a; draw(a.at(-1) ?? -1); }; const go = i => { if (!v.includes(i)) v = [...v, i]; S.quiet(k, v); draw(i); buzz(12); };
      el.addEventListener('click', e => { const b = e.target.closest('[data-b]'); if (b) go(+b.dataset.b); }); el.addEventListener('keydown', e => { const b = e.target.closest('g[data-b]'); if (b && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); go(+b.dataset.b); } });
      draw(v.at(-1) ?? -1); S.on(x => { if (x === '*') { v = S.get(k, []); draw(-1); } });
    },
    /* 转圈的路：绕两圈自己停下；一问一答，铺出一条岔路 */
    ring(el) {
      const k = el.dataset.key, m = $('.rw', el), ph = $$('.rp9', el), st = $$('.st9', el), qa = $$('[data-qa]', el), says = $$('[data-s]', el), go = $('[data-go]', el), lab = JSON.parse(go.dataset.l), N = st.length; let v = S.get(k, -1);
      const put = (x, y) => m.setAttribute('transform', `translate(${x.toFixed(1)},${y.toFixed(1)}) scale(.7)`), on = a => put(104 + 78 * Math.cos(a), 126 + 78 * Math.sin(a)), say = i => ph.forEach((p, j) => p.classList.toggle('on', j === i));
      const draw = () => { el.dataset.v = v; st.forEach((x, i) => x.classList.toggle('on', i < v)); qa.forEach(x => { x.hidden = +x.dataset.qa >= v; }); says.forEach(x => { x.hidden = +x.dataset.s !== v; }); go.textContent = lab[v + 1]; el.classList.toggle('ok', v === N); say(v === N ? -1 : v < 0 ? 0 : 2); if (v === N) put(309, 131); else if (v > 0) put(180 + v * 35, 128); else on(0); };
      const run = () => {
        if (calm.matches) { v = 0; S.quiet(k, 0); return draw(); }
        go.disabled = true; const t0 = performance.now(), D = 3400;
        const f = t => { const p = Math.min(1, (t - t0) / (2 * D)); on(p * 4 * Math.PI); say(Math.min(2, Math.floor((p * 2 % 1) * 3))); if (p < 1 && el.isConnected) requestAnimationFrame(f); else { go.disabled = false; v = 0; S.quiet(k, 0); draw(); buzz(10); } };
        requestAnimationFrame(f);
      };
      el._frame = x => { v = x; draw(); }; go.addEventListener('click', () => { if (v < 0) return run(); v = v === N ? -1 : v + 1; S.quiet(k, v); draw(); buzz(10); }); draw(); S.on(x => { if (x === '*') { v = S.get(k, -1); draw(); } });
    },
    /* 如果（时机），我就（动作） */
    combo(el) {
      const A = JSON.parse(el.dataset.a), B = JSON.parse(el.dataset.b), k = el.dataset.key; let v = S.get(k, []);
      const grp = (L, i, h) => `<p class="p"><b>${h}</b></p><div class="chips">${L.map(([t], j) => `<button class="chip" data-g="${i}" data-j="${j}" aria-pressed="${v[i] === j}">${t}</button>`).join('')}</div>`;
      el._frame = a => { v = a; draw(); };
      const draw = () => {
        const a = A[v[0]], b = B[v[1]], w = (x, y) => x ? `<p class="p cw ${x[1] ? 'y' : 'n'}"><b>${y}</b>${x[2]}</p>` : '';
        el.innerHTML = `<div class="card cm-s"><p class="h s">如果<span class="${a ? '' : 'e'}">${a ? a[0] : '……'}</span>，<wbr>我就<span class="${b ? '' : 'e'}">${b ? b[0] : '……'}</span>。</p>${w(a, a?.[1] ? '时机，好。' : '时机，不行。')}${w(b, b?.[1] ? '动作，好。' : '动作，不行。')}${a?.[1] && b?.[1] ? '<p class="p can">这一句能用了。</p>' : ''}</div>${grp(A, 0, '挑一个时机')}${grp(B, 1, '挑一个动作')}`;
      };
      el.addEventListener('click', e => { const c = e.target.closest('.chip'); if (!c) return; const n = [...v]; n[+c.dataset.g] = +c.dataset.j; v = n; S.quiet(k, v); draw(); $(`.chip[data-g="${c.dataset.g}"][data-j="${c.dataset.j}"]`, el)?.focus({ preventScroll: true }); buzz(8); }); draw();
    },
    /* 一次小小的失信：等十秒，图没有来；再选一次；然后说破，把图补上 */
    promise(el) {
      const k = el.dataset.key, st = $$('[data-st]', el), C = 2 * Math.PI * 44, r = $('.r1', el), t = $('.tm', el); let v = S.get(k, null);
      r.setAttribute('stroke-dasharray', C); const show = n => st.forEach(x => { x.hidden = x.dataset.st !== n; }), end = () => { show('end'); $$('[data-ch]', el).forEach(x => { x.hidden = x.dataset.ch !== v; }); };
      el._frame = x => { v = x; x ? end() : show('gone'); };
      el.addEventListener('click', e => {
        if (e.target.closest('[data-begin]')) { show('wait'); let left = 100; const f = () => { r.setAttribute('stroke-dashoffset', C * left / 100); t.textContent = Math.ceil(left / 10); }; f(); const run = setInterval(() => { left--; f(); if (left <= 0 || !el.isConnected) { clearInterval(run); show('gone'); buzz([40, 60, 40]); } }, 100); return; }
        const p = e.target.closest('[data-pick]'); if (p) { v = p.dataset.pick; S.quiet(k, v); end(); buzz(12); }
      });
      v ? end() : show('idle'); S.on(x => { if (x === '*') { v = S.get(k, null); v ? end() : show('idle'); } });
    },
    /* 两轮，各 20 秒：想到一件就点一下。不写字，不打分 */
    tap2(el) {
      const k = el.dataset.key, sec = +el.dataset.sec, R = JSON.parse(el.dataset.r), NM = ['期待', '担心'], ID = ['me', 'us']; let v = S.get(k), i = 0, c = [0, 0], got = {}, run = null, st;
      const dot = j => `<i class="${j ? 'dn' : 'dy'}"></i>`, many = (n, j) => n ? dot(j).repeat(Math.min(n, 30)) : '<span class="sm">一件都没有</span>', h = t => t.split('|').map(x => `<span class="nb">${x}</span>`).join('<wbr>');
      const draw = s => {
        st = s; el.dataset.st = s;
        if (s === 'idle' || s === 'mid') el.innerHTML = `<div class="tp-i"><p class="h s">${h(R[i].t)}</p>${R[i].s ? `<p class="p">${R[i].s}</p>` : ''}<button class="btn" data-go>${R[i].go}</button></div>`;
        if (s === 'run') el.innerHTML = `<p class="h s">${h(R[i].t)}</p><div class="tp-b"><i></i></div><div class="tp-p"><div data-p="0">${dot(0).repeat(c[0])}</div><div data-p="1">${dot(1).repeat(c[1])}</div></div><div class="tp-c">${NM.map((t, j) => `<button data-tap="${j}">${dot(j)}<b>${t}</b></button>`).join('')}</div>`;
        if (s === 'done') el.innerHTML = `<div class="tp-s">${ID.map((d, r) => `<div class="card"><p class="sm"><b>${R[r].n}</b></p>${NM.map((t, j) => `<div class="tr2"><span>${t}</span><div>${many(v[d][j], j)}</div></div>`).join('')}</div>`).join('')}</div><p class="p">没有好坏。换一天点，可能就不一样。</p><button class="btn line" data-re>再来一次</button>`;
      };
      const next = () => { clearInterval(run); run = null; got[ID[i]] = [...c]; buzz([40, 60, 40]); if (i === 0) { i = 1; draw('mid'); } else { v = got; S.set(k, v); draw('done'); } };
      el._frame = (s, x) => { if (x) { v = x.v || v; c = x.c || c; i = x.i || 0; } draw(s); const b = $('.tp-b i', el); if (b) b.style.transform = 'scaleX(.6)'; };
      el.addEventListener('click', e => {
        if (e.target.closest('[data-re]')) { i = 0; got = {}; return draw('idle'); }
        if (e.target.closest('[data-go]')) { c = [0, 0]; draw('run'); const b = $('.tp-b i', el), t0 = performance.now(); run = setInterval(() => { const q = Math.max(0, 1 - (performance.now() - t0) / (sec * 1000)); b.style.transform = `scaleX(${q})`; if (q <= 0 || !el.isConnected) next(); }, 100); return; }
      });
      el.addEventListener('pointerdown', e => { const b = e.target.closest('[data-tap]'); if (!b || !run) return; const j = +b.dataset.tap; c[j]++; if (c[j] <= 30) $(`[data-p="${j}"]`, el).insertAdjacentHTML('beforeend', dot(j)); b.classList.remove('hit'); void b.offsetWidth; b.classList.add('hit'); buzz(6); });
      el.addEventListener('keydown', e => { const b = e.target.closest('[data-tap]'); if (b && run && (e.key === 'Enter' || e.key === ' ')) { e.preventDefault(); const j = +b.dataset.tap; c[j]++; $(`[data-p="${j}"]`, el).insertAdjacentHTML('beforeend', dot(j)); } });
      draw(v ? 'done' : 'idle'); S.on(x => { if (x === '*') { v = S.get(k); i = 0; draw(v ? 'done' : 'idle'); } });
    },
    /* 四圈未来：第一圈和第三圈，用他刚点出来的比例 */
    rings(el) {
      const k = el.dataset.of, ms = $$('.rm', el), fig = el.closest('.fig');
      const draw = () => { const v = S.get(k); [['0', 'me'], ['2', 'us']].forEach(([r, n]) => { const g = ms.filter(m => m.dataset.r === r), [a, b] = v?.[n] || [0, 0], m = a + b ? Math.round(g.length * a / (a + b)) : 0; g.forEach((x, j) => { x.classList.toggle('p0', a + b > 0 && j < m); x.classList.toggle('n0', !(a + b)); }); }); $$('[data-need]', fig).forEach(x => { x.hidden = !!v; }); $$('[data-has]', fig).forEach(x => { x.hidden = !v; }); };
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 二乘二的板：一张一张放。最后一张是他自己的题目，放哪都行 */
    place22(el) {
      const q = JSON.parse(el.dataset.q), k = el.dataset.key, N = q.cards.length; let n = 0, put = [], msg = '', wait = false;
      const name = c => `${q.rows[c >> 1]}，${q.cols[c & 1]}`;
      const draw = () => {
        const c = q.cards[n]; el.innerHTML = `${c ? `<div class="pl-q${c[1] == null ? ' own' : ''}"><div class="dots" aria-label="第 ${n + 1} 张，共 ${N} 张">${q.cards.map((_, i) => `<i class="${i <= n ? 'on' : ''}"></i>`).join('')}</div><p class="so-q"><span>${c[0]}</span></p></div>` : ''}<div class="pl-g"><i></i>${q.cols.map(x => `<b>${x}</b>`).join('')}${q.rows.map((r, a) => `<b class="v">${r}</b>${[0, 1].map(j => { const id = a * 2 + j, h = put.filter(p => p[0] === id); return `<button class="pl-c${wait && put.at(-1)?.[0] === id ? ' hit' : ''}" data-c="${id}" aria-label="${name(id)}">${h.map(p => `<span class="${p[2] ? 'own' : ''}">${p[1]}</span>`).join('')}</button>`; }).join('')}`).join('')}</div><div class="so-f" role="status">${msg}</div>`;
      };
      el._frame = a => { put = a.map((c, i) => [c ?? q.cards[i][1] ?? 2, q.cards[i][3] || q.cards[i][0], q.cards[i][1] == null]); n = put.length; wait = false; msg = n >= N ? `<p class="p">${q.end}</p>` : ''; draw(); };
      el.addEventListener('click', e => {
        if (e.target.closest('[data-nx]')) { n++; wait = false; msg = n >= N ? `<p class="p">${q.end}</p><button class="btn line" data-re>再摆一遍</button>` : ''; return draw(); }
        if (e.target.closest('[data-re]')) { n = 0; put = []; msg = ''; return draw(); }
        const b = e.target.closest('.pl-c'); if (!b || wait || n >= N) return; const c = q.cards[n], id = +b.dataset.c, own = c[1] == null, ok = own || id === c[1]; if (own) S.set(k, id);
        put.push([own ? id : c[1], c[3] || c[0], own]); wait = true; msg = `<p class="p"><b>${own ? '放哪一格都行。' : ok ? '对。' : `更像“${name(c[1])}”。`}</b>${c[2]}</p><button class="btn" data-nx>${n < N - 1 ? '下一张' : '看看摆好的样子'}</button>`; draw(); buzz(ok ? 12 : 6);
      }); draw();
    },
    /* 第 12 章：先说对错，再说几成把握，当场告诉他答案 */
    calib(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), CF = [50, 60, 70, 80, 90, 100]; let v = [...(S.get(k) || [])], n = v.length, a = null, open = false;
      const dots = () => `<div class="dots" aria-label="第 ${Math.min(n + 1, Q.length)} 句，共 ${Q.length} 句">${Q.map((_, i) => `<i class="${i <= n ? 'on' : ''}"></i>`).join('')}</div>`;
      const draw = () => {
        const q = Q[n]; if (!q) { el.innerHTML = `${dots()}<p class="h s">八句都说完了。</p><p class="p">你判断对了 ${v.filter(([x], i) => x === Q[i][1]).length} 句。对几句不要紧，往下看，你的“把握”准不准。</p><button class="btn line" data-re>重新来一遍</button>`; return; }
        const c = open ? v[n][1] : null; el.innerHTML = `${dots()}<p class="so-q"><span>${q[0]}</span></p><div class="so-c" style="--n:2">${['对', '不对'].map((t, i) => `<button class="so-b${a === 1 - i ? ' pk' : ''}${open ? (1 - i === q[1] ? ' ok' : ' dim') : ''}" data-a="${1 - i}">${t}</button>`).join('')}</div>${a == null ? '' : `<div class="cfs"><p class="p"><b>有几成把握？</b></p><div class="cf6">${CF.map(x => `<button data-c="${x}" aria-pressed="${c === x}"${open && c !== x ? ' disabled' : ''}>${x}%</button>`).join('')}</div><div class="ends"><span>全靠猜</span><span>一定是</span></div></div>`}${open ? `<div class="so-f" role="status"><p class="p"><b>${a === q[1] ? '你说中了。' : '没说中。'}</b>${q[2]}　<a href="#${q[3]}">回到那一屏</a></p><button class="btn" data-nx>${n < Q.length - 1 ? '下一句' : '说完了'}</button></div>` : ''}`;
      };
      el._frame = (x, m, o) => { v = x; n = m; open = !!o; a = o ? v[m][0] : null; draw(); };
      el.addEventListener('click', e => {
        if (e.target.closest('[data-re]')) { v = []; n = 0; a = null; open = false; S.quiet(k, []); return draw(); }
        if (e.target.closest('[data-nx]')) { n++; a = null; open = false; if (n >= Q.length) S.set(k, v); return draw(); }
        const p = e.target.closest('[data-a]'); if (p && !open) { a = +p.dataset.a; buzz(6); return draw(); }
        const c = e.target.closest('[data-c]'); if (c && !open && a != null) { v[n] = [a, +c.dataset.c]; open = true; n < Q.length - 1 ? S.quiet(k, v) : S.set(k, v); buzz(a === Q[n][1] ? 12 : 6); draw(); }
      });
      S.on(x => { if (x === '*') { v = [...(S.get(k) || [])]; n = v.length; a = null; open = false; draw(); } }); draw();
    },
    /* 校准图：八句话分成三段，每段一个点。没做就用示例 */
    calfig(el) {
      const k = el.dataset.of, R = el.dataset.r.split(',').map(Number), fig = el.closest('.fig'), ds = $$('.cd3', el), ls = $$('.cl3', el), EX = [[1, 60], [1, 50], [1, 80], [1, 70], [1, 70], [0, 90], [0, 90], [0, 100]];
      const X = c => 44 + (c - 50) * 5.72, Y = p => 250 - p * 2.24;
      const draw = () => {
        const s = S.get(k), own = s?.length === R.length, v = own ? s : EX, hit = v.map(([a, c], i) => [a === R[i] ? 1 : 0, c]), B = [[50, 60], [70, 80], [90, 100]];
        B.forEach(([lo, hi], i) => { const g = hit.filter(h => h[1] >= lo && h[1] <= hi), m = g.length, c = m ? g.reduce((t, h) => t + h[1], 0) / m : lo + 5, p = m ? g.reduce((t, h) => t + h[0], 0) / m * 100 : 0, y = Y(p), r = m ? 8 + m * 1.6 : 0; ds[i].style.setProperty('--x0', X(c) + 'px'); ds[i].style.setProperty('--y0', y + 'px'); ds[i].style.setProperty('--r', r); ls[i].setAttribute('x', Math.min(304, Math.max(70, X(c)))); ls[i].setAttribute('y', y < 60 ? y + r + 18 : y - r - 8); ls[i].textContent = m ? `${m} 句中 ${g.filter(h => h[0]).length}` : ''; });
        const mc = Math.round(hit.reduce((t, h) => t + h[1], 0) / 8), mh = Math.round(hit.reduce((t, h) => t + h[0], 0) / 8 * 100), d = mc - mh;
        $$('[data-need]', fig).forEach(x => { x.hidden = own; }); $$('[data-has]', fig).forEach(x => { x.hidden = !own; });
        const say = $('[data-calsay]', fig); if (say && own) say.textContent = `你平均说了 ${mc}% 的把握，真的中了 ${mh}%。${d > 8 ? '这一次，说的比中的多。' : d < -8 ? '这一次，中的比说的多。' : '这一次，两个数很接近。'}`;
      };
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 拿他自己的那件事，走一遍四步：找同类、挪一点、说一个数、到期对账 */
    refc(el) {
      const k = el.dataset.key, ev = () => S.get('event', 'paper'), T = [['比以前顺', 10], ['差不多', 0], ['比以前难', -10]]; let v = S.get(k), ok = !!(v && v.e === ev()); if (!ok) v = { b: 5, a: 0 };
      const num = () => Math.min(95, Math.max(5, v.b * 10 + v.a)), day = () => { const g = S.get('dateGuess'); if (!g) return '照你说的日子'; const d = Day.un(g); return `到 ${d.getMonth() + 1} 月 ${d.getDate()} 日`; };
      const back = () => { const o = S.get('outcome'); if (!o) return '等那天过了，首页会来问你“后来呢”。到时候和这个数对一对。'; const hit = o.v === '比那天早' || o.v === '就是那天'; return `那天已经过了，你说的是“${o.v}”。${hit ? '这一次中了。' : '这一次没中。'}一次说明不了什么，攒到二三十次，才看得出你准不准。`; };
      const draw = () => {
        el.innerHTML = `<div class="card rfc"><div><p class="p"><b>先找同类</b></p><p class="p">像“${FT.events[ev()].short}”这样的事，以前十次里，有几次赶上了自己说的日子？</p><div class="rf-r"><input class="rng" type="range" min="0" max="10" step="1" value="${v.b}" aria-label="十次里有几次"><output>${v.b} 次</output></div></div><div><p class="p"><b>再看这次哪里不一样</b></p><div class="tgs" style="--n:3">${T.map(([t, x]) => `<button data-x="${x}" aria-pressed="${v.a === x}">${t}</button>`).join('')}</div></div><div class="rf-n"><p class="sm">${day()}能成</p><p class="big"><span data-n>${num()}</span><small>%</small></p></div></div>${ok ? `<p class="p">记下了。${back()}</p>` : '<button class="btn" data-ok>就这个数，记下来</button>'}`; const r = $('.rng', el); r.style.setProperty('--p', v.b * 10 + '%');
      };
      el._frame = x => { v = { ...v, ...x }; ok = !!x.ok; draw(); };
      el.addEventListener('input', e => { if (!e.target.matches('.rng')) return; v.b = +e.target.value; e.target.style.setProperty('--p', v.b * 10 + '%'); $('output', el).textContent = `${v.b} 次`; $('[data-n]', el).textContent = num(); });
      el.addEventListener('change', e => { if (e.target.matches('.rng') && ok) { ok = false; draw(); } });
      el.addEventListener('click', e => { const x = e.target.closest('[data-x]'); if (x) { v.a = +x.dataset.x; ok = false; buzz(6); return draw(); } if (e.target.closest('[data-ok]')) { ok = true; v = { ...v, e: ev(), p: num() }; S.set(k, v); buzz(12); draw(); } });
      S.on(x => { if (/^(event|dateGuess|outcome|\*)$/.test(x)) { const s = S.get(k); ok = !!(s && s.e === ev()); v = ok ? s : { b: 5, a: 0 }; draw(); } }); draw();
    },
    /* 同一件事画两次：先看误差条，再看一张一张翻的可能结果，各猜一次 */
    hops(el) {
      const k = el.dataset.key, F = JSON.parse(el.dataset.f), T = +el.dataset.truth, y = v => 206 - v * 1.86; let v = [...(S.get(k) || [])], st = v.length > 1 ? 2 : 0, i = 0, run = null, go = !calm.matches;
      const fr = $$('.hf', el), cnt = $('.hc', el), ui = $('.hp-u', el), show = () => { fr.forEach((r, j) => r.setAttribute('y', y(F[i][j]) - 3.5)); cnt.textContent = `第 ${i + 1} 张，共 ${F.length} 张`; };
      const stop = () => { clearInterval(run); run = null; }, play = () => { stop(); if (go) run = setInterval(() => { if (!el.isConnected || el.closest('[hidden]')) return stop(); i = (i + 1) % F.length; show(); }, 520); };
      const near = () => { const a = Math.abs(v[0] - T), b = Math.abs(v[1] - T); return b < a - 3 ? '这一次，看翻牌时你更接近。' : b > a + 3 ? '这一次，反而是看误差条时更接近。只有一题，说明不了什么。' : '这一次，两种画法对你差不多。'; };
      const bar = (t, n, c) => `<div class="bar ${c}"><div class="l"><span>${t}</span><b>${n}%</b></div><div class="tr"><i style="width:${n}%"></i></div></div>`;
      const draw = () => {
        el.dataset.st = st; const ask = (t, b, d) => `<p class="p">${t}</p><div class="rf-r"><input class="rng" type="range" min="0" max="100" step="1" value="${d}" aria-label="乙比甲高的机会有几成"><output>${d}%</output></div><div class="pair" style="justify-content:flex-start"><button class="btn" data-ok>${b}</button>${st === 1 ? `<button class="btn ghost" data-pp>${go ? '停一下' : '翻一张'}</button>` : ''}</div>`;
        ui.innerHTML = st === 0 ? ask('圆点是平均，竖线是大概会落在哪。再来一次的话，乙比甲高的机会有几成？', '定了，换一种画法', v[0] ?? 50) : st === 1 ? ask('现在一张一张地翻。每一张，是一种可能的结果。再猜一次。', '看答案', v[0] ?? 50) : `<div class="bars">${bar('看误差条时，你猜', v[0], 'y')}${bar('看翻牌时，你猜', v[1], 'y')}${bar('答案', T, '')}</div><p class="p"><b>${near()}</b>${el.dataset.end}</p><button class="btn line" data-re>再来一次</button>`;
        const r = $('.rng', ui); if (r) r.style.setProperty('--p', r.value + '%'); show(); st === 1 ? play() : stop();
      };
      el._frame = (s, x) => { st = s; if (x) v = x; go = false; draw(); };
      ui.addEventListener('input', e => { const r = e.target; r.style.setProperty('--p', r.value + '%'); $('output', ui).textContent = r.value + '%'; });
      ui.addEventListener('click', e => {
        if (e.target.closest('[data-pp]')) { if (go) { go = false; stop(); e.target.textContent = '翻一张'; } else { i = (i + 1) % F.length; show(); } return; }
        if (e.target.closest('[data-re]')) { v = []; st = 0; i = 0; go = !calm.matches; return draw(); }
        if (e.target.closest('[data-ok]')) { v[st] = +$('.rng', ui).value; st++; if (st === 2) S.set(k, v); buzz(st === 2 ? 12 : 6); draw(); }
      });
      S.on(x => { if (x === '*') { v = [...(S.get(k) || [])]; st = v.length > 1 ? 2 : 0; draw(); } }); draw();
    },
    /* 第 13 章：把 100 枚硬币投给四个项目 */
    fund(el) {
      const k = el.dataset.key, fs = $$('.fd', el), pot = $$('.fd-p i', el), left = $('[data-left]', el), get = () => [...(S.get(k) || [0, 0, 0, 0])], rest = v => 100 - v.reduce((a, b) => a + b, 0);
      const draw = () => { const v = get(), r = rest(v); left.textContent = r; pot.forEach((c, i) => c.classList.toggle('out', i >= r / 10)); fs.forEach((f, i) => { $('output', f).textContent = v[i]; $('.mi', f).disabled = !v[i]; f.classList.toggle('on', v[i] > 0); $$('.cn', f).forEach((c, j) => c.classList.toggle('in', j < v[i] / 10)); }); el.classList.toggle('full', !r); };
      el.addEventListener('click', e => { const f = e.target.closest('.fd'); if (!f) return; const i = fs.indexOf(f), v = get(); if (e.target.closest('.mi')) v[i] -= 10; else if (e.target.closest('.ad') && rest(v)) v[i] += 10; else return; S.set(k, v); draw(); buzz(8); });
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    fundr(el) {
      const k = el.dataset.of, draw = () => { const v = S.get(k), t = v && v.some(Boolean); $$('[data-fd]', el).forEach(x => { x.textContent = t ? `你投 ${v[+x.dataset.fd]}` : ''; }); const m = t ? Math.max(...v) : -1, top = t ? v.filter(x => x === m).length > 1 ? 'even' : String(v.indexOf(m)) : ''; $$('[data-top]', el).forEach(p => { p.hidden = p.dataset.top !== top; }); }; S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 两次两个圆，摆在一起 */
    cmp2(el) {
      const G = [150, 122, 100, 78, 56, 34, 12], pic = (n, t) => { const d = G[n - 1] * .4; return `<div><svg viewBox="0 0 116 56" aria-hidden="true"><circle cx="${58 - d / 2}" cy="28" r="24.800"/><circle cx="${58 + d / 2}" cy="28" r="24.800" stroke-dasharray="5 4"/></svg><b>${t}</b></div>`; };
      const draw = () => { const a = S.get('circlesPre'), b = S.get('circlesPost'); el.hidden = !b; if (!b) return; el.innerHTML = `${a ? `<div class="cm2">${pic(a, '第\u00a00\u00a0章')}${pic(b, '现在')}</div>` : ''}<p class="p">${!a ? '第\u00a00\u00a0章那一次你还没做，没法比。以后做研究也一样：先量一次，再开始。' : b > a ? '近了一些。可是先想一想：是真的近了，还是你猜到了我想看见什么？' : b < a ? '远了一些。没有对错。至少，你没有顺着我的意思答。' : '和第\u00a00\u00a0章一样。至少，你没有顺着我的意思答。'}</p><p class="p">只问一个人，只问两次，什么也证明不了。真做研究，还缺一个对照组。</p>`; }; S.on(x => { if (/^circles|^\*$/.test(x)) draw(); }); draw();
    },
    /* 第 14 章：三行，每行选一个 */
    idea(el) {
      const k = el.dataset.key, bs = $$('.chip', el), go = $(`[data-open="${k}"]`, el.closest('.screen')), draw = () => { const v = S.get(k) || {}; bs.forEach(b => b.setAttribute('aria-checked', v[b.dataset.k] === b.dataset.v)); if (go) go.disabled = !(v.f && v.a && v.t); };
      el.addEventListener('click', e => { const b = e.target.closest('.chip'); if (!b) return; S.set(k, { ...(S.get(k) || {}), [b.dataset.k]: b.dataset.v }); draw(); buzz(6); });
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 找近亲：对上的行越多越像；一样多时，先看谁来写，再看见几次，再看年份 */
    kin(el) {
      const k = el.dataset.of, m = $('[data-part=gal]', el.closest('article')), Q = JSON.parse(m.dataset.q), F = { text: '文字', voice: '声音', image: '画面', vr: 'VR', object: '一件实物' }, A = { system: 0, together: 1, user: 2 }, T = { once: 0, weeks: 1, always: 2 }, AW = ['由系统写', '两边都写', '由用户自己写'], TW = ['只见一次', '见几天到几周', '一直在'];
      const hit = (g, v) => [g.p[1] === A[v.a], g.p[0] === T[v.t], g.f.includes(v.f)], score = h => h.filter(Boolean).length * 10 + h[0] * 4 + h[1] * 2 + h[2];
      const draw = () => {
        const v = S.get(k); if (!v || !v.f || !v.a || !v.t) return; const al = v.t === 'always', best = Q.g.map(g => ({ g, h: hit(g, v) })).sort((a, b) => score(b.h) - score(a.h) || b.g.yr - a.g.yr)[0], { g, h } = best, n = h.filter(Boolean).length;
        const d = [h[0] ? '' : `内容：你想${AW[A[v.a]]}，它${AW[g.p[1]]}。`, h[1] || al ? '' : `见面：你想${TW[T[v.t]]}，它${TW[g.p[0]]}。`, h[2] ? '' : `样子：你想用${F[v.f]}，它用${g.f.map(x => F[x]).join('和')}。`].filter(Boolean);
        el.innerHTML = `<h2 class="h">${al ? '“一直在”这一格，<wbr>还没有谁站着' : n === 3 ? '你这个点子，<wbr>已经有人做过了' : '你这个点子，<wbr>已经有近亲了'}</h2><p class="p">${al ? `18 个系统里，一个也没有。${n ? '另外两行，和你最像的是它：' : '离你最近的是它：'}` : n === 3 ? '三行都对上了。先去读它，再想你能多走哪一步。' : '18 个系统里，最像你的是它：'}</p><div class="card kn4"><p class="h s">${g.nm}</p>${g.en === g.nm ? '' : `<p class="sm" lang="en">${g.en}</p>`}<p class="p">${g.ln}</p><p class="sm">${g.who}，${g.yr}。${g.n}。${g.r}。</p><a class="more" href="${g.u}" target="_blank" rel="noopener">打开论文</a></div>${d.length ? `<p class="p"><b>你们最大的不同</b></p><div class="stack" style="gap:4px">${d.map(t => `<p class="p">${t}</p>`).join('')}</div>` : ''}`;
      };
      S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    gal(el) {
      const k = el.dataset.of, Q = JSON.parse(el.dataset.q), W = Q.walk, card = $('.gk', el), cells = $$('.gc', el), dots = $$('.gc i[data-i]', el), nav = t => `<div class="gk-b"><button class="rb" data-d="-1" aria-label="上一个">${ic('cl')}</button>${t}<button class="rb" data-d="1" aria-label="下一个">${ic('cr')}</button></div>`; let at = -1, cell = null;
      const me = () => { $$('.me14', el).forEach(n => n.remove()); cells.forEach(c => c.removeAttribute('data-me')); const v = S.get(k); if (!v || !v.a || !v.t) return; const x = { once: 0, weeks: 1, always: 2 }[v.t], y = { system: 0, together: 1, user: 2 }[v.a]; const c = cells.find(b => b.dataset.c === (x === 2 ? '2' : `${x},${y}`)), n = el1('<b class="me14">你</b>'); if (x === 2) { n.style.top = `${[78, 44, 7][y]}%`; c.dataset.me = y; } c.append(n); };
      const draw = () => {
        dots.forEach(d => d.classList.toggle('on', +d.dataset.i === W[at])); const g = at >= 0 ? Q.g[W[at]] : null, on = g ? g.p.join() : cell; cells.forEach(c => c.classList.toggle('on', c.dataset.c === on));
        card.innerHTML = g ? `<p class="sm">${Q.x[g.p[0]]}，${Q.y[g.p[1]]}</p><p class="h s">${g.nm}</p><p class="p">${g.ln}</p><p class="sm">${g.who}，${g.yr}。${g.n}。${g.r}。</p>${nav(`<a class="more" href="${g.u}" target="_blank" rel="noopener">打开论文</a>`)}` : cell === '2' ? `<p class="h s">这一列是空的</p><p class="p">18 个里，没有谁一直陪着。边上那个空心圈是个邻居，教练机器人 Vici。往下几屏会见到它。</p>${nav('<span></span>')}` : cell ? `<p class="h s">这一格也空着</p><p class="p">见上几周，由用户自己写。18 个里也没有。</p>${nav('<span></span>')}` : `<p class="p">点一格，看里面是谁。或者点箭头，一个一个逛过去。</p>${nav('<span class="sm">18 个系统</span>')}`;
      };
      el._frame = () => { at = -1; cell = null; draw(); };
      el.addEventListener('click', e => {
        const c = e.target.closest('.gc'), d = e.target.closest('[data-d]'); if (d) { at = at < 0 ? (d.dataset.d > 0 ? 0 : W.length - 1) : (at + +d.dataset.d + W.length) % W.length; cell = null; buzz(5); return draw(); } if (!c) return;
        const list = W.map((w, i) => i).filter(i => Q.g[W[i]].p.join() === c.dataset.c); if (!list.length) { at = -1; cell = c.dataset.c; } else { const j = list.indexOf(at); at = list[(j + 1) % list.length]; cell = null; } buzz(5); draw();
      });
      S.on(x => { if (x === k || x === '*') me(); }); me(); draw();
    },
    /* 第 15 章：五张卡，正面是他的答案，背面是那把尺 */
    five(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q); let v = new Set(S.get(k, []));
      const mark = () => { $$('.fv-c', el).forEach((b, i) => { b.classList.toggle('on', v.has(i)); b.setAttribute('aria-pressed', v.has(i)); }); const all = v.size === Q.length, a = $('[data-all]', el); if (a) a.hidden = all; $$('[data-after="five"]', el.closest('.screen')).forEach(x => { x.hidden = !all; }); };
      const draw = () => { el.innerHTML = Q.map(([id, kd, nm, ln]) => { const [i, t, s, n] = CARD[id](); return `<button class="fv-c"><span class="in"><span class="f">${ic(i)}<span><b>${t}</b><span class="sm">${s}</span></span><span class="n">${n}</span></span><span class="b">${ic('k' + (kd + 1))}<span><b>${nm}</b><span class="sm">${ln}</span></span></span></span></button>`; }).join('') + '<button class="btn ghost" data-all>一次全翻过来</button>'; mark(); };
      el._frame = a => { v = new Set(a); mark(); };
      el.addEventListener('click', e => { if (e.target.closest('[data-all]')) { Q.forEach((_, i) => setTimeout(() => { v.add(i); S.quiet(k, [...v]); mark(); buzz(5); }, calm.matches ? 0 : i * 130)); return; } const b = e.target.closest('.fv-c'); if (!b) return; const i = $$('.fv-c', el).indexOf(b); v.has(i) ? v.delete(i) : v.add(i); S.quiet(k, [...v]); mark(); buzz(6); });
      S.on(x => { if (['vividness', 'dateGuess', 'dateWorst', 'feeling', 'delay', 'circlesPre', '*'].includes(x)) { if (x === '*') v = new Set(); draw(); } }); draw();
    },
    /* 尺子墙 */
    wall(el) {
      const Q = JSON.parse(el.dataset.q), W = Q.r, card = $('.wlk', el), cells = $$('.wc', el), tg = $$('.wc i[data-i]', el), fs = $$('[data-f]', el), nav = t => `<div class="gk-b"><button class="rb" data-d="-1" aria-label="上一把">${ic('cl')}</button>${t}<button class="rb" data-d="1" aria-label="下一把">${ic('cr')}</button></div>`; let at = -1, f = [false, false];
      const lit = i => (!f[0] || W[i].q) && (!f[1] || W[i].k > 0), list = () => W.map((_, i) => i).filter(lit), dark = i => W.filter((w, j) => lit(j) && !w.k).length;
      const draw = () => {
        const g = W[at], L = list(), n = L.length; tg.forEach(t => { const i = +t.dataset.i; t.classList.toggle('off', !lit(i)); t.classList.toggle('on', i === at); }); cells.forEach(c => c.classList.toggle('on', !!g && c.dataset.c === `${g.s},${g.k}`)); fs.forEach((b, i) => b.setAttribute('aria-pressed', f[i]));
        card.innerHTML = g ? `<p class="sm">${Q.s[g.s]}，${Q.k[g.k]}</p><p class="h s">${g.nm}</p><p class="p">${g.how}</p><p class="sm"><b>要多久</b>　${g.t}</p><p class="sm"><b>坑在哪</b>　${g.pit}</p>${nav(g.u ? `<a class="more" href="https://doi.org/${g.u}" target="_blank" rel="noopener">${g.by.split('，')[0]}</a>` : '<span class="xs">我出的主意，<wbr>还没找到谁验证过</span>')}`
          : `<p class="p">${f[0] && f[1] ? `<b>只剩 ${n} 把：${n === 1 ? W[L[0]].nm : ''}。</b>又快，又不靠他自己说的尺，就这么少。` : f[0] ? `<b>亮着 ${n} 把。</b>快是快，可是里面有 ${dark()} 把，要靠他自己说。` : f[1] ? `<b>亮着 ${n} 把。</b>它们不听他怎么说，看他说出了什么、做了什么。` : '点一格，看上面挂着哪把尺。虚线的三把，是我出的主意。'}</p>${nav(`<span class="sm">${n} 把尺</span>`)}`;
      };
      el._frame = (a, b) => { at = a; f = b || [false, false]; draw(); };
      el.addEventListener('click', e => {
        const c = e.target.closest('.wc'), d = e.target.closest('[data-d]'), b = e.target.closest('[data-f]'); buzz(5);
        if (b) { f[+b.dataset.f] = !f[+b.dataset.f]; at = -1; return draw(); }
        if (d) { const L = list(), i = L.indexOf(at); at = i < 0 ? L[d.dataset.d > 0 ? 0 : L.length - 1] : L[(i + +d.dataset.d + L.length) % L.length]; return draw(); }
        if (c) { const L = $$('i[data-i]', c).map(t => +t.dataset.i), M = L.filter(lit), U = M.length ? M : L, j = U.indexOf(at); at = U[(j + 1) % U.length]; draw(); }
      }); draw();
    },
    /* 同一件事，三种问法。一道一道来，最后摆在一起 */
    ask3(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), n = Q.qs.length; let v = S.get(k), t = [], i = 0;
      const ask = () => { el.innerHTML = `<div class="dots" aria-label="第 ${i + 1} 问，共 ${n} 问">${Q.qs.map((_, j) => `<i class="${j <= i ? 'on' : ''}"></i>`).join('')}</div><div class="card a3-q"><p class="sm">${Q.qs[i][0]}</p><p class="h s">${Q.qs[i][1]}</p><output class="you-n">5</output><input class="rng" type="range" min="0" max="10" step="1" value="5" aria-label="0 到 10 分"><div class="ends"><span>${Q.ends[0]}</span><span>${Q.ends[1]}</span></div></div><button class="btn" data-ok>${i < n - 1 ? '下一问' : '三个数摆在一起'}</button>`; const r = $('.rng', el), o = $('output', el), d = () => { o.textContent = r.value; r.style.setProperty('--p', r.value * 10 + '%'); }; r.addEventListener('input', d); d(); };
      const done = () => {
        const [a, b, c] = v, x = Math.abs(a - b), y = Math.abs(a - c), say = x > y ? `<b>一减二，差 ${x} 分。一减三，${y ? `只差 ${y} 分` : '一分不差'}。</b>${a > b ? '光看前一个，就会说你“猜重了”。' : '光看前一个，就会说你“猜错了”。'}可是你没有变，变的是问法。` : x === y && !x ? '三个数一样。这回看不出问法的差别，往下看论文里怎么说。' : '你的三个数，没有照我想的来。没关系，这只是尝一尝，往下看论文里怎么说。';
        el.innerHTML = `<div class="card a3-r">${Q.qs.map(([h, , s], j) => `<div><p class="sm"><b>${'一二三'[j]}</b>　${s}</p><div class="a3-l"><i style="left:${a * 10}%"></i><b style="left:${v[j] * 10}%">${v[j]}</b></div></div>`).join('')}</div><p class="p">${say}</p><button class="btn line" data-re>再来一次</button>`; $$('[data-after="ask3"]', el.closest('.screen')).forEach(z => { z.hidden = false; });
      };
      el._frame = a => { v = a; done(); };
      el.addEventListener('click', e => { if (e.target.closest('[data-re]')) { t = []; i = 0; return ask(); } if (!e.target.closest('[data-ok]')) return; t[i] = +$('.rng', el).value; buzz(8); if (++i < n) return ask(); v = [...t]; S.quiet(k, v); done(); });
      S.on(z => { if (z === '*') { v = null; t = []; i = 0; ask(); } }); v ? done() : ask();
    },
    /* 配一对尺：记下他选的是哪一站，第 17 章直接带过去 */
    kit(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), bs = $$('[data-s]', el), card = $('.kt-c', el);
      const draw = () => { const s = S.get(k), p = Q.p[s]; bs.forEach((b, i) => b.setAttribute('aria-checked', i === s)); card.innerHTML = p ? `${[['近的', p.near], ['远的', p.far]].map(([h, [kd, n, w]]) => `<div class="kt-r">${ic(Q.ki[kd])}<div><p class="sm">${h}</p><p class="p"><b>${n}</b></p><p class="sm">${w}</p></div></div>`).join('')}<p class="p kt-m"><b>提醒：</b>${p.mind}</p><p class="xs">已经放进你的档案，第 17 章会接着用。</p>` : '<p class="p">选一站，尺子就挂出来。</p>'; };
      el.addEventListener('click', e => { const b = e.target.closest('[data-s]'); if (!b) return; S.set(k, +b.dataset.s); buzz(8); }); S.on(x => { if (x === k || x === '*') draw(); }); draw();
    },
    /* 第 16 章：三个 AI 回同一句话。选完才亮名字 */
    say3(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q);
      const draw = () => { const v = S.get(k), e = S.get('event', 'paper'), on = v != null; el.innerHTML = `<p class="bub u">${FT.events[e].llm_line}</p>${(Q.r[e] || Q.r.paper).map((t, i) => `<button class="sy3-b" aria-pressed="${v === i}" data-i="${i}"><span class="who">${'甲乙丙'[i]}${on ? `，像${Q.nm[i]}` : ''}</span><span class="bub a">${t}</span></button>`).join('')}${on ? `<p class="p">${Q.say[v]}</p>` : ''}`; $$('[data-after="say3"]', el.closest('.screen')).forEach(x => { x.hidden = !on; }); };
      el.addEventListener('click', e => { const b = e.target.closest('.sy3-b'); if (!b) return; S.set(k, +b.dataset.i); buzz(8); }); S.on(x => { if (x === k || x === 'event' || x === '*') draw(); }); draw();
    },
    /* 六把椅子 */
    seats(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), st = $$('.st', el), ph = $('.ph16', el), hop = $('.hop', ph), card = $('.se-c', el); let v = new Set(S.get(k, [])), at = -1;
      const row = (c, i, h, [t, l, w]) => `<div class="se-r ${c}"><p class="sm">${ic(i)}${h}</p><p class="p"><b>${t}</b></p><p class="bub a">“${l}”</p>${w ? `<p class="xs">${w}</p>` : ''}</div>`;
      const draw = () => { st.forEach((s, i) => { s.classList.toggle('on', i === at); s.classList.toggle('past', v.has(i)); }); const q = Q[at], a = v.size === Q.length; ph.classList.toggle('in', !!q); if (q) ph.style.transform = `translate(${st[at].dataset.x}px, ${st[at].dataset.y}px)`; card.innerHTML = q ? `<p class="h s">${q.n}</p>${row('ok', 'ck', '坐好了', q.ok)}${row('no', 'wn', '坐坏了', q.no)}` : '<p class="p">六站，六把空椅子。<b>点一站，让 AI 坐过去。</b></p>'; $$('[data-after="seats"]', el.closest('.screen')).forEach(x => { x.hidden = !a; }); };
      const go = i => { at = i; v.add(i); S.quiet(k, [...v]); hop.classList.remove('j'); void ph.getBoundingClientRect(); hop.classList.add('j'); buzz(6); draw(); };
      el._frame = i => { at = i; draw(); };
      st.forEach((s, i) => { s.addEventListener('click', () => go(i)); s.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(i); } }); }); S.on(x => { if (x === '*') { v = new Set(); at = -1; draw(); } }); draw();
    },
    /* 岗位说明：选一站，选一把椅子，拼出一段提示词。第 17 章会接着用 */
    job(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), card = $('.jb-c', el), bs = $$('[data-s]', el), br = $$('[data-r]', el), get = () => ({ s: S.get('kit15', null), r: null, l: 'zh', ...S.get(k, {}) });
      const lines = (s, r, l) => jobLines(Q, s, r, l), text = (s, r, l) => jobStr(Q, s, r, l);
      const draw = () => {
        const { s, r, l } = get(), ok = s != null && r != null; bs.forEach((b, i) => b.setAttribute('aria-checked', i === s)); br.forEach((b, i) => b.setAttribute('aria-checked', i === r));
        card.innerHTML = ok ? `<div class="jb-h"><p class="sm"><b>岗位说明</b></p><div class="jb-l">${[['zh', '中文'], ['en', 'English']].map(([c, t]) => `<button data-l="${c}" aria-pressed="${c === l}">${t}</button>`).join('')}</div></div><div class="jb-t" lang="${l === 'zh' ? 'zh-CN' : 'en'}">${lines(s, r, l).map(([a, b]) => `<div><p class="xs">${a}</p>${Array.isArray(b) ? `<ol>${b.map(x => `<li>${x}</li>`).join('')}</ol>` : `<p class="p">${b}</p>`}</div>`).join('')}</div><button class="btn" data-copy>复制，去试一试</button><p class="sm jb-e"><b>这把椅子的证据：</b>${Q.ro[r].ev}</p><p class="sm"><b>配的两把尺：</b>近的，${Q.p[s].near[1]}；远的，${Q.p[s].far[1]}。</p>` : `<p class="p">${s == null ? '先选一站，再选一把椅子。' : '再选一把椅子。'}说明就写好了。</p>`;
      };
      el._frame = (s, r, l) => { const o = S.get(k); S.quiet(k, { s, r, l: l || 'zh' }); draw(); return o; };
      el.addEventListener('click', async e => {
        const a = e.target.closest('[data-s]'), b = e.target.closest('[data-r]'), c = e.target.closest('[data-l]'), d = e.target.closest('[data-copy]'), o = get(); if (a) S.set(k, { ...o, s: +a.dataset.s }); if (b) S.set(k, { ...o, r: +b.dataset.r }); if (c) S.quiet(k, { ...o, l: c.dataset.l }), draw(); if (a || b || c) buzz(8);
        if (d) copy(d, text(o.s, o.r, o.l), '已复制，去贴给它', '复制，去试一试');
      }); S.on(x => { if (x === k || x === 'kit15' || x === '*') draw(); }); draw();
    },
    /* 第 17 章：一张填好的卡，一格一格亮 */
    sheet17(el) {
      const k = el.dataset.key, rs = $$('.s17-r', el), b = $('[data-lit]', el);
      const draw = () => { const n = S.get(k, 1); rs.forEach((r, i) => { r.classList.toggle('on', i < n); r.classList.toggle('wait', i >= n); }); b.hidden = n >= rs.length; b.textContent = n === rs.length - 1 ? '看最后一格' : '看下一格'; $$('[data-after="sheet17"]', el.closest('.screen')).forEach(x => { x.hidden = n < rs.length; }); };
      el.addEventListener('click', () => { const n = S.get(k, 1); if (n >= rs.length) return; S.quiet(k, n + 1); buzz(6); draw(); }); S.on(x => { if (x === '*') draw(); }); draw();
    },
    /* 填了一半的卡：四格，一格一题。选对了，就填进去 */
    fill17(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), rs = $$('.s17-r', el).slice(-Q.length); let pick = null;
      const draw = () => { const n = S.get(k, 0); rs.forEach((r, i) => { const q = Q[i]; r.classList.toggle('on', i < n); r.classList.toggle('open', i === n); r.classList.toggle('wait', i > n); $('.s17-b', r).innerHTML = i < n ? `<p class="p">${q.o[q.right][0]}。</p>` : i === n ? `<div class="o17">${q.o.map(([t, f], x) => `<button data-x="${x}" aria-pressed="${x === pick}"${x === pick && x === q.right ? ' class="ok"' : ''}><span>${t}</span><i class="mk">${ic('ck')}</i>${x === pick ? `<small role="status">${f}</small>` : ''}</button>`).join('')}</div>${pick === q.right ? `<button class="btn" data-nx>${n === Q.length - 1 ? '填进去' : '填进去，看下一格'}</button>` : ''}` : ''; }); $$('[data-after="fill17"]', el.closest('.screen')).forEach(x => { x.hidden = n < Q.length; }); };
      el.addEventListener('click', e => { const b = e.target.closest('[data-x]'), nx = e.target.closest('[data-nx]'); if (b) { pick = +b.dataset.x; buzz(8); draw(); } if (nx) { S.quiet(k, S.get(k, 0) + 1); pick = null; buzz(10); draw(); } }); S.on(x => { if (x === '*') { pick = null; draw(); } }); draw();
    },
    /* 十四个空位，按站看。挑一道，它就进到卡里 */
    gaps17(el) {
      const k = el.dataset.key, bs = $$('[data-s]', el), box = $('.g17-l', el); q17 = null; let at = null;
      const draw = () => { const Q = Q17(), p = P17(); at ??= p.g != null ? Q.gaps[p.g].s : S.get('job16')?.s ?? S.get('kit15') ?? 1; bs.forEach((b, i) => b.setAttribute('aria-checked', i === at)); box.innerHTML = Q.gaps.map((x, i) => [x, i]).filter(([x]) => x.s === at).map(([x, i]) => `<div class="card g17-c${i === p.g ? ' on' : ''}"><p class="h s">${x.t}</p><p class="p">${x.q}</p><p class="sm"><b>走到哪了：</b>${x.near}</p><a class="more" href="#${x.at[0]}">${x.at[1]}</a><button class="btn ${i === p.g ? 'line' : 'ghost'}" data-g="${i}">${i === p.g ? '已经在你的卡里' : '挑这一道'}</button></div>`).join(''); $$('[data-after="gaps17"]', el.closest('.screen')).forEach(x => { x.hidden = p.g == null; }); };
      el.addEventListener('click', e => { const s = e.target.closest('[data-s]'), g = e.target.closest('[data-g]'); if (s) { at = +s.dataset.s; draw(); buzz(6); } if (g) { S.set(k, { ...P17(), g: +g.dataset.g }); buzz(12); } }); S.on(x => { if (x === k || x === '*') { if (x === '*') at = null; draw(); } }); draw();
    },
    /* 你的一页纸：左边四格跟着题目走，后面四格自己点 */
    plan17(el) {
      const k = el.dataset.key, rs = $$('.s17-r', el); let open = null;
      const has = (p, i) => !!cell17(p, i), next = p => [4, 5, 6, 7].find(i => !has(p, i)) ?? null;
      const op = (on, x, t, f, c = '') => `<button data-x="${x}" aria-pressed="${on}"><span>${t}</span><i class="mk">${ic('ck')}</i>${on && f ? `<small>${f}</small>` : ''}</button>`;
      const body = (p, i) => {
        const Q = Q17(), g = G17(p), r = p.r || { n: 1, f: 1, b: null };
        if (i === 4) return [Q.cmp.map((c, j) => op(p.c.includes(j), j, j === 2 ? g.m[0] : c[0], c[1])).join(''), !p.c.length ? '最多挑两组。' : p.c.length === 1 && p.c[0] === 0 ? '只跟“不管”比，赢了也说不清是谁的功劳。再加一组？' : p.c.length > 1 ? '三组人，两个问题，一次答完。' : ''];
        if (i === 5) return [op(!!r.n, 'n', `近的：${g.nr[0]}`) + op(!!r.f, 'f', `远的：${g.fr[0]}`) + Q.bad.map((b, j) => op(r.b === j, j, `坏事尺：${b[0]}`)).join(''), !r.f ? '没有远的，就不知道日子变没变。' : !r.n ? '没有近的，没效果的时候，不知道卡在哪一步。' : r.b == null ? '一近一远已经替你挂上。再挑一把坏事尺。' : '三把都挂上了。'];
        if (i === 6) return [Q.dur.map((d, j) => op(p.d === j, j, d[0], d[1])).join(''), p.d != null && p.d < g.d ? '这道题的远尺，恐怕要多等一阵才看得到。' : ''];
        return [Q.mind.map((m, j) => op(p.m.includes(j), j, m[0], m[1])).join(''), p.m.length ? '' : '最多挑两条。这一格最要紧。'];
      };
      const draw = () => { const p = P17(); rs.forEach((r, i) => { const b = $('.s17-b', r), is = i === open; r.classList.toggle('open', is); r.classList.toggle('tap', i > 3 && !is); r.classList.toggle('on', has(p, i)); if (is) { const [o, tip] = body(p, i); b.innerHTML = `<div class="o17">${o}</div>${tip ? `<p class="sm" role="status">${tip}</p>` : ''}${has(p, i) ? `<button class="btn" data-nx>${next(p) == null ? '填好了' : '好了，下一格'}</button>` : ''}`; } else { const t = cell17(p, i); b.innerHTML = t ? `<p class="p">${t}</p>` : '<p class="p em">点这里选</p>'; if (i === 0) b.innerHTML = `<p class="p">${t}</p><p class="h s">${G17(p).t}</p><p class="sm">${p.g == null ? '这是例子。' : ''}<a href="#${el.dataset.to}">换一道题</a></p>`; if (i > 3) { r.setAttribute('role', 'button'); r.tabIndex = 0; } } if (is) { r.removeAttribute('role'); r.removeAttribute('tabindex'); } }); $$('[data-after="plan17"]', el.closest('.screen')).forEach(x => { x.hidden = next(p) != null; }); };
      const set = v => { const p = P17(); S.set(k, { ...p, g: p.g ?? EX17, ...v }); }, flip = (a, x) => a.includes(x) ? a.filter(y => y !== x) : [...a, x].slice(-2);
      el._frame = (p, o) => { const was = S.get(k); S.quiet(k, p); open = o; draw(); return was; };
      const text = () => { const Q = Q17(), p = P17(), g = G17(p), n = S.get('power17'), N = [22, 64, 146, 394, 2454]; return [`我的研究设计卡（草稿）`, `题目：${g.t}`, `问题：${g.q}`, '', ...Q.cells.map((c, i) => `${i + 1} ${c}：${cell17(p, i) || '（还没填）'}`), n != null ? `人数：每组 ${N[n].toLocaleString('en-US')} 人` : '人数：（还没算）', '', '给 AI 的岗位说明', jobStr(Q, g.s, g.r, 'zh')].join('\n'); };
      el.addEventListener('click', e => {
        const x = e.target.closest('[data-x]'), nx = e.target.closest('[data-nx]'), c = e.target.closest('[data-copy]'), r = e.target.closest('.s17-r'); if (c) return copy(c, text(), '已复制，去聊天里说', '复制整张卡'); if (e.target.closest('a')) return;
        if (x) { const p = P17(), v = x.dataset.x, j = +v; buzz(8); if (open === 4) set({ c: flip(p.c, j) }); else if (open === 5) { const q = { ...(p.r || { n: 1, f: 1, b: null }) }; if (v === 'n' || v === 'f') q[v] = q[v] ? 0 : 1; else q.b = q.b === j ? null : j; set({ r: q }); } else if (open === 6) set({ d: p.d === j ? null : j }); else set({ m: flip(p.m, j) }); return; }
        if (nx) { open = next(P17()); buzz(10); draw(); return; } if (r?.classList.contains('tap')) { open = +r.dataset.i; if (open === 5 && !P17().r) set({ r: { n: 1, f: 1, b: null } }); buzz(6); draw(); }
      });
      el.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target.matches('.s17-r.tap')) { e.preventDefault(); e.target.click(); } }); S.on(x => { if (x === k || x === '*') { if (x === '*') open = null; draw(); } }); open = S.get(k)?.c?.length ? null : 4; draw();
    },
    /* 假摘要，三种结局 */
    abs17(el) {
      const k = el.dataset.key, es = $$('[data-e]', el), box = $('.a17', el), get = () => ({ e: 1, l: 'en', ...S.get(k, {}) });
      const draw = () => { const { e, l } = get(), p = P17(); es.forEach((b, i) => b.setAttribute('aria-pressed', i === e)); box.innerHTML = `<div class="jb-h"><p class="sm"><b>${p.g == null ? '例子' : '你的'}假摘要</b></p><div class="jb-l">${[['en', 'English'], ['zh', '中文']].map(([c, t]) => `<button data-l="${c}" aria-pressed="${c === l}">${t}</button>`).join('')}</div></div><div class="a17-t" lang="${l === 'zh' ? 'zh-CN' : 'en'}">${abs17(p, e, l).map((t, i) => `<p${i === 3 ? ' class="end"' : ''}>${t}</p>`).join('')}</div><p class="xs">方括号里是空的，等真数据来填。</p>`; };
      el._frame = (e, l) => { const o = S.get(k); S.quiet(k, { e, l }); draw(); return o; };
      el.addEventListener('click', ev => { const b = ev.target.closest('[data-e]'), l = ev.target.closest('[data-l]'), c = ev.target.closest('[data-copy]'), g = get(); if (b) S.quiet(k, { ...g, e: +b.dataset.e }); if (l) S.quiet(k, { ...g, l: l.dataset.l }); if (b || l) { buzz(6); draw(); } if (c) copy(c, abs17(P17(), g.e, g.l).join(g.l === 'en' ? ' ' : '').replace(/<\/?i>/g, ''), '已复制', '复制这一段'); });
      S.on(x => { if (x === 'plan17' || x === '*') draw(); }); draw();
    },
    /* 地图上插旗 */
    flag17(el) {
      const st = $$('.st', el), fg = $('.fg17', el), card = $('.card', el);
      const draw = () => { const p = P17(), g = p.g == null ? null : G17(p); st.forEach((s, i) => s.classList.toggle('on', g?.s === i)); fg.classList.toggle('in', !!g); if (g) fg.style.transform = `translate(${st[g.s].dataset.x}px, ${st[g.s].dataset.y}px)`; card.innerHTML = g ? `<p class="sm">你的旗，插在“${Q17().n[g.s]}”</p><p class="h s">${g.t}</p><p class="p">${g.q}</p>` : `<p class="p">旗还在你手里。<a href="#${el.dataset.to}">回去挑一道题</a>，它就插上了。</p>`; };
      S.on(x => { if (x === 'plan17' || x === '*') draw(); }); draw();
    },
    mine17(el) { const draw = () => { const p = P17(); el.textContent = p.g == null ? el.dataset.def : G17(p).q; }; S.on(x => { if (x === 'plan17' || x === '*') draw(); }); draw(); },
    /* 他在第 0 章猜的那个日子 */
    when17(el) { const d0 = el.textContent, draw = () => { const g = S.get('dateGuess'), e = FT.events[S.get('event')], d = g && Day.un(g); el.textContent = d ? `你在第 0 章给${e ? e.short : '那件事'}猜了一个日子：${d.getMonth() + 1}\u00a0月 ${d.getDate()}\u00a0日。到那天，回来看看。` : d0; }; S.on(x => { if (/^dateGuess$|^event$|^\*$/.test(x)) draw(); }); draw(); },
    /* 十四天，一天一格。不数连续天数 */
    path17(el) {
      const k = el.dataset.key, Q = JSON.parse(el.dataset.q), bs = $$('.p17-g button', el), card = $('.p17-c', el), get = () => ({ at: null, done: [], ...S.get(k, {}) });
      const draw = () => { const { at, done } = get(), i = at ?? 0, q = Q[i], is = done.includes(i); bs.forEach((b, j) => { b.setAttribute('aria-selected', j === i); b.classList.toggle('p17-d', done.includes(j)); }); card.innerHTML = `<p class="sm">第 ${q.d} 天，大约 ${q.m} 分钟</p><p class="h s">${q.th}</p><p class="p"><b>${q.lb}</b></p><p class="sm" lang="en">${q.ti}</p><p class="p"><b>读哪几节：</b>${q.rd}</p><p class="p"><b>带着这三问去读</b></p><ol>${q.lk.map(x => `<li>${x}</li>`).join('')}</ol><a class="btn ghost" href="${q.u}" target="_blank" rel="noopener">打开原文</a>${q.u2 ? `<a class="btn ghost" href="${q.u2}" target="_blank" rel="noopener">打开免费的那篇</a>` : ''}<p class="xs">${q.ac}。要联网才打得开。</p><button class="btn line" data-ok>${is ? '读过了，点一下撤回' : '这篇读完了'}</button>`; };
      el._frame = i => { const o = S.get(k); S.quiet(k, { at: i, done: [] }); draw(); return o; };
      el.addEventListener('click', e => { const b = e.target.closest('[data-i]'), ok = e.target.closest('[data-ok]'), g = get(); if (b) S.quiet(k, { ...g, at: +b.dataset.i }); if (ok) { const i = g.at ?? 0; S.quiet(k, { ...g, at: i, done: g.done.includes(i) ? g.done.filter(x => x !== i) : [...g.done, i] }); } if (b || ok) { buzz(8); draw(); } }); S.on(x => { if (x === '*') draw(); }); draw();
    },
    /* 走之前，把地图走一遍：做一道，亮一站；只记第一次选的 */
    review17(el) {
      const k = el.dataset.key, qs = $$('.r17-q', el), st = $$('.st', el), ds = $$('.dots i', el), nx = $('[data-nextq]', el), ctl = $('[data-ctl]', el), end = $('.r17-e', el), get = () => ({ i: 0, a: {}, ...S.get(k, {}) });
      const draw = () => { const { i, a } = get(), over = i >= qs.length; qs.forEach((q, j) => { q.hidden = j !== i; }); st.forEach((s, j) => s.classList.toggle('on', over || qs.some(q => +q.dataset.s === j && q.dataset.q in a))); ds.forEach((d, j) => d.classList.toggle('on', j <= i)); ctl.hidden = over; end.hidden = !over; nx.disabled = !over && !(qs[i].dataset.q in a); nx.textContent = i === qs.length - 1 ? '看看地图' : '下一题';
        if (over) { const no = qs.filter(q => a[q.dataset.q] === 0); end.innerHTML = `<p class="h s">六站都亮了。</p>${no.length ? `<p class="p">这几处，值得再走一遍：</p><div class="lks">${no.map(q => `<a class="more" href="#${q.dataset.to}">第 ${+q.dataset.to.slice(2)} 章：${q.dataset.nm}</a>`).join('<br>')}</div>` : '<p class="p">这十道，你都是一次就想对的。</p>'}<button class="btn line" data-re>再走一遍</button>`; } };
      el.addEventListener('click', e => { const o = e.target.closest('.opt'), g = get(); if (o) { const id = o.closest('.r17-q').dataset.q; if (!(id in g.a)) S.quiet(k, { ...g, a: { ...g.a, [id]: o.classList.contains('r') ? 1 : 0 } }); draw(); } if (e.target.closest('[data-nextq]')) { e.stopPropagation(); S.quiet(k, { ...g, i: g.i + 1 }); buzz(8); draw(); } if (e.target.closest('[data-re]')) { S.quiet(k, { i: 0, a: {} }); $$('.opt', el).forEach(b => { b.setAttribute('aria-pressed', false); b.classList.remove('show', 'ok'); }); draw(); } });
      S.on(x => { if (x === '*') draw(); }); draw();
    },
    /* 计时：一个圈走完，然后把 data-after 露出来 */
    timer(el) {
      const sec = +el.dataset.sec, b = $('.btn', el), C = 2 * Math.PI * 44, ring = $('.r1', el), t = $('.tm', el); ring.setAttribute('stroke-dasharray', C); ring.setAttribute('stroke-dashoffset', C); let run = null;
      const done = () => { clearInterval(run); run = null; t.textContent = '到了'; ring.setAttribute('stroke-dashoffset', 0); b.textContent = '再来一次'; $$('[data-after="timer"]', el.closest('.screen')).forEach(n => { n.hidden = false; }); buzz([40, 60, 40]); };
      b.addEventListener('click', () => { if (run) return done(); let left = sec * 10; t.textContent = sec; b.textContent = '提前结束'; run = setInterval(() => { left--; ring.setAttribute('stroke-dashoffset', C * left / (sec * 10)); t.textContent = Math.ceil(left / 10); if (left <= 0) done(); }, 100); });
    }
  };
};
