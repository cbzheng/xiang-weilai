// 互动零件。每个零件是一个函数，吃一个带 data-part 的元素；正文都已经在页面里。
{
  const $ = (s, r = document) => r.querySelector(s), $$ = (s, r = document) => [...r.querySelectorAll(s)];
  const calm = matchMedia('(prefers-reduced-motion: reduce)'), S = window.Store, FT = window.FT;
  const pic = n => window.PIC?.[n] || `img/${n}.webp`; // 离线版把图都装在 window.PIC 里
  const ic = id => `<svg viewBox="0 0 24 24" aria-hidden="true"><use href="#${id}"/></svg>`;
  const buzz = n => { try { navigator.vibrate?.(n); } catch { /* 不支持就算了 */ } };
  const later = (f, ms = 0) => setTimeout(f, calm.matches ? Math.min(ms, 60) : ms);

  /* 日期，全部按手机本地时间 */
  const day0 = (d = new Date()) => new Date(d.getFullYear(), d.getMonth(), d.getDate(), 12), addD = (d, n) => new Date(d.getFullYear(), d.getMonth(), d.getDate() + n, 12);
  const iso = d => `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`, un = s => { const [y, m, d] = s.split('-').map(Number); return new Date(y, m - 1, d, 12); };
  const gap = (a, b) => Math.round((b - a) / 864e5), zhD = d => `${d.getFullYear() !== new Date().getFullYear() ? d.getFullYear() + ' 年 ' : ''}${d.getMonth() + 1} 月 ${d.getDate()} 日`;
  window.Day = { day0, iso, un, gap, zhD };

  /* 他选的那件事，和他挑的三样零件 */
  const ev = () => FT.events[S.get('event', 'paper')], PICK = { who: ['p1', '老同学'], where: ['g1', '以前的教室'], what: ['o1', '一把伞'] };
  const pick = k => S.get('pick', {})[k] || PICK[k];
  const refresh = (root = document) => {
    $$('[data-evt]', root).forEach(e => { e.textContent = e.dataset.evt.split('.').reduce((o, k) => o?.[k], ev()) ?? ''; });
    $$('.vivid[data-ev]', root).forEach(e => { e.hidden = e.dataset.ev !== S.get('event', 'paper'); });
    $$('[data-pk]', root).forEach(e => { e.textContent = pick(e.dataset.pk)[1]; });
    $$('[data-scene]', root).forEach(drawScene);
    $$('[data-none]', root).forEach(e => { e.hidden = S.get(e.dataset.none) != null; }); // 只在他还没做过那个任务时才出现
    $$('[data-echo]', root).forEach(e => { const v = S.get(e.dataset.echo); if (v != null && v !== '') e.textContent = Array.isArray(v) ? v.join('、') : v; }); // 把他前面选过的词放回来
  };

  /* 立体小场景：同一个正交镜头拍的抠图，按真实坐标叠在一起。单位：场景宽 7.6，高 5.9 */
  const IT = { p1: [2.3, .75], p2: [2.3, .75], p3: [2.3, .75], you: [2.3, .75], o1: [2.6, .85], o2: [1.8, .4], o3: [1.8, .28] };
  const AT = { who: [.12, -.70, 0], you: [1.05, -.92, 0], o1: [.62, -.80, 1.16], o2: [.18, -1.62, 0], o3: [.30, -1.58, 0] };
  const place = (id, [x, y, z]) => { const [w, cz] = IT[id], sx = .7071 * (x + y), sy = .3536 * (y - x) + .866 * (z + cz - .75); return { l: 50 + sx / 7.6 * 100, t: (3.05 - sy) / 5.9 * 100, w: w / 7.6 * 100 }; };
  const layer = (id, p, k = '') => `<img src="${pic(`l-${id}`)}" alt="" decoding="async" class="${k}" style="left:${p.l.toFixed(2)}%;top:${p.t.toFixed(2)}%;width:${p.w.toFixed(2)}%;translate:-50% -50%">`;
  function drawScene(el) {
    const [g, p, o] = el.dataset.scene === 'mine' ? ['where', 'who', 'what'].map(k => pick(k)[0]) : el.dataset.scene.split(','), fall = 'lift' in el.dataset, key = [g, p, o].join(); if (el.dataset.drawn === key) return; el.dataset.drawn = key;
    el.innerHTML = `<img src="${pic(g)}" alt="${el.dataset.scene === 'mine' ? '你刚才拼出来的场景' : '一个拼好的场景'}" decoding="async" style="inset:0;width:100%">` + layer(p, place(p, AT.who), fall ? 'fall f1' : '') + layer('you', place('you', AT.you), fall ? 'fall f2' : '') + layer(o, place(o, AT[o]), fall ? 'fall f3' : '');
  }

  const PART = {
    event(el) {
      const set = v => $$('.ev', el).forEach(b => b.setAttribute('aria-checked', b.dataset.v === v)); set(S.get('event', 'paper'));
      el.addEventListener('click', e => { const b = e.target.closest('.ev'); if (!b) return; set(b.dataset.v); S.set('event', b.dataset.v); refresh(); buzz(6); });
    },
    picks(el) {
      const k = el.dataset.key, set = v => $$('.pick', el).forEach(b => b.setAttribute('aria-checked', b.dataset.v === v)); set(pick(k)[0]);
      el.addEventListener('click', e => { const b = e.target.closest('.pick'); if (!b) return; set(b.dataset.v); S.set('pick', { ...S.get('pick', {}), [k]: [b.dataset.v, b.dataset.t] }); refresh(); buzz(6); });
    },
    chips(el) {
      const k = el.dataset.key, multi = 'multi' in el.dataset, none = el.dataset.none; let on = S.get(k, multi ? [] : null);
      const has = v => multi ? on.includes(v) : on === v, draw = () => { $$('.chip', el).forEach(b => b.setAttribute('aria-pressed', has(b.dataset.v))); $$(`[data-when^="${k}:"]`).forEach(n => { n.hidden = !has(n.dataset.when.split(':')[1]); }); }; draw();
      el.addEventListener('click', e => { const b = e.target.closest('.chip'); if (!b) return; const v = b.dataset.v; if (multi) on = has(v) ? on.filter(x => x !== v) : v === none ? [v] : [...on.filter(x => x !== none), v]; else on = has(v) ? null : v; S.set(k, on); draw(); buzz(6); });
    },
    /* 闭眼 10 秒：黑屏，走完一圈以后变亮，闭着眼也能察觉 */
    eyes(btn) {
      btn.addEventListener('click', () => {
        const C = 2 * Math.PI * 92, o = document.createElement('div'); o.className = 'eyes'; o.setAttribute('role', 'dialog'); o.setAttribute('aria-label', '闭眼 10 秒');
        o.innerHTML = `<p>闭上眼。</p><svg viewBox="0 0 200 200" aria-hidden="true"><circle class="r0" cx="100" cy="100" r="92"/><circle class="r1" cx="100" cy="100" r="92" stroke-dasharray="${C}" stroke-dashoffset="${C}"/></svg><button>提前结束</button>`;
        document.body.append(o); document.documentElement.style.overflow = 'hidden'; const quit = $('button', o); quit.focus();
        const an = $('.r1', o).animate([{ strokeDashoffset: C }, { strokeDashoffset: 0 }], { duration: 1e4, easing: calm.matches ? 'steps(10)' : 'linear', fill: 'forwards' }); let over = false;
        const end = full => { if (over) return; over = true; an.pause(); if (full) { o.classList.add('lit'); $('p', o).textContent = '可以睁眼了。'; buzz([40, 60, 40]); } setTimeout(() => { o.remove(); document.documentElement.style.overflow = ''; removeEventListener('keydown', esc); const n = btn.closest('.screen').querySelector('.chips, .feel'); n?.scrollIntoView({ block: 'center', behavior: calm.matches ? 'auto' : 'smooth' }); n?.querySelector('button, input').focus({ preventScroll: true }); }, full ? 2100 : 0); };
        const esc = e => { if (e.key === 'Escape') end(false); }; addEventListener('keydown', esc); an.onfinish = () => end(true); quit.onclick = () => end(false);
      });
    },
    vivid(el) {
      const r = $('.rng', el), out = $('.lvl', el), W = ['', '只剩一个念头', '有一点影子', '看得出大概', '一半清楚，一半模糊', '看得见样子', '细节也在', '像站在现场'];
      const draw = () => { const v = +r.value, f = (v - 1) / 6 * 3; r.style.setProperty('--p', (v - 1) / 6 * 100 + '%'); out.textContent = `${v}，${W[v]}`; $$('.vivid', el).forEach(b => $$('img', b).forEach((im, i) => { im.style.opacity = i ? Math.max(0, Math.min(1, f - i + 1)) : 1; })); };
      r.value = S.get('vividness', 4); draw(); r.addEventListener('input', draw); r.addEventListener('change', () => S.set('vividness', +r.value));
    },
    mood(el) {
      const r = $('.rng', el), out = $('.mood-n', el), m = $('.mouth', el), bg = $('.fbg', el);
      const draw = () => { const v = +r.value, t = v / 10, a = -3 + 13 * t, b = a + Math.max(0, t - .35) * 78, y = 122 - 6 * t; r.style.setProperty('--p', v * 10 + '%'); out.textContent = v; m.setAttribute('d', `M58,${y} Q100,${y + 2 * a + 6} 142,${y} Q100,${y + 2 * b + 7} 58,${y} Z`); bg.style.fill = `color-mix(in oklab, #ffcf4a ${12 + t * 88}%, #d6dae0)`; $$('.eye', el).forEach(e => { e.style.transform = `scaleY(${t > .75 ? 1 - (t - .75) * 2.2 : 1})`; }); };
      r.value = S.get('feeling', 7); draw(); r.addEventListener('input', draw); r.addEventListener('change', () => S.set('feeling', +r.value));
    },
    cal(el) {
      const k = el.dataset.key, base = el.dataset.from, today = day0(); let mon = null;
      const from = () => base ? un(S.get(base) || iso(addD(today, 14))) : null, low = () => base ? addD(from(), 0) : addD(today, 1);
      const cur = () => { const s = S.get(k); const d = s ? un(s) : addD(base ? from() : today, +el.dataset.add); return d < low() ? addD(low(), base ? 7 : 0) : d; };
      const set = d => { if (d < low()) return; S.set(k, iso(d)); mon = null; draw(); };
      const draw = () => {
        const c = cur(), f = from(), m = mon || new Date(c.getFullYear(), c.getMonth(), 1, 12), n = new Date(m.getFullYear(), m.getMonth() + 1, 0).getDate(), lead = (m.getDay() + 6) % 7, wk = '日一二三四五六'[c.getDay()];
        const sub = base ? `周${wk}，比刚才那天晚 ${gap(f, c)} 天` : `周${wk}，还有 ${gap(today, c)} 天`; let g = '一二三四五六日'.split('').map(x => `<span class="wd">${x}</span>`).join('') + '<span></span>'.repeat(lead);
        for (let i = 1; i <= n; i++) { const d = new Date(m.getFullYear(), m.getMonth(), i, 12), same = x => x && gap(x, d) === 0; g += `<button class="d${same(today) ? ' today' : ''}${f && f < c && d >= addD(f, 0) && d <= c && !(same(f) && same(c)) ? ' span' : ''}${same(f) && !same(c) ? ' a old' : ''}${same(c) ? ' z' : ''}" data-d="${iso(d)}" ${d < low() ? 'disabled' : ''} aria-label="${zhD(d)}"${same(c) ? ' aria-current="date"' : ''}><i>${i}</i></button>`; }
        el.innerHTML = `<div class="hd"><button class="rb" data-n="-1" aria-label="早一天">${ic('mi')}</button><div aria-live="polite"><b>${c.getMonth() + 1} 月 ${c.getDate()} 日</b><span>${sub}</span></div><button class="rb" data-n="1" aria-label="晚一天">${ic('pl')}</button></div><div class="mon"><button data-m="-1" aria-label="上个月">${ic('cl')}</button><span>${m.getFullYear()} 年 ${m.getMonth() + 1} 月</span><button data-m="1" aria-label="下个月">${ic('cr')}</button></div><div class="grid7">${g}</div>`;
      };
      let hold = 0; const stop = () => { clearInterval(hold); clearTimeout(hold); hold = 0; };
      el.addEventListener('click', e => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.d) set(un(b.dataset.d)); else if (b.dataset.m) { const c = mon || cur(); mon = new Date(c.getFullYear(), c.getMonth() + +b.dataset.m, 1, 12); draw(); } else if (b.dataset.n && !e.detail) set(addD(cur(), +b.dataset.n)); });
      el.addEventListener('pointerdown', e => { const b = e.target.closest('[data-n]'); if (!b) return; e.preventDefault(); const go = () => set(addD(cur(), +b.dataset.n)); go(); hold = setTimeout(() => { hold = setInterval(go, 90); }, 420); });
      ['pointerup', 'pointercancel', 'pointerleave'].forEach(t => el.addEventListener(t, stop)); addEventListener('pointerup', stop); el.addEventListener('contextmenu', e => { if (e.target.closest('[data-n]')) e.preventDefault(); });
      S.on(x => { if (x === base || x === '*') draw(); }); draw();
    },
    /* 五次选择：Koffarnus 和 Bickel 2014 的算法 */
    delay5(el) {
      const D = i => FT.delays[i - 1], L = d => 16 + 70 * Math.log(d / .04167) / Math.log(9131.25 / .04167); let i, t, path;
      const human = d => d < 1 ? Math.round(d * 24) + ' 小时' : d < 60 ? Math.round(d) + ' 天' : d < 730 ? Math.round(d / 30.4375) + ' 个月' : Math.round(d / 365.25) + ' 年';
      const calc = p => { let x = FT.start; [...p].forEach((c, n) => { if (n < 4) x += (c === 'D' ? 1 : -1) * FT.steps[n]; }); const last = p[4], a = D(x)[1], b = D(x + (last === 'D' ? 1 : -1)); const ed = b ? Math.sqrt(a * b[1]) : a; return { path: p, ed50: ed, k: 1 / ed }; }; window.delay5calc = calc; window.delay5human = human;
      const start = () => { i = FT.start; t = 0; path = ''; ask(); };
      const ask = () => {
        const [zh, days] = D(i), two = [`<button class="ch" data-c="I"><b>500 欧</b><span>现在就拿</span></button>`, `<button class="ch" data-c="D"><b>1000 欧</b><span>${zh}后拿</span></button>`]; if (Math.random() < .5) two.reverse(); const x = L(days), old = el._x ?? x; el._x = x;
        el.innerHTML = `<div class="dots" aria-label="第 ${t + 1} 次，共 5 次">${[0, 1, 2, 3, 4].map(n => `<i class="${n <= t ? 'on' : ''}"></i>`).join('')}</div><svg class="far" viewBox="0 0 350 92" aria-hidden="true"><path d="M34,46H330" stroke="var(--line)" stroke-width="3" stroke-linecap="round"/><circle cx="34" cy="46" r="13" fill="var(--you)"/><text x="34" y="84" text-anchor="middle">现在</text><g class="mv" style="transform:translateX(${old * 3.5}px)"><circle cy="46" r="20" fill="var(--you)"/><text y="${days > 1500 ? 14 : 14}" text-anchor="middle">${zh}后</text></g></svg><div class="dd swap" style="gap:12px">${two.join('')}</div><button class="btn line" data-step>先跳过</button>`;
        requestAnimationFrame(() => requestAnimationFrame(() => { const m = $('.mv', el); if (m) m.style.transform = `translateX(${x * 3.5}px)`; }));
      };
      const fin = () => { el.innerHTML = `<div class="done"><svg viewBox="0 0 24 24" fill="none" stroke="var(--you)" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9.500"/><path d="M7.800 12.400l3 3 5.600-6"/></svg><p class="h s">记下了。</p><p class="p">第 4 章会告诉你，这五次选择说明了什么。</p></div><button class="btn line" data-again>重新选一次</button>`; };
      el.addEventListener('click', e => { const b = e.target.closest('.ch'); if (e.target.closest('[data-again]')) { el._x = undefined; return start(); } if (!b) return; path += b.dataset.c; buzz(8); if (t < 4) { i += (b.dataset.c === 'D' ? 1 : -1) * FT.steps[t]; t++; ask(); } else { S.set('delay', calc(path)); fin(); } });
      S.on(k => { if (k === '*') start(); }); S.get('delay') ? fin() : start();
    },
    circles(el) {
      const K = el.dataset.key || 'circlesPre', G = [150, 122, 100, 78, 56, 34, 12], hint = $('[data-circ]', el.parentElement);
      const draw = n => { const d = n ? G[n - 1] : 150, a = 175 - d / 2, b = 175 + d / 2, o = n ? 1 : .28; if (!$('.g', el)) el.innerHTML = `<svg viewBox="0 0 350 150" aria-hidden="true"><g class="g" style="transition:opacity .3s"><circle class="ca" cx="175" cy="75" r="62" fill="var(--you)" fill-opacity=".20" stroke="var(--you)" stroke-width="3.500"/><circle class="cb" cx="175" cy="75" r="62" fill="var(--you)" fill-opacity=".20" stroke="var(--you)" stroke-width="3.500" stroke-dasharray="7 6"/></g></svg><div class="lab"><span>现在的你</span><span style="color:var(--you-ink)">五年后的你</span></div><div class="seg7">${G.map((g, i) => `<button role="radio" aria-checked="false" data-n="${i + 1}" aria-label="${i ? i === 6 ? '几乎重合' : `重叠第 ${i} 级` : '完全分开'}"><svg viewBox="0 0 52 34"><circle cx="${26 - g * .083}" cy="17" r="10.500"/><circle cx="${26 + g * .083}" cy="17" r="10.500"/></svg></button>`).join('')}</div>`;
        $('.g', el).style.opacity = o; $('.ca', el).style.transform = `translateX(${a - 175}px)`; $('.cb', el).style.transform = `translateX(${b - 175}px)`; $$('.seg7 button', el).forEach(x => x.setAttribute('aria-checked', +x.dataset.n === n)); if (n && hint) hint.textContent = '记下了。第 5 章会翻开它。'; };
      draw(S.get(K)); el.addEventListener('click', e => { const b = e.target.closest('[data-n]'); if (b) { S.set(K, +b.dataset.n); draw(+b.dataset.n); buzz(6); } });
    },
    fan(el) {
      const C = [['c1', '一个<br>画面', 2], ['c2', '一个<br>日期', 6], ['c3', '一种<br>心情', 6], ['c4', '一把<br>耐心尺', 4], ['c5', '两个<br>圆', 5]], cap = el.nextElementSibling; let on = -1;
      el.innerHTML = C.map(([i, t], n) => `<button class="fc" data-n="${n}" style="--r:${(n - 2) * 5}deg;--y:${(n - 2) ** 2 * 5}px" aria-label="${t.replace('<br>', '')}，锁着">${ic(i)}<b>${t}</b><svg class="lk" viewBox="0 0 24 24" aria-hidden="true"><use href="#lk"/></svg></button>`).join('');
      el.addEventListener('click', e => { const b = e.target.closest('.fc'); if (!b) return; on = on === +b.dataset.n ? -1 : +b.dataset.n; $$('.fc', el).forEach((x, n) => x.classList.toggle('on', n === on)); buzz(6); cap.textContent = on < 0 ? '点一张，看它在哪一章翻开。' : `${C[on][1].replace('<br>', '')}，第 ${C[on][2]} 章翻开。${C[on][2] === 2 ? '就是下一站。' : ''}`; });
    },
    flip(el) {
      const v = S.get('vividness'), b = $('[data-flip]', el.parentElement);
      const draw = () => { const n = S.get('vividness'); el.innerHTML = `<div class="bd"><div class="f">${ic('c1')}<b>一个画面</b></div><div class="b"><p class="sm">那个画面有多清楚</p><p class="n">${n ?? 5}<small> / 7</small></p><p class="sm">${n ? '你在第 0 章打的分' : '这是示例，第 0 章还没做'}</p></div></div>`; }; draw();
      const go = () => { draw(); requestAnimationFrame(() => requestAnimationFrame(() => el.classList.toggle('on'))); S.set('flip1', true); buzz(10); }; b.addEventListener('click', () => { go(); b.textContent = el.classList.contains('on') ? '翻开第一张卡' : '翻回去'; }); el.addEventListener('click', () => b.click());
    },
    /* 选择题：点哪个，哪个下面出一句回应；答错可以接着点 */
    quiz(el) {
      const right = el.dataset.right, id = el.dataset.id, os = $$('.opt', el);
      const show = i => { os.forEach((b, n) => { b.setAttribute('aria-pressed', n === i); b.classList.toggle('ok', n === i && String(i) === right); }); if (id === 'ab') { const a = $('[data-ab]', el.parentElement); if (a) a.hidden = false; } if (String(i) === right) { const n = $('[data-shelved]', el.parentElement); if (n) n.hidden = false; } };
      const done = S.get('quiz', {})[id]; if (done != null && !/^w/.test(id)) show(done);
      el.addEventListener('click', e => { const b = e.target.closest('.opt'); if (!b || e.target.closest('a')) return; const i = +b.dataset.i; show(i); S.quiet('quiz', { ...S.get('quiz', {}), [id]: i }); buzz(String(i) === right ? 12 : 6); });
    },
    warm(el) {
      const qs = $$('[data-q]', el), nx = $('[data-nextq]', el), dots = $$('.dots i', el); let n = 0;
      nx.addEventListener('click', e => { e.stopPropagation(); if (n === qs.length - 1) return window.App.step(1); qs[n].hidden = true; n++; qs[n].hidden = false; dots[n].classList.add('on'); if (n === qs.length - 1) nx.textContent = '开始这一章'; });
    },
    fuse(el) {
      const box = el.closest('.screen'), row = $('[data-fuse]', box), H = 430, sc = 158; let on = false, key = '';
      const draw = () => {
        const [g, p, o] = ['where', 'who', 'what'].map(k => pick(k)), k2 = g[0] + p[0] + o[0]; if (k2 === key) return; key = k2; $$('img,.nm', el).forEach(n => n.remove());
        const vis = { p1: [0, .74], p2: [0, .74], p3: [0, .74], o1: [0, .95], o2: [0, .42], o3: [.05, .30] }, SC = 350 / 7.6;
        const add = (src, l, t, w, h, slot, k, cy = 0, cls = '') => { const m = new Image(); m.src = pic(src); m.alt = ''; m.decoding = 'async'; m.className = cls; m.style.cssText = `left:${l / 3.5}%;top:${t / H * 100}%;width:${w / 3.5}%;`; m.dataset.to = 'none'; m._from = slot ? [slot[0] - (l + w / 2), slot[1] - (t + h / 2) - cy * k, k] : null; if (slot) { const c = m.cloneNode(); c.className = 'echo'; c._from = m._from; el.prepend(c); } el.append(m); return m; };
        add('ghost', 0, sc, 350, 271.7, null, 1, 0, 'ghost');
        add(g[0], 0, sc, 350, 271.7, [175, 92], .315, 4);
        [[p[0], AT.who, [60, 90]], ['you', AT.you, null], [o[0], AT[o[0]], [291, 92]]].forEach(([id, at, slot]) => { const q = place(id, at), w = q.w * 3.5, cx = q.l * 3.5, cy = sc + q.t / 100 * 271.7, vz = vis[id] ? vis[id][1] : .74, off = -(vz - IT[id][1]) * .866 * SC, hgt = { p: 1.42, o1: 1.75, o2: .98, o3: .78 }[id[0] === 'p' ? 'p' : id] || 1.42, m = add(`l-${id}`, cx - w / 2, cy - w / 2, w, w, slot, 84 / (hgt * SC), off, id === 'you' ? 'me' : ''); if (id === 'you') m.style.opacity = 0; });
        [[60, p[1]], [175, g[1]], [291, o[1]]].forEach(([x, t]) => { const n = document.createElement('span'); n.className = 'nm'; n.textContent = t; n.style.cssText = `left:${x / 3.5}%;top:${142 / H * 100}%`; el.append(n); }); lay();
      };
      const lay = () => { const f = el.clientWidth / 350; $$('img', el).forEach(m => { const e = m.classList.contains('echo'); if (e) m.style.opacity = on ? .3 : 0; if (m._from) m.style.transform = on && !e ? 'none' : `translate(${m._from[0] * f}px,${m._from[1] * f}px) scale(${m._from[2]})`; if (m.classList.contains('ghost')) m.style.opacity = on ? 0 : ''; if (m.classList.contains('me')) m.style.opacity = on ? 1 : 0; }); $$('.nm', el).forEach(n => { n.style.opacity = on ? .6 : 1; }); };
      row.addEventListener('click', e => { const b = e.target.closest('[data-a]'); if (!b) return; const no = b.dataset.a === 'no'; $$('button', row).forEach(x => { x.classList.toggle('ghost', x !== b); }); $$('[data-r]', box).forEach(r => { r.hidden = r.dataset.r !== b.dataset.a; }); if (on !== no) { on = no; lay(); if (no) buzz(14); } });
      S.on(k => { if (k === 'pick' || k === '*') { on = false; draw(); lay(); } }); new ResizeObserver(lay).observe(el); draw();
    },
    steps(el) {
      const ps = [...$('.pics', el).children], ls = $$('ol li', el), ds = $$('.dots button', el), nx = $('[data-nx]', el); let n = 0, x0 = null;
      const go = i => { n = (i + ps.length) % ps.length; ps.forEach((p, k) => p.classList.toggle('on', k === n)); ls.forEach((p, k) => p.classList.toggle('on', k === n)); ds.forEach((d, k) => d.setAttribute('aria-current', k === n)); nx.textContent = n === ps.length - 1 ? '再看一遍' : '下一步'; }; go(0);
      nx.addEventListener('click', () => { go(n + 1); buzz(6); }); ds.forEach((d, k) => d.addEventListener('click', () => go(k))); const pc = $('.pics', el); pc.style.touchAction = 'pan-y'; pc.addEventListener('pointerdown', e => { x0 = e.clientX; }); pc.addEventListener('pointerup', e => { const dx = e.clientX - (x0 ?? e.clientX); x0 = null; if (Math.abs(dx) > 40) go(Math.max(0, Math.min(ps.length - 1, n + (dx < 0 ? 1 : -1)))); });
    },
    /* 先猜，再看 */
    guess(el) {
      const r = $('.rng', el), y = $('[data-y]', el), max = +el.dataset.max, k = el.dataset.key, draw = () => { y.style.left = r.value / max * 100 + '%'; $('b', y).textContent = r.value; }; r.value = S.get(k, 45); draw(); r.addEventListener('input', draw); r.addEventListener('change', () => S.set(k, +r.value));
    },
    multi(el) { const s = new Set(S.get('guess3', [])), draw = () => $$('.opt', el).forEach((b, i) => b.setAttribute('aria-pressed', s.has(i))); draw(); el.addEventListener('click', e => { const b = e.target.closest('.opt'); if (!b) return; const i = $$('.opt', el).indexOf(b); s.has(i) ? s.delete(i) : s.add(i); S.set('guess3', [...s]); draw(); buzz(6); }); },
    score(el) {
      const cs = $$('.ck', el), fb = $('[data-fb]', el), draw = () => { const n = cs.filter(c => c.getAttribute('aria-pressed') === 'true').length; $('[data-in]', el).textContent = n; $('[data-out]', el).textContent = cs.length - n; };
      cs.forEach(c => c.addEventListener('click', () => { c.setAttribute('aria-pressed', c.getAttribute('aria-pressed') !== 'true'); c.classList.remove('bad'); draw(); buzz(6); }));
      $('[data-chk]', el).addEventListener('click', () => { const bad = cs.filter(c => (c.getAttribute('aria-pressed') === 'true') !== (c.dataset.r === '1')); cs.forEach(c => c.classList.toggle('bad', bad.includes(c))); fb.hidden = false; fb.replaceChildren(); const add = (b, t) => { const s = document.createElement('b'); s.textContent = b; fb.append(s, t, document.createElement('br')); }; if (bad.length) bad.forEach(c => add(c.textContent + '：', c.dataset.w)); else add('都对上了。', '4 个内部，2 个外部。“我一向不怕上台”是对自己的了解，“答辩一般要四十分钟”是常识，它们都不属于这一次。'); });
    },
    frag(el) {
      const F = [[0, .11, .46, .36, -2, -6, -7], [.33, .43, .14, .12, 7, 11, 9], [.56, .45, .27, .12, 8, 13, -6], [.64, .32, .34, .10, 1, -13, 5], [.60, .66, .20, .11, 9, 9, 12], [.25, .66, .17, .11, -11, -5, -9], [.02, .80, .30, .16, 4, 1, 6]];
      el.style.containerType = 'inline-size'; F.forEach(([x, y, w, h, dx, dy, r]) => { const d = document.createElement('div'); d.className = 'pc'; d.style.cssText = `left:${x * 100}%;top:${y * 100}%;width:${w * 100}%;height:${h * 100}%;background-size:${100 / w}% ${100 / h}%;background-position:${x / (1 - w) * 100}% ${y / (1 - h) * 100}%;--x:${dx}cqw;--y:${dy}cqw;--r:${r}deg`; el.append(d); });
      const sw = $('[data-frag]', el.parentElement), bs = $$('button', sw); bs.forEach((b, i) => b.addEventListener('click', () => { bs.forEach(x => x.setAttribute('aria-pressed', x === b)); el.classList.toggle('apart', i === 1); buzz(8); }));
    },
    car(el) {
      const sc = $('.sc', el), it = [...sc.children], ds = $$('.dots button', el), pv = $('[data-prev]', el), nx = $('[data-nxt]', el); let n = 0;
      const at = () => { const x = sc.scrollLeft, max = sc.scrollWidth - sc.clientWidth; n = x >= max - 4 ? it.length - 1 : it.reduce((b, c, i) => Math.abs(c.offsetLeft - sc.offsetLeft - 20 - x) < Math.abs(it[b].offsetLeft - sc.offsetLeft - 20 - x) ? i : b, 0); ds.forEach((d, i) => d.setAttribute('aria-current', i === n)); pv.disabled = n === 0; nx.disabled = n === it.length - 1; };
      const go = i => { i = Math.max(0, Math.min(it.length - 1, i)); sc.scrollTo({ left: it[i].offsetLeft - sc.offsetLeft - 20, behavior: calm.matches ? 'auto' : 'smooth' }); };
      pv.addEventListener('click', () => go(n - 1)); nx.addEventListener('click', () => go(n + 1)); ds.forEach((d, i) => d.addEventListener('click', () => go(i))); sc.addEventListener('keydown', e => { if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') { e.preventDefault(); e.stopPropagation(); go(n + (e.key === 'ArrowRight' ? 1 : -1)); } }); sc.addEventListener('scroll', at, { passive: true }); new ResizeObserver(at).observe(sc); at();
      el.addEventListener('click', async e => {
        const m = e.target.closest('[data-mine]'), c = e.target.closest('[data-copy]'), card = e.target.closest('.sc > div');
        if (m) { const p = $('[data-layer=mine]', card); p.hidden = !p.hidden; m.textContent = p.hidden ? '看看我的想法' : '收起我的想法'; }
        if (c) { const t = `【想未来 · 第 ${$('#chapter article')?.dataset.no ?? ''} 章】我在想这个问题：\n“${$('[data-idea-q]', card).textContent.replace(/\u2060/g, '')}”\n我的想法是：\n`; let ok = false; try { await navigator.clipboard.writeText(t); ok = true; } catch { ok = false; } if (ok) { c.textContent = '已复制，去聊天里粘贴'; setTimeout(() => { c.textContent = '复制问题，去聊天里说'; }, 2600); } else { const a = document.createElement('textarea'); a.className = 'ta'; a.value = t; a.readOnly = true; a.rows = 6; window.App.sheet('长按选中，再复制', [a]); a.select(); } }
      });
    },
    orig(el) {
      const tg = $('.tg', el), id = el.dataset.id, both = v => { el.classList.toggle('both', v); tg.setAttribute('aria-pressed', v); tg.textContent = v ? '收起中文' : '中文'; }; both(!!S.get('both')); $$('.zh', el).forEach(z => { z.lang = 'zh-CN'; });
      tg.addEventListener('click', () => { const v = !el.classList.contains('both'); S.set('both', v); $$('.original').forEach(o => o._both?.(v)); }); el._both = v => { both(v); if (!v) $$('.on', el).forEach(x => x.classList.remove('on')); };
      const flip = s => { const z = s.nextElementSibling, v = !z.classList.contains('on'); z.classList.toggle('on', v); s.classList.toggle('on', v); }; $$('.s', el).forEach(s => { s.addEventListener('click', e => { if (!e.target.closest('.term')) flip(s); }); s.addEventListener('keydown', e => { if ((e.key === 'Enter' || e.key === ' ') && e.target === s) { e.preventDefault(); flip(s); } }); });
      new IntersectionObserver((es, ob) => es.forEach(x => { if (x.isIntersecting) el._t = setTimeout(() => { const h = S.get('shelf', []); if (!h.includes(id)) S.set('shelf', [...h, id]); ob.disconnect(); }, 1800); else clearTimeout(el._t); }), { threshold: .5 }).observe(el);
    },
    map(el) {
      const sv = $('.jm', el), road = $('.road', sv), walk = $('.walk', sv), dot = $('.dot', sv), st = $$('.st', sv), tx = $$('.jm-t > div', el), len = road.getTotalLength(), NP = 240; let cur = +(st.findIndex(s => s.classList.contains('on'))), raf = 0, tour = 0;
      const at = st.map(s => { const c = $('.o', s), x = +c.getAttribute('cx'), y = +c.getAttribute('cy'); let b = 0, bd = 1e9; for (let i = 0; i < NP; i++) { const p = road.getPointAtLength(len * i / NP), d = (p.x - x) ** 2 + (p.y - y) ** 2; if (d < bd) { bd = d; b = i / NP; } } return b; }); at[0] = 0;
      const show = i => { cur = i; st.forEach((s, k) => s.classList.toggle('on', k === i)); tx.forEach((t, k) => { t.hidden = k !== i; }); };
      const put = f => { const p = road.getPointAtLength(len * (f % 1)); dot.setAttribute('cx', p.x); dot.setAttribute('cy', p.y); dot.setAttribute('opacity', 1); walk.setAttribute('stroke-dasharray', `${f * 100} 100`); };
      const move = (a, b, ms) => new Promise(ok => { cancelAnimationFrame(raf); if (calm.matches) { put(b); return ok(); } const t0 = performance.now(), f = t => { const u = Math.min(1, (t - t0) / ms), e = u < .5 ? 2 * u * u : 1 - (-2 * u + 2) ** 2 / 2; put(a + (b - a) * e); u < 1 ? raf = requestAnimationFrame(f) : ok(); }; raf = requestAnimationFrame(f); });
      const pickSt = i => { tour++; cancelAnimationFrame(raf); show(i); dot.setAttribute('opacity', 0); walk.setAttribute('stroke-dasharray', '0 100'); buzz(6); };
      st.forEach((s, i) => { s.addEventListener('click', () => pickSt(i)); s.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); pickSt(i); } }); });
      const b = $('[data-walk]', el.parentElement); b?.addEventListener('click', async () => { const me = ++tour; for (let i = 0; i <= 6; i++) { if (me !== tour) return; if (i) await move(at[i - 1], i === 6 ? 1 : at[i], 900); else put(0); if (me !== tour) return; show(i % 6); if (i < 6) await new Promise(r => setTimeout(r, 1500)); } });
    },
    talk(el) { const draw = () => window.App?.talk(el); draw(); new IntersectionObserver(es => es.forEach(x => x.isIntersecting && draw())).observe(el); },
    own(el) { const b = $('[data-own-go]', el), chat = $('[data-own]', el.closest('.screen')), k = $('.key', el); b.addEventListener('click', () => { chat.classList.add('marked'); k.hidden = false; b.hidden = true; buzz(8); }); },
    ab() { /* 由 quiz 触发 */ }, take() { /* 场景由 drawScene 画 */ }
  };

  /* 猜之前先盖住答案，旁边总有“直接看答案” */
  const openGate = (root, id, scroll) => {
    const g = $(`[data-gated="${id}"]`, root); if (!g) return; const was = g.hidden; g.hidden = false; g.previousElementSibling?.classList.contains('gate') && g.previousElementSibling.remove(); S.quiet('gates', { ...S.get('gates', {}), [id]: 1 });
    if (id === 'g1') { const v = S.get('guess27', 45), y = $('[data-y]', g), t = $('[data-t]', g), d = v - 27.5; y.style.left = v / 60 * 100 + '%'; $('b', y).textContent = v; $('[data-say]', g).textContent = Math.abs(d) <= 4 ? '你猜得很准。' : d > 0 ? '比你想的更难。' : '没有你想的那么糟，他们还是说得出一些东西。'; if (was) { t.style.left = v / 60 * 100 + '%'; later(() => { t.style.left = '45.9%'; buzz(10); }, 520); } }
    const ax = $('.axis[data-truth]', g), sy = $('[data-say]', g), mine = S.get('guess', {})[id];
    if (ax) { // 猜数：他的点先放好，答案从他猜的地方滑到真正的地方
      const d = ax.dataset, lo = +(d.min || 0), P = v => (v - lo) / (+d.max - lo) * 100 + '%', v = mine ?? +d.def, y = $('[data-y]', ax), t = $('[data-t]', ax), u = d.unit || ''; y.hidden = mine == null; y.style.left = P(v); $('b', y).textContent = v + u;
      if (sy) sy.textContent = mine == null ? '' : Math.abs(v - d.truth) <= +(d.near || 0) ? sy.dataset.near || '你猜得很准。' : v > +d.truth ? sy.dataset.hi : sy.dataset.lo;
      if (was && mine != null) { t.style.left = P(v); later(() => { t.style.left = P(+d.truth); buzz(10); }, 520); }
    }
    const pk = $(`[data-part=pick1][data-gate="${id}"]`, root);
    if (pk) { const right = pk.dataset.right.split(',').map(Number), my = [].concat(mine ?? []); $$('.opt', pk).forEach((b, i) => { b.classList.toggle('ok', right.includes(i)); b.classList.toggle('show', right.includes(i)); }); if (sy) sy.textContent = !my.length ? '' : sy.dataset['o' + my[0]] ? sy.dataset['o' + my[0]] : my.length === right.length && my.every(x => right.includes(x)) ? sy.dataset.ok || '你猜对了。' : (sy.dataset.no || ''); }
    $$('.bar .tr i', g).forEach((b, i) => { if (was && !calm.matches) b.animate([{ transform: 'scaleX(0)' }, { transform: 'none' }], { duration: 620, delay: 120 + i * 90, easing: 'cubic-bezier(.2,.8,.2,1)', fill: 'backwards' }); });
    if (id === 'g2') $$('[data-gate="g2"] .opt', root).forEach((b, i) => { b.classList.toggle('ok', i < 2); b.classList.toggle('show', i < 2); });
    if (scroll) window.App.go(g.closest('.screen').id);
  };
  const gates = root => { $$('[data-gated]', root).forEach(g => { if (S.get('gates', {})[g.dataset.gated]) return openGate(root, g.dataset.gated); const c = document.createElement('div'); c.className = 'gate'; c.innerHTML = '<p class="p">先猜一下，再来看。</p><button class="btn ghost">直接看答案</button>'; $('button', c).onclick = () => openGate(root, g.dataset.gated, true); g.before(c); g.hidden = true; }); $$('[data-open]', root).forEach(b => b.addEventListener('click', () => openGate(root, b.dataset.open, true))); };

  Object.assign(PART, window.PARTB?.({ $, $$, S, FT, calm, buzz, ic, pic, Day: window.Day }));
  S.on(k => { if (k === '*') refresh(); });
  window.Parts = { init(root) { refresh(root); $$('[data-part]', root).forEach(e => { try { PART[e.dataset.part]?.(e); } catch (x) { console.error(e.dataset.part, x); } }); gates(root); }, refresh, ic, $, $$, calm, ev, drawScene };
}
