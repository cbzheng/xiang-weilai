// 网站版的后台脚本：有存好的就用存好的，没有才去网上取。
// 第一次存由页面来做（js/keep.js），能看见进度，断了也能接着存；这里只负责换新版时先整本存好，再换掉旧的。
const BASE = self.registration.scope;
// 存书的箱子：页面（keep.js）和后台脚本（sw.js）用的是同一份，由 build/pwa.mjs 填进去。
// 同一个网址下可能还有别的网站，它们换新版时常把所有缓存一起清掉。所以每个文件存两处：Cache 和 IndexedDB，少了哪一处，就从另一处补。
const V = 'ft-17be4ddc912b', FILES = ["./","ch/ch00.html","ch/ch01.html","ch/ch02.html","ch/ch03.html","ch/ch04.html","ch/ch05.html","ch/ch06.html","ch/ch07.html","ch/ch08.html","ch/ch09.html","ch/ch10.html","ch/ch11.html","ch/ch12.html","ch/ch13.html","ch/ch14.html","ch/ch15.html","ch/ch16.html","ch/ch17.html","ch/find.json","ch/quiz.json","css/site.css","img/beach.webp","img/bench.webp","img/blank.webp","img/c01.webp","img/c03.webp","img/c04.webp","img/c05.webp","img/c06.webp","img/c07.webp","img/c08.webp","img/c09.webp","img/c10.webp","img/c11.webp","img/c12.webp","img/c13.webp","img/c14.webp","img/c15.webp","img/c16.webp","img/c17.webp","img/cabinet.webp","img/cover-ch02.webp","img/dawn-l.webp","img/dawn-p.webp","img/e17.webp","img/ev-paper-0.webp","img/ev-paper-1.webp","img/ev-paper-2.webp","img/ev-paper-3.webp","img/ev-talk-0.webp","img/ev-talk-1.webp","img/ev-talk-2.webp","img/ev-talk-3.webp","img/ev-trip-0.webp","img/ev-trip-1.webp","img/ev-trip-2.webp","img/ev-trip-3.webp","img/g1.webp","img/g10.webp","img/g2.webp","img/g3.webp","img/ghost.webp","img/k13.webp","img/l-o1.webp","img/l-o2.webp","img/l-o3.webp","img/l-p1.webp","img/l-p2.webp","img/l-p3.webp","img/l-you.webp","img/m09.webp","img/m1.webp","img/m2.webp","img/m3.webp","img/m4.webp","img/meet.webp","img/n01a.webp","img/n01b.webp","img/n01c.webp","img/n01d.webp","img/n01e.webp","img/n03a.webp","img/n03b.webp","img/n03c.webp","img/n03d.webp","img/n04a.webp","img/n04b.webp","img/n04c.webp","img/n04d.webp","img/n05a.webp","img/n05b.webp","img/n05c.webp","img/n05d.webp","img/n06a.webp","img/n06b.webp","img/n06c.webp","img/n07a.webp","img/n07b.webp","img/n07c.webp","img/n08a.webp","img/n08b.webp","img/n08c.webp","img/n09a.webp","img/n09b.webp","img/n09c.webp","img/n10a.webp","img/n10b.webp","img/n10c.webp","img/n11a.webp","img/n11b.webp","img/n11c.webp","img/n12a.webp","img/n12b.webp","img/n12c.webp","img/n12d.webp","img/n13a.webp","img/n14a.webp","img/n14c.webp","img/n16a.webp","img/n17a.webp","img/n17b.webp","img/n17c.webp","img/o01.webp","img/o03.webp","img/o04.webp","img/o05.webp","img/o06.webp","img/o07.webp","img/o08.webp","img/o09.webp","img/o1.webp","img/o10.webp","img/o11.webp","img/o12.webp","img/o13.webp","img/o14.webp","img/o15.webp","img/o16.webp","img/o17.webp","img/o2.webp","img/o3.webp","img/og-app-a.webp","img/og-app.webp","img/og-c1.webp","img/og-c2.webp","img/og-c3.webp","img/og-c4.webp","img/og-c5.webp","img/og-fy-c.webp","img/og-fy.webp","img/og-gans.webp","img/og-poon.webp","img/og-tempo-b.webp","img/og-tempo.webp","img/og-vg22.webp","img/og-vr26.webp","img/p1.webp","img/p13.webp","img/p17.webp","img/p2.webp","img/p3.webp","img/s01a.webp","img/s01b.webp","img/s01c.webp","img/s01d.webp","img/s03a.webp","img/s03b.webp","img/s03c.webp","img/s03d.webp","img/s04a.webp","img/s04c.webp","img/s04d.webp","img/s05a.webp","img/s05c.webp","img/s05d.webp","img/s06a.webp","img/s06b.webp","img/s06c.webp","img/s06d.webp","img/s07a.webp","img/s07b.webp","img/s07c.webp","img/s07d.webp","img/s08a.webp","img/s08b.webp","img/s08c.webp","img/s08d.webp","img/s09a.webp","img/s09b.webp","img/s09c.webp","img/s09d.webp","img/s10a.webp","img/s10b.webp","img/s10c.webp","img/s10d.webp","img/s11a.webp","img/s11b.webp","img/s11c.webp","img/s11d.webp","img/s11e.webp","img/s12a.webp","img/s12b.webp","img/s12c.webp","img/s12d.webp","img/s13a.webp","img/s13b.webp","img/s14a.webp","img/s14b.webp","img/s14c.webp","img/s14d.webp","img/s14e.webp","img/s14f.webp","img/s14g.webp","img/s14h.webp","img/s15a.webp","img/s15b.webp","img/s15c.webp","img/s15d.webp","img/s16b.webp","img/s16c.webp","img/s16d.webp","img/vg-fig2.webp","js/app.js","js/data.js","js/parts-b.js","js/parts.js","js/store.js","js/keep.js","manifest.webmanifest","icon-180.png","icon-192.png","icon-512.png"], TYPE = {"html":"text/html; charset=utf-8","css":"text/css; charset=utf-8","js":"text/javascript; charset=utf-8","json":"application/json; charset=utf-8","webp":"image/webp","png":"image/png","webmanifest":"application/manifest+json"};
const at = f => new URL(f, BASE).href, ext = f => f === './' ? 'html' : f.split('.').pop(), wrap = (f, b) => new Response(b, { headers: { 'content-type': TYPE[ext(f)] } });
const safe = async job => { try { return await job(); } catch { return undefined; } }; // 有的窗口不许用第二处，那就只靠第一处
const second = async (mode, job) => {
  const d = await new Promise((ok, no) => { const r = indexedDB.open('ft-book', 1); r.onupgradeneeded = () => r.result.createObjectStore('files'); r.onsuccess = () => ok(r.result); r.onerror = r.onblocked = () => no(r.error); });
  try { return await new Promise((ok, no) => { const t = d.transaction('files', mode), q = job(t.objectStore('files')); t.oncomplete = () => ok(q?.result); t.onabort = t.onerror = () => no(t.error); }); } finally { d.close(); }
};
const toA = async (f, b) => (await caches.open(V)).put(at(f), wrap(f, b)), toB = (f, b) => safe(() => second('readwrite', s => s.put(b, V + ' ' + f))), fromB = f => safe(() => second('readonly', s => s.get(V + ' ' + f)));
const have = async () => { const a = new Set((await (await caches.open(V)).keys()).map(r => r.url)), b = new Set(await safe(() => second('readonly', s => s.getAllKeys())) || []); return { a: new Set(FILES.filter(f => a.has(at(f)))), b: new Set(FILES.filter(f => b.has(V + ' ' + f))) }; };
const full = async () => { const { a, b } = await have(); return FILES.every(f => a.has(f) || b.has(f)); };
// 从网上取一个文件，两处都存。取回来的要真是这本书的：机场和飞机上的登录页也会回答“200”
const take = async f => {
  const r = await fetch(at(f), { cache: 'no-cache' }), t = r.headers.get('content-type') || '', page = ext(f) === 'html'; if (!r.ok || (!page && /html/.test(t))) throw Error(f + ' ' + r.status);
  const b = await r.arrayBuffer(); if (page && !/data-bar=|id="home"/.test(new TextDecoder().decode(b))) throw Error(f + ' 不是这本书的页面');
  await toA(f, b); await toB(f, b);
};
const many = (list, job) => Promise.all(Array.from({ length: 6 }, async () => { while (list.length) await job(list.shift()); }));
const old = async () => (await caches.keys()).filter(k => k.startsWith('ft-') && k !== V);
const find = async f => { const a = await (await caches.open(V)).match(at(f)); if (a) return a; const b = await fromB(f); if (b) { await safe(() => toA(f, b)); return wrap(f, b); } return caches.match(at(f)); };

self.addEventListener('install', e => e.waitUntil((async () => { if ((await old()).length && !await full()) { const { a, b } = await have(); await many(FILES.filter(f => !a.has(f) && !b.has(f)), take); } await self.skipWaiting(); })()));

self.addEventListener('activate', e => e.waitUntil((async () => {
  if (await full()) {
    await Promise.all((await old()).map(k => caches.delete(k)));
    await safe(() => second('readwrite', s => { const q = s.openKeyCursor(); q.onsuccess = () => { const c = q.result; if (!c) return; if (!String(c.key).startsWith(V + ' ')) s.delete(c.key); c.continue(); }; }));
  }
  await self.clients.claim();
})()));

self.addEventListener('fetch', e => {
  const q = e.request, u = new URL(q.url); if (q.method !== 'GET' || !u.href.startsWith(BASE)) return;
  e.respondWith((async () => {
    const f = decodeURI((u.origin + u.pathname).slice(BASE.length)) || './', hit = await find(f); if (hit) return hit;
    if (q.mode === 'navigate') { const home = await find('./'); if (home) return home; } // 整本只有一个页面
    return fetch(q);
  })());
});
