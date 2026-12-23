// 档案：只存在这台设备上（localStorage，键名 ft-reader-v1）。存不了就安静地只留在内存里。
window.Store = (() => {
  const KEY = 'ft-reader-v1', subs = []; let P = {};
  try { P = JSON.parse(localStorage.getItem(KEY)) || {}; } catch { P = {}; }
  const keep = () => { try { localStorage.setItem(KEY, JSON.stringify(P)); } catch { /* 存不了也能读 */ } };
  return {
    get: (k, d) => P[k] ?? d,
    set(k, v) { P[k] = v; (P.at ??= {})[k] = new Date().toISOString(); keep(); subs.forEach(f => f(k, v)); },
    quiet(k, v) { P[k] = v; keep(); },
    clear() { P = {}; keep(); subs.forEach(f => f('*')); },
    on: f => subs.push(f)
  };
})();
