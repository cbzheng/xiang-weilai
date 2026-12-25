"""TabICL on the bench: a pretrained network that is shown example lives next to the person's own and forecasts from them.

    python -m lives.run_icl <T> [outcomes,comma] [examples] [bags] [near|any] [name]

It is not fitted here. For each outcome, and for the people of each survey separately, it is shown `examples` earlier pairs
(origin -> outcome) of open people, all known by year T, and this is done `bags` times with other examples; the answers are averaged.

  which inputs     a quick boosted-tree look at pairs like the ones asked about ranks them; inputs that the asked people
                   answer in another range, or far more or less often, than the examples are left out (inputs, covered)
  which examples   known lately, about people of like age and over a like length of time, the same survey first (closeness)
  what it is fed   answers beyond what the examples cover are pulled back to the edge of it (dress)

Model: TabICL v2, Soda team at Inria, BSD-3 licence. Weights are read from disk, never downloaded. Its forward pass is written
out in C at the end of this file, about five times faster than the package on one processor; it is compiled once with gcc.
Checked against the package's 32 bits on real rows: forecasts differ by less than 1% of the outcome's spread. The column part must
stay in 32 bits: with 16-bit weights some forecasts were ruined, though random numbers showed nothing. Where the C cannot be
compiled or run the package itself does the work, slower.
"""
from __future__ import annotations
import ctypes
import hashlib
import os
import subprocess
import sys
import time
import warnings
import numpy as np
from . import bench

WEIGHTS = os.environ.get("ICL_WEIGHTS", "/home/user/lifework/weights")
BUILD = os.environ.get("ICL_BUILD", "/home/user/lifework/build/icl")
FILES = {k: f"{WEIGHTS}/tabicl-{'classifier' if k == 'chance' else 'regressor'}-v2-20260212.ckpt" for k in ("chance", "amount")}
AT = np.round(bench.LEVELS * 1000).astype(int) - 1              # where the 11 levels sit among the network's 999 quantiles
# The bags take turns with these: how fast old pairs fade (years), how strictly the length of time must match, how many inputs.
WAYS = [dict(half=12., gap=.5, inputs=24), dict(half=20., gap=.5, inputs=24)]
SHOWN, BAGS = 3000, 2                                           # examples per bag, and bags
FULL = bench.OUTCOMES + ["firstwed", "work20"]                  # the rest is only for the page and gets one bag


# ---- which examples

def closeness(B, tr, T, te, late, half=12., gap=.5, other=.35, years=3.):
    """How much each earlier pair can say about the people asked: known lately, like age, like length of time, same survey."""
    a, b = np.percentile(B.age[te], [1, 99])
    g, h = np.percentile(B.gap[te], [25, 75])
    w = .5 ** ((T - B.yb[tr]) / half) * np.exp(-np.maximum(np.maximum(a - B.age[tr], B.age[tr] - b), 0) / years)
    w = w * np.exp(-np.maximum(np.maximum(g - B.gap[tr], B.gap[tr] - h) - .25, 0) / gap)
    return w * np.where(B.late[tr] == late, 1., other)


def draw(r, w, n):
    return r.choice(len(w), min(n, int((w > 1e-9 * w.max()).sum())), replace=False, p=w / w.sum())


# ---- which inputs

def inputs(B, T, tr, te, late, ks, rows=20000, rounds=50, least=1000):
    """{outcome: input numbers, best first} for these people: one binned table of pairs close to them, a short look per outcome."""
    import lightgbm as lgb
    w = closeness(B, tr, T, te, late, gap=2.)
    j = np.sort(draw(np.random.default_rng(0), w, rows))
    X = B.X(tr[j])
    q = dict(max_bin=63, verbosity=-1, num_threads=1)
    D = lgb.Dataset(X, np.zeros(len(j)), params=q, free_raw_data=False).construct()
    must = [B.names.index(c) for c in ("age", "woman", "gap", "late") if c in B.names]
    out = {}
    for k in ks:
        y = B.Y[k][tr[j]].astype(float)
        i = np.where(~np.isnan(y))[0]
        if len(i) < least or np.ptp(y[i]) == 0:
            continue
        d = D.subset(i).construct()
        d.set_label(y[i])
        gain = np.zeros(X.shape[1])
        for s in (0, 1):
            m = lgb.train(dict(q, objective="binary" if B.kinds[k] == "chance" else "regression", learning_rate=.15, num_leaves=16, min_data_in_leaf=60,
                               feature_fraction=.12, bagging_fraction=.6, bagging_freq=1, seed=s), d, rounds)
            g = m.feature_importance("gain")
            gain += g / max(g.sum(), 1e-9)
        out[k] = np.array(must + [c for c in np.argsort(-gain) if gain[c] > 0 and c not in must])
    return out


def covered(names, C, Q):
    """Which inputs the asked people (Q) answer in the same range as the examples (C) do. An input may be rarer among the examples,
    as long as half of them have it (else a forecast of mood could go without today's mood), but not rarer among the asked."""
    if len(Q) < 100:                                            # too few to compare: every input the examples know
        return np.array([n != "seen" and np.isfinite(C[:, j]).sum() >= 100 for j, n in enumerate(names)])
    ok = np.zeros(len(names), bool)
    for j, name in enumerate(names):
        a, b = C[:, j], Q[:, j]
        if name in ("age", "woman", "late"):
            ok[j] = np.ptp(a) > 0
            continue
        ga, gb = np.isnan(a).mean(), np.isnan(b).mean()
        a, b = np.sort(a[~np.isnan(a)]), np.sort(b[~np.isnan(b)])
        if name == "seen" or gb - ga > .3 or ga > max(gb + .3, .5) or len(a) < 100 or len(b) < 30:       # seen: only counts interviews
            continue
        g = np.unique(np.r_[a, b])
        apart = np.abs(np.searchsorted(a, g, "right") / len(a) - np.searchsorted(b, g, "right") / len(b)).max()
        lo, hi = a[int(.01 * len(a))], a[int(.99 * len(a)) - 1]
        ok[j] = apart < (.75 if name == "gap" else .5) and ((b < lo) | (b > hi)).mean() < .2
    return ok


def dress(C, Q):
    """The package's own preparation (means for gaps in the data, unit spread, far values pulled in), after both tables are
    held within what the middle 98% of the examples cover: beyond that the network loses its footing."""
    C, Q = C.astype(np.float64), Q.astype(np.float64)
    lo, hi = np.nanquantile(C, .01, axis=0), np.nanquantile(C, .99, axis=0)
    C, Q = np.clip(C, lo, hi), np.clip(Q, lo, hi)
    m = np.nan_to_num(np.nanmean(C, 0))
    C, Q = np.where(np.isnan(C), m, C), np.where(np.isnan(Q), m, Q)
    keep = C.std(0) > 1e-9
    C, Q = C[:, keep], Q[:, keep]
    m, s = C.mean(0), C.std(0) + 1e-6
    C, Q = (C - m) / s, (Q - m) / s
    s = np.maximum(C.std(0, ddof=1), 1e-6)
    D = np.where(np.abs(C) > 4 * s, np.nan, C)
    m, s = np.nanmean(D, 0), np.maximum(np.nanstd(D, 0, ddof=1), 1e-6)
    pull = lambda A: np.minimum(np.log1p(np.abs(A)) + m + 4 * s, np.maximum(m - 4 * s - np.log1p(np.abs(A)), A))
    return pull(C).astype(np.float32), pull(Q).astype(np.float32)


# ---- the network

NETS = {}


def net(kind):
    if kind not in NETS:
        lib = engine()
        NETS[kind] = Package(FILES[kind]) if lib is None else Fast(lib, FILES[kind])
    return NETS[kind]


def engine():
    """The compiled forward pass, or None where the processor or the compiler is missing."""
    try:
        flags = open("/proc/cpuinfo").read().split("flags", 1)[1].split("\n", 1)[0].split()
        if not {"amx_bf16", "amx_tile", "avx512_bf16", "avx512bw", "avx512dq", "avx512vl"} <= set(flags):
            return None
        so = f"{BUILD}/{hashlib.sha256(SOURCE.encode()).hexdigest()[:16]}.so"
        if not os.path.exists(so):
            os.makedirs(BUILD, exist_ok=True)
            tmp = f"{so}.{os.getpid()}"
            subprocess.run(["gcc", "-O3", "-march=native", "-mprefer-vector-width=512", "-ffast-math", "-shared", "-fPIC", "-x", "c", "-", "-o", tmp, "-lm"], input=SOURCE.encode(), check=True, capture_output=True)
            os.replace(tmp, so)
        lib = ctypes.CDLL(so)
        lib.icl_new.restype = ctypes.c_void_p
        return lib
    except (OSError, IndexError, subprocess.CalledProcessError) as e:
        print("TabICL: the fast version is not available here, using the package:", e, flush=True)
        return None


def _at(a):
    return a.ctypes.data_as(ctypes.c_void_p)


class Fast:
    """The forward pass in C. net(X, y): rows of X beyond len(y) are asked about; one row of raw outputs for each."""
    def __init__(self, lib, file):
        self.file = file
        w, self.reg, self.out = flat(file)
        self.lib, self.h = lib, ctypes.c_void_p(lib.icl_new(_at(w), ctypes.c_long(len(w)), int(self.reg), self.out))
        assert self.h.value, "the weights do not have the expected shape"

    def __call__(self, X, y):
        X, y = np.ascontiguousarray(X, np.float32), np.ascontiguousarray(y, np.float32)
        out = np.empty((len(X) - len(y), self.out), np.float32)
        self.lib.icl_run(self.h, _at(X), X.shape[0], X.shape[1], _at(y), len(y), _at(out))
        return out if np.isfinite(out).all() else Package(self.file)(X, y)      # not seen so far; the package decides then


class Package:
    """The same through the package, in 32 bits."""
    def __init__(self, file):
        import torch
        from tabicl import InferenceConfig
        from tabicl._model.tabicl import TabICL
        torch.set_num_threads(1)
        ck = torch.load(file, map_location="cpu", weights_only=True)
        self.torch, self.net, self.how = torch, TabICL(**ck["config"]), InferenceConfig()
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.how.update_from_dict({k: dict(use_amp=False, use_fa3=False) for k in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})

    def __call__(self, X, y):
        t = self.torch
        with t.no_grad():
            return self.net(t.from_numpy(np.asarray(X, np.float32))[None], t.from_numpy(np.asarray(y, np.float32))[None], inference_config=self.how)[0].numpy()


def flat(file):
    """All weights as one list, in the order the C code reads them."""
    import torch
    ck = torch.load(file, map_location="cpu", weights_only=True)
    c, sd = ck["config"], ck["state_dict"]
    g = lambda n, like=None: sd[n].numpy().ravel() if n in sd else np.zeros(sd[like].numel(), np.float32)
    wb = lambda n: [g(n + ".weight"), g(n + ".bias", n + ".weight")]

    def block(p, sharp):
        W, b = sd[p + "attn.in_proj_weight"].numpy(), sd[p + "attn.in_proj_bias"].numpy()
        d = W.shape[1]
        return [*wb(p + "norm1"), W[:d].ravel(), b[:d], W[d:].ravel(), b[d:], *wb(p + "attn.out_proj"), *wb(p + "norm2"), *wb(p + "linear1"), *wb(p + "linear2"),
                *(sum([wb(p + f"attn.ssmax_layer.{m}.{i}") for m in ("base_mlp", "query_mlp") for i in (0, 2)], []) if sharp else [])]
    o = wb("col_embedder.in_linear") + wb("col_embedder.y_encoder")
    for i in range(3):
        p = f"col_embedder.tf_col.blocks.{i}."
        o += [g(p + "ind_vectors")] + block(p + "multihead_attn1.", True) + block(p + "multihead_attn2.", False)
    for i in range(3):
        o += block(f"row_interactor.tf_row.blocks.{i}.", False)
    o += [g("row_interactor.cls_tokens")] + wb("row_interactor.out_ln") + [g("row_interactor.tf_row.rope.freqs")]
    for i in range(12):
        o += block(f"icl_predictor.tf_icl.blocks.{i}.", True)
    o += wb("icl_predictor.y_encoder") + wb("icl_predictor.ln") + wb("icl_predictor.decoder.0") + wb("icl_predictor.decoder.2")
    reg = c["max_classes"] == 0
    return np.concatenate(o).astype(np.float32), reg, c["num_quantiles"] if reg else c["max_classes"]


# ---- forecasts

def ask(kind, C, y, Q, r, flip=False):
    """One bag: (rows x 1) chances, or (rows x 12) the mean and the 11 quantiles."""
    C, Q = dress(C, Q)
    o = r.permutation(C.shape[1])                               # the network reads inputs in order, so every bag gets its own
    X = np.r_[C[:, o], Q[:, o]]
    if kind == "chance":                                        # yes and no change names in every other bag
        z = net(kind)(X, 1 - y if flip else y)
        return 1 / (1 + np.exp(np.clip((z[:, :1] - z[:, 1:2]) * (-1 if flip else 1), -30, 30)))
    m, s = y.mean(), y.std() + 1e-9
    z = np.sort(net(kind)(X, (y - m) / s), 1) * s + m
    return np.c_[z.mean(1), z[:, AT]]


def forecast(B, T, tr, te, k, n=SHOWN, bags=BAGS, how="near", threads=1, cols=None, seed=0):
    """Forecast of one outcome for every row of te, which may mix rounds and lengths of time. cols: {survey: input numbers, best
    first}, or one list for both; worked out here where missing. It runs on one processor whatever `threads` says."""
    warnings.filterwarnings("ignore")
    kind, y = B.kinds[k], B.Y[k][tr].astype(float)
    known = ~np.isnan(y)
    mean, quant = np.full(len(te), np.nan), np.full((len(te), 11), np.nan)
    for late in np.unique(B.late[te]):
        s = np.where(B.late[te] == late)[0]
        rank = cols.get(late) if isinstance(cols, dict) else cols
        if rank is None:                                        # rarely asked among people like these: look at every pair that has it
            rank = inputs(B, T, tr[known], te[s], late, [k], least=300).get(k)
        if rank is None:
            rank = np.array([B.names.index(c) for c in ("age", "woman", "gap", "late", k, k + "_last", k + "_mean") if c in B.names])
        got = []
        for b in range(bags):
            way, r = WAYS[b % len(WAYS)], np.random.default_rng([seed, T, b])
            w = (closeness(B, tr, T, te[s], late, way["half"], way["gap"]) if how == "near" else B.five[tr].astype(float)) * known
            if (w > 1e-9 * w.max()).sum() < 300:
                w = known.astype(float)
            i, pool = draw(r, w, n), rank[:3 * way["inputs"]]
            C, Q = B.X(tr[i], pool), B.X(te[s], pool)
            c = np.where(covered([B.names[j] for j in pool], C, Q))[0][:way["inputs"]]
            if len(c) == 0 or np.ptp(y[i]) == 0:                # nothing to go by, or the same answer from everybody
                got.append(np.repeat([[y[i].mean()]] if kind == "chance" else [np.r_[y[i].mean(), np.quantile(y[i], bench.LEVELS)]], len(s), 0))
                continue
            got.append(ask(kind, C[:, c], y[i], Q[:, c], r, flip=b % 2 == 1))
        z = np.mean(got, 0)
        mean[s] = z[:, 0]
        if kind == "amount":
            quant[s] = np.sort(z[:, 1:], 1)
    return mean, quant


def everything(B, T, tr, te, n=SHOWN, bags=BAGS, threads=1, only=None, say=None):
    """Every outcome with enough pairs known by T: {outcome: mean}, {outcome: rows x 11 quantiles}."""
    ks = [k for k in B.kinds if (only is None or k in only) and np.isfinite(B.Y[k][tr]).sum() > 1000]
    look = {late: inputs(B, T, tr, te[B.late[te] == late], late, ks) for late in np.unique(B.late[te])}
    M, Q = {}, {}
    for k in ks:
        t = time.process_time()
        M[k], q = forecast(B, T, tr, te, k, n, bags if k in FULL else 1, cols={late: v.get(k) for late, v in look.items()})
        if B.kinds[k] == "amount":
            Q[k] = q
        if say:
            say(k, T, M[k], f"{time.process_time() - t:.0f}s")
    return M, Q


# ---- the forward pass
SOURCE = r"""
/* TabICL v2's forward pass for one processor with AVX-512 and AMX. The arithmetic is the package's. Column scores spread over
   hundreds of units and decide which examples count, so the column part runs in 32 bits; the other products take 16-bit
   weights and inputs and add up in 32 bits. Weights arrive as one list of floats in a fixed order. */
#include <immintrin.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/syscall.h>
#include <unistd.h>
typedef uint16_t b16;
typedef __m512 V;
#define UP(x, m) (((x) + (m) - 1) / (m) * (m))
#define MIN(a, b) ((a) < (b) ? (a) : (b))
#define MAX(a, b) ((a) > (b) ? (a) : (b))
#define ALIGNED __attribute__((aligned(64)))
#define load _mm512_loadu_ps
#define store _mm512_storeu_ps
#define set1 _mm512_set1_ps
#define fma _mm512_fmadd_ps
/* widths: inputs 128 = 8 heads of 16, people 512 = 8 heads of 64; 128 inducing points; 4 summary tokens */
enum { E = 128, HD = 16, D = 512, DH = 64, IND = 128, NC = 4, RUN = 1024, CH = 256 };

static void *room(size_t n) { void *p = 0; n = UP(n, 64) + 4096; if (posix_memalign(&p, 64, n)) abort(); return memset(p, 0, n); }

/* ---- sixteen numbers at a time */
static inline V exp_(V x) {
    V t = _mm512_mul_ps(x, set1(1.44269504f)), n = _mm512_roundscale_ps(t, 8), f = _mm512_sub_ps(t, n), p = set1(1.33935e-3f);
    p = fma(p, f, set1(9.61844e-3f)); p = fma(p, f, set1(5.55033e-2f)); p = fma(p, f, set1(2.402265e-1f)); p = fma(p, f, set1(6.931472e-1f));
    return _mm512_scalef_ps(fma(p, f, set1(1.f)), n);
}
static inline V two_(V t) {                                     /* 2^t within 1e-4 */
    V f = _mm512_reduce_ps(t, 9), p = fma(set1(7.802357697e-2f), f, set1(2.260663096e-1f));
    return _mm512_scalef_ps(fma(fma(p, f, set1(6.958350443e-1f)), f, set1(9.999249374e-1f)), t);
}
static inline V inv_(V x) { V r = _mm512_rcp14_ps(x); return _mm512_mul_ps(r, _mm512_fnmadd_ps(x, r, set1(2.f))); }
static inline V gelu_(V x) {
    V t = inv_(fma(_mm512_abs_ps(x), set1(0.3275911f * 0.70710678f), set1(1.f))), p = set1(1.061405429f);
    p = fma(p, t, set1(-1.453152027f)); p = fma(p, t, set1(1.421413741f)); p = fma(p, t, set1(-0.284496736f)); p = fma(p, t, set1(0.254829592f));
    V tail = _mm512_mul_ps(_mm512_mul_ps(p, t), _mm512_mul_ps(set1(.5f), exp_(_mm512_mul_ps(_mm512_mul_ps(x, x), set1(-.5f)))));
    return _mm512_mask_blend_ps(_mm512_cmp_ps_mask(x, _mm512_setzero_ps(), _CMP_LT_OQ), _mm512_fnmadd_ps(x, tail, x), _mm512_mul_ps(x, tail));
}
static inline V tanh1_(V x) {                                   /* 1 + tanh x */
    return _mm512_fnmadd_ps(set1(2.f), inv_(_mm512_add_ps(exp_(_mm512_min_ps(_mm512_add_ps(x, x), set1(60.f))), set1(1.f))), set1(2.f));
}
static inline void put32(b16 *o, V lo, V hi) { _mm512_storeu_si512(o, (__m512i)_mm512_cvtne2ps_pbh(hi, lo)); }
static void to16(const float *x, int n, b16 *o) { for (int i = 0; i < n; i += 32) put32(o + i, load(x + i), load(x + i + 16)); }
static void curve(float *x, long n) { for (long i = 0; i < n; i += 16) store(x + i, gelu_(load(x + i))); }

/* ---- products in 16 bits on the tile unit: tiles 0-3 results, 4-5 left, 6-7 right */
static int shaped = 0;
static void tiles(void) {
    if (shaped) return;
    struct __attribute__((packed)) { uint8_t palette, start, zero[14]; uint16_t colsb[16]; uint8_t rows[16]; } c;
    memset(&c, 0, sizeof c); c.palette = 1; for (int i = 0; i < 8; i++) c.rows[i] = 16, c.colsb[i] = 64;
    _tile_loadconfig(&c); shaped = 1;
}
/* C[M][N] = A[M][K] B; M, N multiples of 16, K of 32; B in blocks of 16 columns with pairs of rows side by side */
static void mul(int M, int N, int K, const b16 *A, long lda, const b16 *B, float *C, long ldc) {
    long bs = K * 16L, as = lda * 2, cs = ldc * 4; tiles();
    for (int n = 0; n < N; n += 32) for (int m = 0; m < M; m += 32) {
        const b16 *B0 = B + n / 16 * bs, *B1 = B0 + bs, *A0 = A + m * lda, *A1 = A0 + 16 * lda; float *C0 = C + m * ldc + n, *C2 = C0 + 16 * ldc;
        int n2 = n + 16 < N, m2 = m + 16 < M;
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int k = 0; k < K; k += 32) {
            _tile_loadd(4, A0 + k, as); _tile_loadd(6, B0 + k * 16L, 64); _tile_dpbf16ps(0, 4, 6);
            if (n2) { _tile_loadd(7, B1 + k * 16L, 64); _tile_dpbf16ps(1, 4, 7); }
            if (m2) { _tile_loadd(5, A1 + k, as); _tile_dpbf16ps(2, 5, 6); if (n2) _tile_dpbf16ps(3, 5, 7); }
        }
        _tile_stored(0, C0, cs); if (n2) _tile_stored(1, C0 + 16, cs);
        if (m2) { _tile_stored(2, C2, cs); if (n2) _tile_stored(3, C2 + 16, cs); }
    }
}
/* ---- products in 32 bits: W in runs of 64 columns, each K x 64 */
static inline __attribute__((always_inline)) void mulf_(const int R, int K, const float *A, long lda, const float *W, float *C, long ldc) {
    V c[6][4]; for (int r = 0; r < R; r++) for (int j = 0; j < 4; j++) c[r][j] = _mm512_setzero_ps();
    for (int k = 0; k < K; k++) {
        const float *w = W + k * 64; V w0 = load(w), w1 = load(w + 16), w2 = load(w + 32), w3 = load(w + 48);
        for (int r = 0; r < R; r++) { V a = set1(A[r * lda + k]); c[r][0] = fma(a, w0, c[r][0]); c[r][1] = fma(a, w1, c[r][1]); c[r][2] = fma(a, w2, c[r][2]); c[r][3] = fma(a, w3, c[r][3]); }
    }
    for (int r = 0; r < R; r++) for (int j = 0; j < 4; j++) store(C + r * ldc + j * 16, c[r][j]);
}
static void mulf(int M, int N, int K, const float *A, long lda, const float *W, float *C, long ldc) {
    for (int n = 0; n < N; n += 64) for (int m = 0; m < M; m += 6) {
        const float *a = A + m * lda, *w = W + (long)n * K; float *c = C + m * ldc + n;
        switch (MIN(6, M - m)) {
            case 6: mulf_(6, K, a, lda, w, c, ldc); break; case 5: mulf_(5, K, a, lda, w, c, ldc); break; case 4: mulf_(4, K, a, lda, w, c, ldc); break;
            case 3: mulf_(3, K, a, lda, w, c, ldc); break; case 2: mulf_(2, K, a, lda, w, c, ldc); break; default: mulf_(1, K, a, lda, w, c, ldc);
        }
    }
}

/* ---- weights */
typedef struct { int K, N; b16 *w; float *b; } Lin;             /* 16 bits */
typedef struct { int K, N; float *w, *b; } Fine;                /* 32 bits */
typedef struct { int d, hd, sharp, fine; float *n1w, *n1b, *n2w, *n2b, *w0, *b0, *w2, *b2, *base; Lin q, kv, o, f1, f2, m1, m2; Fine Q, X, O, F1, F2, M1, M2; } Blk;
typedef struct { int reg, out; float *in, *inb, *yc, *ycb, *cls, *rw, *rb, *freq, *yi, *yib, *lw, *lb, *ind[3]; Blk c1[3], c2[3], row[3], icl[12]; Lin d0, d2; } Net;
static const float *cur;
static float *take(long n) { float *p = memcpy(room(n * 4), cur, n * 4); cur += n; return p; }
static b16 half(float x) { b16 v[16]; __m256bh r = _mm512_cvtneps_pbh(set1(x)); memcpy(v, &r, 32); return v[0]; }
static Lin lin(int K, int N) {                                  /* they come N x K, then N biases */
    Lin l = {K, N, room(UP(N, 16) * 2L * K), 0};
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) l.w[n / 16 * 16L * K + k / 2 * 32 + n % 16 * 2 + k % 2] = half(cur[(long)n * K + k]);
    cur += (long)N * K; l.b = take(N); return l;
}
static Fine fine(int K, int N) {
    Fine l = {K, N, room(4L * K * N), 0};
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) l.w[N < 64 ? (long)k * N + n : n / 64 * 64L * K + k * 64 + n % 64] = cur[(long)n * K + k];
    cur += (long)N * K; l.b = take(N); return l;
}
static Blk blk(int d, int sharp, int exact) {
    Blk b; memset(&b, 0, sizeof b); b.d = d; b.hd = d / 8; b.sharp = sharp; b.fine = exact;
    b.n1w = take(d); b.n1b = take(d);
    if (exact) b.Q = fine(d, d), b.X = fine(d, 2 * d), b.O = fine(d, d); else b.q = lin(d, d), b.kv = lin(d, 2 * d), b.o = lin(d, d);
    b.n2w = take(d); b.n2b = take(d);
    if (exact) b.F1 = fine(d, 2 * d), b.F2 = fine(2 * d, d); else b.f1 = lin(d, 2 * d), b.f2 = lin(2 * d, d);
    if (sharp) {
        b.w0 = take(64); b.b0 = take(64); b.w2 = take(64 * d); b.b2 = take(d); b.base = room(d * 4);
        if (exact) b.M1 = fine(b.hd, 64), b.M2 = fine(64, b.hd); else b.m1 = lin(b.hd, 64), b.m2 = lin(64, b.hd);
    }
    return b;
}
void *icl_new(const float *w, long size, int reg, int out) {
    if (syscall(SYS_arch_prctl, 0x1023, 18)) return 0;          /* leave to use the tile unit */
    Net *s = room(sizeof(Net)); cur = w; s->reg = reg; s->out = out; int y = reg ? 1 : 10;
    s->in = room(E * 12); for (int e = 0; e < E; e++) for (int u = 0; u < 3; u++) s->in[u * E + e] = cur[e * 3 + u];
    cur += E * 3; s->inb = take(E); s->yc = take(E * y); s->ycb = take(E);
    for (int i = 0; i < 3; i++) s->ind[i] = take(IND * E), s->c1[i] = blk(E, 1, 1), s->c2[i] = blk(E, 0, 1);
    for (int i = 0; i < 3; i++) s->row[i] = blk(E, 0, 0);
    s->cls = take(NC * E); s->rw = take(E); s->rb = take(E); s->freq = take(8);
    for (int i = 0; i < 12; i++) s->icl[i] = blk(D, 1, 0);
    s->yi = take(D * y); s->yib = take(D); s->lw = take(D); s->lb = take(D); s->d0 = lin(D, 1024); s->d2 = lin(1024, out);
    return cur - w == size ? s : 0;
}

/* ---- pieces of a layer. Rows of a 16-bit product need room up to the next 16 */
static void norm(const float *x, int d, const float *w, const float *b, float *o) {
    V s = _mm512_setzero_ps(), q = s;
    for (int i = 0; i < d; i += 16) s = _mm512_add_ps(s, load(x + i));
    V m = set1(_mm512_reduce_add_ps(s) / d);
    for (int i = 0; i < d; i += 16) { V u = _mm512_sub_ps(load(x + i), m); q = fma(u, u, q); }
    V r = set1(1.f / sqrtf(_mm512_reduce_add_ps(q) / d + 1e-5f));
    for (int i = 0; i < d; i += 16) store(o + i, fma(_mm512_mul_ps(_mm512_sub_ps(load(x + i), m), r), load(w + i), load(b + i)));
}
static void norms(const float *x, long lx, int M, int d, const float *w, const float *b, b16 *o) { float t[D] ALIGNED; for (int i = 0; i < M; i++) { norm(x + i * lx, d, w, b, t); to16(t, d, o + (long)i * d); } }
static void normf(const float *x, long lx, int M, int d, const float *w, const float *b, float *o) { for (int i = 0; i < M; i++) norm(x + i * lx, d, w, b, o + (long)i * d); }
static void addto(float *x, long lx, const float *o, long lo, int M, int d) { for (int i = 0; i < M; i++) for (int j = 0; j < d; j += 16) store(x + i * lx + j, _mm512_add_ps(load(x + i * lx + j), load(o + i * lo + j))); }
static void go(const Lin *l, int M, const b16 *x, long lx, float *o, long lo) { mul(UP(M, 16), UP(l->N, 16), l->K, x, lx, l->w, o, lo); for (int i = 0; i < M; i++) addto(o + i * lo, 0, l->b, 0, 1, l->N); }
static void gof(const Fine *l, int M, const float *x, long lx, float *o, long lo) { mulf(M, l->N, l->K, x, lx, l->w, o, lo); for (int i = 0; i < M; i++) addto(o + i * lo, 0, l->b, 0, 1, l->N); }

static inline void flip16(__m512i *r) {                         /* 16 x 16 numbers of 32 bits, turned over */
    __m512i u[16];
    for (int i = 0; i < 16; i += 2) u[i] = _mm512_unpacklo_epi32(r[i], r[i + 1]), u[i + 1] = _mm512_unpackhi_epi32(r[i], r[i + 1]);
    for (int i = 0; i < 16; i += 4) r[i] = _mm512_unpacklo_epi64(u[i], u[i + 2]), r[i + 1] = _mm512_unpackhi_epi64(u[i], u[i + 2]), r[i + 2] = _mm512_unpacklo_epi64(u[i + 1], u[i + 3]), r[i + 3] = _mm512_unpackhi_epi64(u[i + 1], u[i + 3]);
    for (int i = 0; i < 4; i++) for (int j = 0; j < 16; j += 8) u[i + j] = _mm512_shuffle_i32x4(r[i + j], r[i + j + 4], 0x88), u[i + j + 4] = _mm512_shuffle_i32x4(r[i + j], r[i + j + 4], 0xdd);
    for (int i = 0; i < 8; i++) r[i] = _mm512_shuffle_i32x4(u[i], u[i + 8], 0x88), r[i + 8] = _mm512_shuffle_i32x4(u[i], u[i + 8], 0xdd);
}
/* heads of 16: keys in blocks of 16 (one row per dimension), values as they are, filled up with zeros */
static void packf(const float *k, const float *v, long l, int T, float *kt, float *vp) {
    for (int t = 0; t < T; t += 16) {
        __m512i r[16]; for (int i = 0; i < 16; i++) r[i] = t + i < T ? _mm512_loadu_si512(k + (t + i) * l) : _mm512_setzero_si512();
        flip16(r); for (int i = 0; i < 16; i++) _mm512_store_si512(kt + t * 16L + i * 16, r[i]), _mm512_store_ps(vp + (t + i) * 16L, t + i < T ? load(v + (t + i) * l) : _mm512_setzero_ps());
    }
}
/* heads of 64, in runs of RUN rows: keys in blocks of 16, pairs of dimensions together; values with pairs of rows together, filled up to 32 */
static void pack(const b16 *k, const b16 *v, long l, int T, b16 *kt, b16 *vp) {
    const __m512i ix = _mm512_set_epi16(31, 15, 30, 14, 29, 13, 28, 12, 27, 11, 26, 10, 25, 9, 24, 8, 23, 7, 22, 6, 21, 5, 20, 4, 19, 3, 18, 2, 17, 1, 16, 0);
    for (int a = 0; a < T; a += RUN, k += RUN * l, v += RUN * l, kt += RUN * DH, vp += RUN * DH) {
        int m = MIN(RUN, T - a), P = UP(m, 32);
        for (int t = 0; t < m; t += 16) for (int p = 0; p < 32; p += 16) {
            __m512i r[16]; for (int i = 0; i < 16; i++) r[i] = t + i < m ? _mm512_loadu_si512(k + (t + i) * l + 2 * p) : _mm512_setzero_si512();
            flip16(r); for (int i = 0; i < 16; i++) _mm512_store_si512(kt + t * DH + (p + i) * 32, r[i]);
        }
        for (int c = 0; c < DH; c += 16) for (int t = 0; t < P; t += 2) {
            __m256i x = t < m ? _mm256_loadu_si256((void *)(v + t * l + c)) : _mm256_setzero_si256(), y = t + 1 < m ? _mm256_loadu_si256((void *)(v + (t + 1) * l + c)) : _mm256_setzero_si256();
            _mm512_store_si512(vp + (long)c * P + t * 16, _mm512_permutexvar_epi16(ix, _mm512_inserti64x4(_mm512_castsi256_si512(x), y, 1)));
        }
    }
}

/* ---- attention. Queries come scaled so that weights are powers of two. Each query measures scores from the best key met so
   far; when a far better one turns up, what was summed is taken down first, so nothing overflows. */
static inline __mmask16 first(int left) { return left >= 16 ? 0xffff : left <= 0 ? 0 : (1u << left) - 1; }
static void attend16(int Tq, const float *q, long lq, int Tk, const float *kt, const float *vp, float *o, long lo) {
    static float S[256] ALIGNED; static V ref[CH + 16], sum[CH + 16], acc[CH + 16]; const V far = set1(40.f), zero = _mm512_setzero_ps();
    for (int t = 0; t < Tk; t += RUN) for (int a = 0; a < Tq; a += 16) for (int g = t; g < MIN(Tk, t + RUN); g += 16) {
        const float *k = kt + g * 16L, *v = vp + g * 16L; __mmask16 on = first(Tk - g);
        for (int h = 0; h < 16; h += 8) {                       /* scores, 8 queries x 16 keys at a time */
            V s[8]; const float *p = q + (a + h) * lq; for (int i = 0; i < 8; i++) s[i] = zero;
#pragma GCC unroll 16
            for (int d = 0; d < 16; d++) { V x = load(k + d * 16);
#pragma GCC unroll 8
                for (int i = 0; i < 8; i++) s[i] = fma(x, set1(p[i * lq + d]), s[i]); }
            for (int i = 0; i < 8; i++) _mm512_store_ps(S + (h + i) * 16, s[i]);
        }
        for (int r = a; r < MIN(Tq, a + 16); r++) {
            float *p = S + (r - a) * 16; if (!g) ref[r] = set1(_mm512_mask_reduce_max_ps(on, load(p))), sum[r] = acc[r] = zero;
            V x = _mm512_maskz_sub_ps(on, load(p), ref[r]);
            if (__builtin_expect(_mm512_cmp_ps_mask(x, far, _CMP_GT_OQ), 0)) {
                float up = ceilf(_mm512_reduce_max_ps(x)); ref[r] = _mm512_add_ps(ref[r], set1(up)); sum[r] = _mm512_scalef_ps(sum[r], set1(-up)); acc[r] = _mm512_scalef_ps(acc[r], set1(-up));
                x = _mm512_maskz_sub_ps(on, load(p), ref[r]);
            }
            x = _mm512_maskz_mov_ps(on, two_(x)); sum[r] = _mm512_add_ps(sum[r], x); _mm512_store_ps(p, x);
        }
        for (int h = 0; h < 16; h += 8) {
            V s[8]; for (int i = 0; i < 8; i++) s[i] = acc[a + h + i];
#pragma GCC unroll 16
            for (int j = 0; j < 16; j++) { V x = load(v + j * 16);
#pragma GCC unroll 8
                for (int i = 0; i < 8; i++) s[i] = fma(x, set1(S[(h + i) * 16 + j]), s[i]); }
            for (int i = 0; i < 8; i++) acc[a + h + i] = s[i];
        }
    }
    for (int r = 0; r < Tq; r++) store(o + r * lo, _mm512_div_ps(acc[r], set1(_mm512_reduce_add_ps(sum[r]))));
}
static void attend64(int Tq, const b16 *q, long lq, int Tk, const b16 *kt, const b16 *vp, float *o, long lo) {
    static float S[2][256] ALIGNED, O[16 * DH] ALIGNED; static b16 W[16 * RUN] ALIGNED; static V ref[CH + 16], sum[CH + 16]; const V far = set1(40.f); tiles();
    for (int t = 0; t < Tk; t += RUN) for (int a = 0; a < Tq; a += 16) {
        int m = MIN(RUN, Tk - t), P = UP(m, 32), M = MIN(16, Tq - a); const b16 *K = kt + (long)t * DH, *U = vp + (long)t * DH;
        _tile_loadd(2, q + a * lq, lq * 2); _tile_loadd(3, q + a * lq + 32, lq * 2);
        for (int g = 0; g < P; g += 32) {
            const b16 *K0 = K + (long)g * DH, *K1 = K0 + 1024; __mmask16 k0 = first(m - g), k1 = first(m - g - 16);
            _tile_zero(0); _tile_zero(1);
            _tile_loadd(4, K0, 64); _tile_dpbf16ps(0, 2, 4); _tile_loadd(5, K1, 64); _tile_dpbf16ps(1, 2, 5);
            _tile_loadd(6, K0 + 512, 64); _tile_dpbf16ps(0, 3, 6); _tile_loadd(7, K1 + 512, 64); _tile_dpbf16ps(1, 3, 7);
            _tile_stored(0, S[0], 64); _tile_stored(1, S[1], 64);
            for (int r = 0; r < M; r++) {
                const float *s0 = S[0] + r * 16, *s1 = S[1] + r * 16; b16 *w = W + g * 16 + r * 32; V *rf = ref + a + r, *sm = sum + a + r; float *out = o + (a + r) * lo;
                if (!t && !g) *rf = set1(MAX(_mm512_mask_reduce_max_ps(k0, load(s0)), k1 ? _mm512_mask_reduce_max_ps(k1, load(s1)) : -1e30f)), *sm = _mm512_setzero_ps();
                V x = _mm512_maskz_sub_ps(k0, load(s0), *rf), y = _mm512_maskz_sub_ps(k1, load(s1), *rf);
                if (__builtin_expect(_mm512_cmp_ps_mask(_mm512_max_ps(x, y), far, _CMP_GT_OQ), 0)) {
                    float up = ceilf(MAX(_mm512_reduce_max_ps(x), _mm512_reduce_max_ps(y))); V dn = set1(-up); *rf = _mm512_add_ps(*rf, set1(up)); *sm = _mm512_scalef_ps(*sm, dn);
                    for (int z = 0; z < g; z += 32) for (int e = 0; e < 32; e += 16) {
                        void *c = W + z * 16 + r * 32 + e;
                        _mm256_store_si256(c, (__m256i)_mm512_cvtneps_pbh(_mm512_scalef_ps(_mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_load_si256(c)), 16)), dn)));
                    }
                    if (t) for (int i = 0; i < DH; i += 16) store(out + i, _mm512_scalef_ps(load(out + i), dn));
                    x = _mm512_maskz_sub_ps(k0, load(s0), *rf); y = _mm512_maskz_sub_ps(k1, load(s1), *rf);
                }
                x = _mm512_maskz_mov_ps(k0, two_(x)); y = _mm512_maskz_mov_ps(k1, two_(y)); *sm = _mm512_add_ps(*sm, _mm512_add_ps(x, y)); put32(w, x, y);
            }
        }
        _tile_zero(0); _tile_zero(1); _tile_zero(2); _tile_zero(3);
        for (int g = 0; g < P; g += 32) {
            const b16 *v = U + g * 16; long z = P * 16L;
            _tile_loadd(4, W + g * 16, 64); _tile_loadd(5, v, 64); _tile_dpbf16ps(0, 4, 5); _tile_loadd(6, v + z, 64); _tile_dpbf16ps(1, 4, 6);
            _tile_loadd(5, v + 2 * z, 64); _tile_dpbf16ps(2, 4, 5); _tile_loadd(6, v + 3 * z, 64); _tile_dpbf16ps(3, 4, 6);
        }
        _tile_stored(0, O, 256); _tile_stored(1, O + 16, 256); _tile_stored(2, O + 32, 256); _tile_stored(3, O + 48, 256);
        for (int r = 0; r < M; r++) {
            float *out = o + (a + r) * lo; V z = set1(t + RUN >= Tk ? 1.f / _mm512_reduce_add_ps(sum[a + r]) : 1.f);
            for (int i = 0; i < DH; i += 16) { V u = load(O + r * DH + i); store(out + i, _mm512_mul_ps(t ? _mm512_add_ps(u, load(out + i)) : u, z)); }
        }
    }
}

/* ---- layers */
typedef struct { float *f, *g, *kf, *vf; b16 *a, *b, *k, *v, *kt, *vp; } Work;
static void keys(const Blk *b, const float *x, long lx, int n, Work *w) {     /* keys and values of n rows, packed per head */
    int d = b->d, wide = 2 * d + 16; long z = (long)UP(n, 32) * b->hd;        /* row lengths off the powers of two: rows would fight for the same cache lines */
    if (b->fine) {
        float *kv = (float *)w->k;
        for (int i = 0; i < n; i += CH) { int m = MIN(CH, n - i); normf(x + i * lx, lx, m, d, b->n1w, b->n1b, w->g); gof(&b->X, m, w->g, d, kv + i * 2L * d, 2 * d); }
        for (int h = 0; h < 8; h++) packf(kv + h * HD, kv + d + h * HD, 2 * d, n, w->kf + h * z, w->vf + h * z);
        return;
    }
    for (int i = 0; i < n; i += CH) {
        int m = MIN(CH, n - i); norms(x + i * lx, lx, m, d, b->n1w, b->n1b, w->a); go(&b->kv, m, w->a, d, w->f, wide);
        for (int r = 0; r < m; r++) to16(w->f + (long)r * wide, d, w->k + (long)(i + r) * d), to16(w->f + (long)r * wide + d, d, w->v + (long)(i + r) * d);
    }
    for (int h = 0; h < 8; h++) pack(w->k + h * DH, w->v + h * DH, d, n, w->kt + h * z, w->vp + h * z);
}
static void bases(Blk *b, int n) {                              /* how sharply to look, given n examples */
    float h[64], l = logf(MAX(n, 1));
    for (int i = 0; i < 64; i++) { float x = b->w0[i] * l + b->b0[i]; h[i] = .5f * x * (1 + erff(x * .70710678f)); }
    for (int j = 0; j < b->d; j++) { float s = b->b2[j]; for (int i = 0; i < 64; i++) s += b->w2[j * 64 + i] * h[i]; b->base[j] = s; }
}
static void queriesf(const Blk *b, const float *x, long lx, int m, float *xn, float *q) {
    int d = b->d; normf(x, lx, m, d, b->n1w, b->n1b, xn); gof(&b->Q, m, xn, d, q, d);
    for (int r = 0; r < m; r++) {
        float *a = q + (long)r * d;
        if (b->sharp) for (int h = 0; h < 8; h++) {             /* and given the query itself */
            float t[64] ALIGNED, u[16] ALIGNED;
            for (int e = 0; e < 64; e++) { float z = b->M1.b[e]; for (int p = 0; p < 16; p++) z += a[h * 16 + p] * b->M1.w[p * 64 + e]; t[e] = z; }
            curve(t, 64); for (int e = 0; e < 16; e++) { float z = b->M2.b[e]; for (int p = 0; p < 64; p++) z += t[p] * b->M2.w[p * 16 + e]; u[e] = z; }
            store(a + h * 16, _mm512_mul_ps(_mm512_mul_ps(load(a + h * 16), load(b->base + h * 16)), tanh1_(load(u))));
        }
        for (int j = 0; j < d; j++) a[j] *= 1.44269504f / 4;
    }
}
static void queries(const Blk *b, const b16 *xn, int m, Work *w, b16 *q) {
    float *f = w->f, *g = w->g, *t = g + CH * 8L * 64; const V c = set1(1.44269504f / 8); go(&b->q, m, xn, D, f, D); to16(f, m * D, w->b);
    for (int i = 0; i < m * 8; i += CH) { int r = MIN(CH, m * 8 - i); go(&b->m1, r, w->b + i * 64L, 64, t, 64); curve(t, r * 64L); to16(t, r * 64, w->a); go(&b->m2, r, w->a, 64, g + i * 64L, 64); }
    for (long i = 0; i < (long)m * D; i += 16) store(f + i, _mm512_mul_ps(_mm512_mul_ps(load(f + i), load(b->base + i % D)), _mm512_mul_ps(c, tanh1_(load(g + i)))));
    to16(f, m * D, q);
}
static void feed(const Blk *b, float *x, long lx, int m, Work *w) {
    int d = b->d, wide = 2 * d + 16;
    if (b->fine) { normf(x, lx, m, d, b->n2w, b->n2b, w->g); gof(&b->F1, m, w->g, d, w->f, 2 * d); curve(w->f, m * 2L * d); gof(&b->F2, m, w->f, 2 * d, w->g, d); addto(x, lx, w->g, d, m, d); return; }
    norms(x, lx, m, d, b->n2w, b->n2b, w->a); go(&b->f1, m, w->a, d, w->f, wide);
    for (int r = 0; r < m; r++) curve(w->f + (long)r * wide, 2 * d), to16(w->f + (long)r * wide, 2 * d, w->a + r * 2L * d);
    go(&b->f2, m, w->a, 2 * d, w->f, d + 16); addto(x, lx, w->f, d + 16, m, d);
}
static void look(const Blk *b, float *x, long lx, int T, int n, Work *w, const float *ready) {    /* rows x look at the n packed keys and change in place */
    int d = b->d, wide = d + 16; long z = (long)UP(n, 32) * b->hd;
    for (int i = 0; i < T; i += CH) {
        int m = MIN(CH, T - i); float *y = x + i * lx;
        if (b->fine) {
            const float *q = ready ? ready + (long)i * d : w->f; if (!ready) queriesf(b, y, lx, m, w->g, w->f);
            for (int h = 0; h < 8; h++) attend16(m, q + h * HD, d, n, w->kf + h * z, w->vf + h * z, w->g + h * HD, d);
            gof(&b->O, m, w->g, d, w->f, d); addto(y, lx, w->f, d, m, d);
        } else {
            b16 *q = w->b + CH * D; norms(y, lx, m, d, b->n1w, b->n1b, w->a + CH * 1024); queries(b, w->a + CH * 1024, m, w, q);
            for (int h = 0; h < 8; h++) attend64(m, q + h * DH, d, n, w->kt + h * z, w->vp + h * z, w->g + h * DH, wide);
            for (int r = 0; r < m; r++) to16(w->g + (long)r * wide, d, w->a + (long)r * d);
            go(&b->o, m, w->a, d, w->f, wide); addto(y, lx, w->f, wide, m, d);
        }
        feed(b, y, lx, m, w);
    }
}
static inline void turn(float *x, const float *c, const float *s) { V a = load(x); store(x, fma(a, load(c), _mm512_mul_ps(_mm512_shuffle_f32x4(a, a, 0x4e), load(s)))); }    /* place of an input within the row */

/* X: T rows of F standardised inputs, the first n rows are the examples, y their answers; out: (T - n) x out numbers */
void icl_run(void *net, const float *X, int T, int F, const float *y, int n, float *out) {
    Net *s = net; unsigned old = _mm_getcsr(); _mm_setcsr(old | 0x8040); shaped = 0;
    int L = F + NC, few = MAX(CH / L, 1); long big = UP(n, RUN) + 64, f = (CH + 32) * 2048L + CH * 8 * 64 + 4096;
    Work w = {room(f * 4), room((f + CH * 8 * 64) * 4), room(big * E * 4), room(big * E * 4), room(f * 2), room(f * 2), room(big * D * 2), room(big * D * 2), room(big * D * 2), room(big * D * 2)};
    float *x = room((T + 32L) * E * 4), *hid = room((IND + 32) * E * 4), *all = room(((long)T * L + 64) * E * 4), *R = room((T + 32L) * D * 4), *qi[3];
    for (int l = 0; l < 3; l++) bases(&s->c1[l], n), qi[l] = room((IND + 32) * E * 4), queriesf(&s->c1[l], s->ind[l], E, IND, w.g, qi[l]);
    for (int j = 0; j < F; j++) {                               /* what each input says about the answers, one input at a time */
        for (int i = 0; i < T; i++) {
            const float *r = X + (long)i * F; float *o = x + (long)i * E; V a = set1(r[(j + 1) % F]), b = set1(r[(j + 2) % F]), c = set1(r[(j + 4) % F]);
            for (int e = 0; e < E; e += 16) store(o + e, fma(a, load(s->in + e), fma(b, load(s->in + E + e), fma(c, load(s->in + 2 * E + e), load(s->inb + e)))));
            if (i < n) for (int e = 0; e < E; e++) o[e] += s->ycb[e] + (s->reg ? s->yc[e] * y[i] : s->yc[e * 10 + (int)y[i]]);
        }
        for (int l = 0; l < 3; l++) {
            keys(&s->c1[l], x, E, n, &w); memcpy(hid, s->ind[l], IND * E * 4); look(&s->c1[l], hid, E, IND, n, &w, qi[l]);
            keys(&s->c2[l], hid, E, IND, &w); look(&s->c2[l], x, E, T, IND, &w, 0);
        }
        for (int i = 0; i < T; i++) memcpy(all + ((long)i * L + NC + j) * E, x + (long)i * E, E * 4);
    }
    float *cs = room(L * 64), *sn = room(L * 64), *kt = room((L + 64) * E * 4), *vp = room((L + 64) * E * 4), *kv = room((few * L + 64L) * E * 8), *o = room((few * L + 64L) * E * 4);
    for (int p = 0; p < L; p++) for (int i = 0; i < 8; i++) { float a = p * s->freq[i]; cs[p * 16 + i] = cs[p * 16 + 8 + i] = cosf(a); sn[p * 16 + i] = -sinf(a); sn[p * 16 + 8 + i] = sinf(a); }
    for (int i = 0; i < T; i += few) {                          /* each person's inputs together, a few people at a time */
        int m = MIN(few, T - i), M = m * L; float *e = all + (long)i * L * E;
        for (int r = 0; r < m; r++) memcpy(e + (long)r * L * E, s->cls, NC * E * 4);
        for (int l = 0; l < 3; l++) {
            const Blk *b = &s->row[l]; int Q = l == 2 ? NC : L;
            norms(e, E, M, E, b->n1w, b->n1b, w.a); go(&b->q, M, w.a, E, w.f, E); go(&b->kv, M, w.a, E, kv, 2 * E);
            for (int r = 0; r < M; r++) for (int h = 0; h < E; h += 16) {
                float *a = w.f + (long)r * E + h; turn(a, cs + r % L * 16, sn + r % L * 16); turn(kv + r * 2L * E + h, cs + r % L * 16, sn + r % L * 16); store(a, _mm512_mul_ps(load(a), set1(1.44269504f / 4)));
            }
            for (int r = 0; r < m; r++) for (int h = 0; h < 8; h++) {
                const float *k = kv + (long)r * L * 2 * E + h * HD; packf(k, k + E, 2 * E, L, kt, vp);
                attend16(Q, w.f + (long)r * L * E + h * HD, E, L, kt, vp, o + (long)r * Q * E + h * HD, E);
            }
            if (l == 2) for (int r = 0; r < m; r++) memmove(e + (long)r * NC * E, e + (long)r * L * E, NC * E * 4);
            M = m * Q; to16(o, M * E, w.a); go(&b->o, M, w.a, E, w.f, E); addto(e, E, w.f, E, M, E);
            for (int a = 0; a < M; a += CH) feed(b, e + (long)a * E, E, MIN(CH, M - a), &w);
        }
        normf(e, E, m * NC, E, s->rw, s->rb, R + (long)i * D);
    }
    for (int i = 0; i < n; i++) for (int j = 0; j < D; j++) R[(long)i * D + j] += s->yib[j] + (s->reg ? s->yi[j] * y[i] : s->yi[j * 10 + (int)y[i]]);
    for (int l = 0; l < 12; l++) {                              /* the people asked about look at the examples */
        Blk *b = &s->icl[l]; int from = l == 11 ? n : 0; bases(b, n); keys(b, R, D, n, &w); look(b, R + (long)from * D, D, T - from, n, &w, 0);
    }
    for (int i = n, P = UP(s->out, 16); i < T; i += CH) {
        int m = MIN(CH, T - i); norms(R + (long)i * D, D, m, D, s->lw, s->lb, w.a); go(&s->d0, m, w.a, D, w.f, 1024); curve(w.f, m * 1024L); to16(w.f, m * 1024, w.a); go(&s->d2, m, w.a, 1024, w.g, P);
        for (int r = 0; r < m; r++) memcpy(out + (long)(i - n + r) * s->out, w.g + (long)r * P, s->out * 4);
    }
    void *p[] = {w.f, w.g, w.kf, w.vf, w.a, w.b, w.k, w.v, w.kt, w.vp, x, hid, all, R, qi[0], qi[1], qi[2], cs, sn, kt, vp, kv, o};
    for (unsigned i = 0; i < sizeof p / sizeof *p; i++) free(p[i]);
    _tile_release(); _mm_setcsr(old);
}
"""


if __name__ == "__main__":
    a = sys.argv[1:] + [""] * 6
    B, T, t0 = bench.load(), int(a[0]), time.process_time()
    tr, te = B.rows(T)

    def say(k, T, m, took):                                     # the error on the panel, for the reader of the log only
        y = B.Y[k][te]
        print(k, T, round(float(np.nanmean((m - y) ** 2)), 5) if np.isfinite(y).any() else "no outcome", took, flush=True)
    if (a[4] or "near") == "near":
        M, Q = everything(B, T, tr, te, int(a[2] or SHOWN), int(a[3] or BAGS), only=a[1].split(",") if a[1] else None, say=say)
    else:
        M, Q = {}, {}
        for k in a[1].split(",") if a[1] else list(B.kinds):
            M[k], q = forecast(B, T, tr, te, k, int(a[2] or SHOWN), int(a[3] or BAGS), a[4])
            if B.kinds[k] == "amount":
                Q[k] = q
    bench.save(a[5] or "icl", T, B, te, M, Q)
    print("icl", T, "fit rows", len(tr), "panel rows", len(te), f"{time.process_time() - t0:.0f}s of processor time", flush=True)
