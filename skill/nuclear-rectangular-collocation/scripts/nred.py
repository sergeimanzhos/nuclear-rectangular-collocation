"""Reducing the number of triton basis functions (Malfliet–Tjon V), 20 Nov 2026.
Basis: correlated exponentials with an EXPLICIT term list (za, zb, zc, l), optionally times a common pair-correlation factor
F = f(r12) f(r13) f(r23):   phi = F * sum_P exp(-za r_c1 - zb r_c2 - zc r_12) P_l(cos theta_c)   (as slater3.SlaterL0).
Collocation columns (row-weighted B and A = (T + V) B) of every function are computed ONCE on the training points (M), the
optimization points (NOPT = 10 000) and the validation points (3000); any subset is then solved by one QR + eigenproblem.
Criterion: sigma of triopt (|psi|^2-weighted std of E_L on the optimization set) + triopt penalties; the reference energy is
used only in the printed summaries.
Tasks:
  prune  <start> <M>        backward elimination from a final product set (start = 7x4l1 | 7x5l1 | 7x5l3)
  select <tag> <NMAX> <f>   SVM-style stochastic selection of individual functions (f = none | j<rh> | c<b>)
  fscan  <NMAX>             short selections with several pair factors, to choose f
Output: ../nred_out/<task tag>/log.jsonl (every step), summary.json (checkpoints with validation metrics)."""
import os, sys, json, time, numpy as np, scipy.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triopt as T, rc3, run as runmod, jastrow, slater3 as s3
EREF = -8.25273
OUTROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'nred_out')
CHECK = (10, 15, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 150, 180, 200, 250, 300)

# ---------------- basis with explicit terms and optional pair factor ----------------
class PairJ:
    """f = two-body solution healed to 1 beyond ~rh (jastrow.make_f); built lazily so the object pickles."""
    def __init__(s, rh): s.rh = rh; s._f = None
    def __getstate__(s): return {'rh': s.rh, '_f': None}
    def __call__(s, r):
        if s._f is None: s._f = jastrow.make_f(s.rh)
        return s._f(r)
def make_pair(code):
    if code in (None, 'none'): return None
    if code[0] == 'j': return PairJ(float(code[1:]))
    if code[0] == 'c': return jastrow.Cusp(float(code[1:]))
    raise ValueError(code)
class CET:
    def __init__(s, terms, f=None):
        t = np.asarray(terms, float).reshape(-1, 4); s.za, s.zb, s.zc, s.l = t[:, 0], t[:, 1], t[:, 2], t[:, 3].astype(int)
        s.N = len(t); s.f = f
    def __call__(s, r):
        out = 0
        for c, e1, e2 in s3.PERM3:
            r1, r2, r3 = r[:, s3.PAIRIDX[(c, e1)]], r[:, s3.PAIRIDX[(c, e2)]], r[:, s3.PAIRIDX[(e1, e2)]]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            out = out + np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
        if s.f is not None: out = out * np.prod(s.f(r), axis=1)[:, None]
        return out

# ---------------- point sets and column evaluation (process pool over point chunks) ----------------
SETS = {}
def pset(name, M=None):
    k = (name, M)
    if k not in SETS:
        if name == 'train': SETS[k] = T.train(M)
        elif name == 'opt': SETS[k] = T.optset()
        else: SETS[k] = runmod.pts('mtv', 10_000_000, 3000, **runmod.VAL)
    return SETS[k]
def _rows(terms, fcode, X, r, V): return rc3.rows(CET(terms, make_pair(fcode)), X, r, V)
def cols(terms, fcode, X, r, V):
    """(B, A) for the given terms on all points; chunks of points in worker processes."""
    n = len(X); k = max(1, min(2 * T.NPROC, n // 100)); cu = np.linspace(0, n, k + 1).astype(int)
    if T.NPROC <= 0: return _rows(terms, fcode, X, r, V)
    fs = [T.pool().submit(_rows, terms, fcode, X[a:b], r[a:b], V[a:b]) for a, b in zip(cu[:-1], cu[1:])]
    parts = [f.result() for f in fs]
    return np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts])

class Cache:
    """Columns of a growing list of functions on the training and optimization sets."""
    def __init__(s, M, fcode):
        s.M, s.f = M, fcode; s.Xt, s.rt, s.Vt = pset('train', M); s.Xo, s.ro, s.Vo = pset('opt')
        s.terms = np.zeros((0, 4)); s.Bt = np.zeros((M, 0)); s.At = s.Bt.copy(); n = len(s.Xo); s.Bo = np.zeros((n, 0)); s.Ao = s.Bo.copy()
    def add(s, terms):
        terms = np.asarray(terms, float).reshape(-1, 4); i0 = len(s.terms)
        Bt, At = cols(terms, s.f, s.Xt, s.rt, s.Vt); Bo, Ao = cols(terms, s.f, s.Xo, s.ro, s.Vo)
        s.terms = np.vstack([s.terms, terms]); s.Bt = np.hstack([s.Bt, Bt]); s.At = np.hstack([s.At, At])
        s.Bo = np.hstack([s.Bo, Bo]); s.Ao = np.hstack([s.Ao, Ao]); return list(range(i0, len(s.terms)))
    def keep(s, order):
        order = list(order); s.terms, s.Bt, s.At, s.Bo, s.Ao = s.terms[order], s.Bt[:, order], s.At[:, order], s.Bo[:, order], s.Ao[:, order]

def solve(Bt, At, Bo, Ao, Xo, Vo):
    Q, R = sla.qr(Bt, mode='economic', check_finite=False); K = Q.T @ At
    E, C, nk, _ = rc3.solve_qr(R, K, 4, -9.0, 1e-11); c = C[:, 0]
    sig = T.crit(Bo @ c, Ao @ c, E[0].real, Xo, Vo)
    return E, nk, sig, T.objective(E, sig)
def evalS(cache, S):
    S = list(S); return solve(cache.Bt[:, S], cache.At[:, S], cache.Bo[:, S], cache.Ao[:, S], cache.Xo, cache.Vo)

# ---- parallel subset solves: the cache is written to .npy files and memory-mapped by the workers ----
_MM = {}
def _load(pfx):
    if pfx not in _MM:
        _MM.clear(); _MM[pfx] = [np.load(f'{pfx}_{k}.npy', mmap_mode='r') for k in ('Bt', 'At', 'Bo', 'Ao', 'Xo', 'Vo')]
    return _MM[pfx]
def _try(pfx, base, trials):
    """trials: list of (key, remove_index or None, add_index or None); returns (key, obj, sig, E0, E1, im, nk)."""
    Bt, At, Bo, Ao, Xo, Vo = _load(pfx); out = []
    for key, rm, ad in trials:
        S = [k for k in base if k != rm] + ([ad] if ad is not None else [])
        try:
            E, nk, sig, obj = solve(np.asarray(Bt[:, S]), np.asarray(At[:, S]), np.asarray(Bo[:, S]), np.asarray(Ao[:, S]), np.asarray(Xo), np.asarray(Vo))
            out.append((key, float(obj), float(sig), float(E[0].real), float(E[1].real), float(abs(E[0].imag)), int(nk)))
        except Exception as e:
            out.append((key, 1e9, 1e9, 0.0, 0.0, 0.0, 0))
    return out
_OLD = []
def dump(cache, pfx):
    for k in ('Bt', 'At', 'Bo', 'Ao'): np.save(f'{pfx}_{k}.npy', getattr(cache, k))
    np.save(f'{pfx}_Xo.npy', cache.Xo); np.save(f'{pfx}_Vo.npy', cache.Vo)
    _OLD.append(pfx)
    for old in list(_OLD[:-2]):                                      # files still mapped by a worker cannot be deleted on Windows
        ok = True
        for k in ('Bt', 'At', 'Bo', 'Ao', 'Xo', 'Vo'):
            try:
                if os.path.exists(f'{old}_{k}.npy'): os.remove(f'{old}_{k}.npy')
            except OSError: ok = False
        if ok: _OLD.remove(old)
def ptry(pfx, base, trials):
    if T.NPROC <= 0: return _try(pfx, base, trials)
    k = max(1, min(2 * T.NPROC, len(trials))); parts = [trials[i::k] for i in range(k)]
    fs = [T.pool().submit(_try, pfx, base, p) for p in parts if p]
    return [x for f in fs for x in f.result()]

# ---------------- validation of a final subset (fresh columns at M and 2M) ----------------
def validate(terms, fcode, M):
    bas = CET(terms, make_pair(fcode)); Xv, rv, Vv = pset('val'); out = {}
    for m in (M, 2 * M):
        X, r, V = pset('train', m); R, K = T.tsqr_r(bas, X, r, V); E, C, nk, _ = rc3.solve_qr(R, K, 4, -9.0, 1e-11)
        Bc, Ac = T.prows_r(bas, Xv, rv, Vv, C[:, 0]); sig = T.crit(Bc, Ac, E[0].real, Xv, Vv)
        out[m] = dict(E0=float(E[0].real), dE_keV=round((float(E[0].real) - EREF) * 1000, 2), kept=int(nk), sigma_val=round(sig, 4),
                      E1=float(E[1].real), im=float(abs(E[0].imag)))
    return out

# ---------------- final product sets (optimized exponents, triopt_var/final.json) ----------------
def product_terms(start):
    F = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'triopt_var', 'final.json')))
    lab = {'7x4l1': '7x4 l<=1', '7x5l1': '7x5 l<=1', '7x5l3': '7x5 l<=1'}[start]
    d = [x for x in F['table2'] if x['label'] == lab][0]; z, e = list(d['zeta']), list(d['eta'])
    lmax = 1
    if start == '7x5l3':
        d = [x for x in F['lscan'] if x['lmax'] == 3][0]; z, e, lmax = list(d['zeta']), list(d['eta']), 3
    e = e if 0.0 in e else [0.0] + e
    return [(a, b, c, l) for i, a in enumerate(sorted(z)) for b in sorted(z)[i:] for c in sorted(e) for l in range(lmax + 1)]

class Out:
    def __init__(s, tag):
        s.dir = os.path.join(OUTROOT, tag); os.makedirs(s.dir, exist_ok=True)
        s.log = open(os.path.join(s.dir, 'log.jsonl'), 'a'); s.sumf = os.path.join(s.dir, 'summary.json')
        s.summ = json.load(open(s.sumf)) if os.path.exists(s.sumf) else []
    def step(s, d): s.log.write(json.dumps(d) + '\n'); s.log.flush()
    def check(s, d): s.summ.append(d); json.dump(s.summ, open(s.sumf, 'w'), indent=1); print('CHECK', json.dumps(d), flush=True)

# ---------------- option 1: backward elimination ----------------
def prune(start, M):
    o = Out(f'prune_{start}'); t0 = time.time()
    cache = Cache(M, None); idx = cache.add(product_terms(start)); pfx = os.path.join(o.dir, 'cache'); dump(cache, pfx)
    S = list(idx); E, nk, sig, obj = evalS(cache, S)
    print(f'start {start}: N={len(S)} M={M} E0={E[0].real:.5f} kept={nk} sigma={sig:.4f} ({time.time()-t0:.0f}s)', flush=True)
    while len(S) > 10:
        nrm = 1 if len(S) <= 240 else max(1, len(S) // 40)            # remove several at a time for the 560-function start
        res = ptry(pfx, S, [(j, j, None) for j in S]); res.sort(key=lambda x: x[1])
        drop = [x[0] for x in res[:nrm]]; S = [k for k in S if k not in drop]
        best = res[0]; d = dict(N=len(S), removed=[list(cache.terms[j]) for j in drop], obj=best[1], sigma=best[2], E0=best[3], E1=best[4],
                                kept=best[6], dE_keV=round((best[3] - EREF) * 1000, 2), t=round(time.time() - t0))
        if nrm > 1: E, nk, sig, obj = evalS(cache, S); d.update(obj=float(obj), sigma=float(sig), E0=float(E[0].real), kept=int(nk), dE_keV=round((E[0].real - EREF) * 1000, 2))
        o.step(d); print(json.dumps({k: d[k] for k in ('N', 'sigma', 'E0', 'dE_keV', 'kept', 't')}), flush=True)
        if len(S) in CHECK or (nrm > 1 and any(len(S) <= c < len(S) + nrm for c in CHECK)):
            o.check(dict(N=len(S), sigma_opt=d['sigma'], terms=cache.terms[S].tolist(), val=validate(cache.terms[S], None, M)))

# ---------------- option 2/3: stochastic selection ----------------
RNG = np.random.default_rng(int(os.environ.get('NRED_SEED', '1')))
ZR = (0.15, 8.0); CR = (0.3, 10.0)
def draw(k, lmax=2):
    za = np.exp(RNG.uniform(*np.log(ZR), k)); zb = np.exp(RNG.uniform(*np.log(ZR), k))
    zc = np.where(RNG.random(k) < 0.3, 0.0, np.exp(RNG.uniform(*np.log(CR), k)))
    pl = np.array([0.6, 0.3, 0.1, 0.05])[:lmax + 1]; l = RNG.choice(np.arange(lmax + 1), k, p=pl / pl.sum())
    return np.stack([np.minimum(za, zb), np.maximum(za, zb), zc, l], 1)
def perturb(t, k, s=0.3):
    out = np.repeat(np.asarray(t, float)[None], k, 0)
    for j in range(3): out[:, j] = out[:, j] * np.exp(s * RNG.standard_normal(k))
    out[:, 2] = np.where(out[:, 2] < 0.05, 0.0, out[:, 2])               # zero correlation exponent stays zero
    out[:, 0:3] = np.clip(out[:, 0:3], 0.0, 20.0); a, b = out[:, 0].copy(), out[:, 1].copy()
    out[:, 0], out[:, 1] = np.minimum(a, b), np.maximum(a, b); return out
def select(tag, NMAX, fcode, M=3000, K=96, sweep_every=10, KR=12, lmax=2):
    """Add one function per step (best of K random candidates); every sweep_every steps try to replace each function by KR
    perturbed/random candidates. The cache holds exactly the current set (positions 0..n-1) plus the candidates under test."""
    o = Out(f'select_{tag}'); t0 = time.time(); cache = Cache(M, fcode); best = None; ctr = [0]
    def test(cands, rm=None):
        n = len(cache.terms) if rm is None else len(cache.terms)
        ids = cache.add(cands); ctr[0] += 1; pfx = os.path.join(o.dir, f'c{ctr[0]}'); dump(cache, pfx)
        base = [k for k in range(len(cache.terms)) if k not in ids]
        res = ptry(pfx, base, [(j, rm, j) for j in ids]); res.sort(key=lambda x: x[1]); return base, res
    while len(cache.terms) < NMAX:
        base, res = test(draw(K, lmax)); best = res[0]; cache.keep(base + [best[0]])
        n = len(cache.terms)
        if n % sweep_every == 0 or n in CHECK:
            nrep = 0
            for i in range(n):
                cand = np.vstack([perturb(cache.terms[i], KR - 4), draw(4, lmax)])
                base, r2 = test(cand, rm=i)
                if r2[0][1] < best[1] - 1e-9:
                    best = r2[0]; order = [r2[0][0] if k == i else k for k in base]; nrep += 1
                else: order = base
                cache.keep(order)
            print(f'sweep at N={n}: {nrep} replacements, obj={best[1]:.5f}', flush=True)
        d = dict(N=n, obj=best[1], sigma=best[2], E0=best[3], E1=best[4], kept=best[6], dE_keV=round((best[3] - EREF) * 1000, 2),
                 last=list(cache.terms[-1]), t=round(time.time() - t0))
        o.step(d); print(json.dumps({k: d[k] for k in ('N', 'sigma', 'E0', 'dE_keV', 'kept', 't')}), flush=True)
        if n in CHECK: o.check(dict(N=n, f=fcode, sigma_opt=best[2], terms=cache.terms.tolist(), val=validate(cache.terms, fcode, M)))
    return cache.terms

# ---------------- re-optimization of the exponents of a pruned product subset ----------------
def reopt_cont(start, N, M=3000, maxfev=1000, step=0.05):
    """Continue the Nelder-Mead re-optimization from the result of reopt (fresh simplex around the best exponents)."""
    import trigrow
    prev = json.load(open(os.path.join(OUTROOT, f'reopt_{start}_N{N}', 'summary.json')))
    pr = [c for c in prev if c['stage'] == 'reoptimized'][-1]; terms0 = np.array(pr['terms']); p0 = list(pr['params'])
    z = sorted(set(terms0[:, 0]) | set(terms0[:, 1])); e = sorted(set(terms0[:, 2]))
    assert len(z) + len([x for x in e if x > 0]) == len(p0)
    ia = [z.index(a) for a in terms0[:, 0]]; ib = [z.index(b) for b in terms0[:, 1]]; ic = [e.index(c) for c in terms0[:, 2]]
    zpos = {v: k for k, v in enumerate(p0[:len(z)])}; zz0 = [p0[k] for k in range(len(z))]
    def build(p):
        zz = list(p[:len(z)]); it = iter(p[len(z):]); ee = [0.0 if x == 0 else next(it) for x in e]
        return np.stack([[zz[i] for i in ia], [zz[i] for i in ib], [ee[i] for i in ic], terms0[:, 3]], 1)
    x0 = sorted(z) + [x for x in e if x > 0]                                 # same ordering as build()
    o = Out(f'reopt2_{start}_N{N}'); t0 = time.time()
    best = trigrow.nm(lambda p: T.eval_r(CET(build(p)), M), x0, f'reopt2_{start}_N{N}', maxfev, step=step)
    p = best[1]; o.step(dict(N=N, obj=best[0], params=p, rec=best[2], t=round(time.time() - t0)))
    o.check(dict(N=N, stage='continued', params=p, terms=build(p).tolist(), val=validate(build(p), None, M)))

def reopt(start, N, M=3000, maxfev=500):
    """Keep the index pattern of the pruned subset (which orbital-exponent pair, correlation exponent and l each function
    uses) and re-optimize all distinct exponents (zero correlation exponent fixed) by Nelder-Mead on sigma, bounds 0.1-20."""
    import trigrow
    o = Out(f'reopt_{start}_N{N}'); t0 = time.time()
    summ = json.load(open(os.path.join(OUTROOT, f'prune_{start}', 'summary.json')))
    terms = np.array([c for c in summ if c['N'] == N][0]['terms'])
    z = sorted(set(terms[:, 0]) | set(terms[:, 1])); e = sorted(set(terms[:, 2])); ez = [x for x in e if x > 0]
    ia = [z.index(a) for a in terms[:, 0]]; ib = [z.index(b) for b in terms[:, 1]]; ic = [e.index(c) for c in terms[:, 2]]
    def build(p):
        zz = list(p[:len(z)]); it = iter(p[len(z):]); ee = [0.0 if x == 0 else next(it) for x in e]
        return np.stack([[zz[i] for i in ia], [zz[i] for i in ib], [ee[i] for i in ic], terms[:, 3]], 1)
    E, nk, sig = T.eval_r(CET(terms), M)
    print(f'start {start} N={N}: {len(z)} orbital, {len(ez)} correlation exponents; E0={E[0].real:.5f} kept={nk} sigma={sig:.4f}', flush=True)
    o.check(dict(N=N, stage='pruned', params=z + ez, val=validate(terms, None, M)))
    best = trigrow.nm(lambda p: T.eval_r(CET(build(p)), M), z + ez, f'reopt_{start}_N{N}', maxfev, step=0.1)
    p = best[1]; o.step(dict(N=N, obj=best[0], params=p, rec=best[2], t=round(time.time() - t0)))
    o.check(dict(N=N, stage='reoptimized', params=p, terms=build(p).tolist(), val=validate(build(p), None, M)))

def main(argv):
    task = argv[1]; sys.argv = argv
    if task == 'reopt': return reopt(sys.argv[2], int(sys.argv[3]))
    if task == 'reopt2': return reopt_cont(sys.argv[2], int(sys.argv[3]))
    if task == 'prune': prune(sys.argv[2], int(sys.argv[3]))
    elif task == 'select': select(sys.argv[2], int(sys.argv[3]), sys.argv[4])
    elif task == 'fscan':
        for fc in sys.argv[3:]: select(f'fscan_{fc}', int(sys.argv[2]), fc)
