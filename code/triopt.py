"""Optimize the parameters of every triton basis family used in the manuscript tables (Malfliet–Tjon V).
Criterion (no reference energy used): |psi|^2-weighted standard deviation sigma of the local energy E_L over an OPTIMIZATION
point set (R2 start 30 000 000, TRIOPT_NOPT points, validation density, quadrature weights x^2 y^2 / acceptance), which is disjoint from the final VALIDATION set (start 10 000 000) used for the reported numbers.
Penalties: complex E0, E0 above the breakup threshold, or a second state below the threshold (spurious).
Nelder-Mead in log parameters. Every evaluation is appended to opt_log.jsonl; the best of each task to opt_best.json.
Usage: python triopt.py TASK [TASK ...]"""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rc3, run as runmod, slater3 as s3, jastrow, nm3
from scipy.optimize import minimize, minimize_scalar
rc3.ROW.update(V0=1000.0, q=1.0)
THR = -0.41397                                  # breakup threshold (pair bound state), MeV
OUT = os.environ.get('TRIOPT_DIR', os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'triton', 'optimization'))
LOG, BEST = os.path.join(OUT, 'opt_log.jsonl'), os.path.join(OUT, 'opt_best.json')
PTS = dict(vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
RHOMAX = float(os.environ.get('RHOMAX', '8.0')); PTS['rhomax'] = RHOMAX; runmod.VAL['rhomax'] = RHOMAX   # 22 Nov 2026: region of points (train, opt, val)
CRIT = os.environ.get('TRIOPT_CRIT', 'var')                  # 'var' (|psi|^2-weighted std of E_L) or 'median' (median |E_L - E0|)
NOPT = int(os.environ.get('TRIOPT_NOPT', '2000'))            # size of the optimization point set
NTH = int(os.environ.get('TRIOPT_THREADS', '1'))             # threads per evaluation (point chunks, TSQR merge)
def train(M): return runmod.pts('mtv', 1, M, **PTS)
def optset(): return runmod.pts('mtv', 30_000_000, NOPT, **runmod.VAL)
def centres(N, Ec): return runmod.pts('mtv', 20_000_000, N, vmax=Ec, p=1.0, kw=0.3, rhomax=6.0)[1]

# ---------------- criterion: |psi|^2-weighted variance of the local energy ----------------
# The optimization points are quasi-random in the shape coordinates (x = r12, y = |x3 - (x1+x2)/2|, cos theta), accepted with
# probability a = ((vmax-V)/(vmax-vmin))^p exp(-2 kw rho); the internal volume element is x^2 y^2 dx dy dcos(theta), so the
# quadrature weight of a point is x^2 y^2 / a.  sigma^2 = sum w psi^2 (E_L - Ebar)^2 / sum w psi^2, Ebar = sum w psi^2 E_L / sum w psi^2.
import threading
LAST = threading.local()                                     # per-thread diagnostics of the last evaluation
def last(): return dict(getattr(LAST, 'd', {}))
def qweights(X, V, vmax=1e5, vmin=-182.0, p=0.25, kw=0.25):
    X = X.reshape(-1, 3, 3); x = np.linalg.norm(X[:, 0] - X[:, 1], axis=1); y = np.linalg.norm(X[:, 2] - 0.5 * (X[:, 0] + X[:, 1]), axis=1)
    rho = rc3.hyperrho(rc3.dists(X)); a = np.clip((vmax - V) / (vmax - vmin), 1e-300, 1) ** p * np.exp(-2 * kw * rho)
    return x ** 2 * y ** 2 / a
def crit(Bc, Ac, E0, X, V, roww=True):
    """Bc = B @ c, Ac = A @ c on the optimization points (row-weighted if roww); returns sigma (MeV) and stores diagnostics."""
    el = (Ac / Bc).real; psi = Bc.real
    if roww: psi = psi / (1 + np.maximum(V, 0) / 1000.0) ** -1.0
    w = qweights(X, V) * psi ** 2; w = w / w.sum(); Eb = float(w @ el); sig = float(np.sqrt(w @ (el - Eb) ** 2))
    med = float(np.median(np.abs(el - E0))); s0 = float(np.sqrt(w @ (el - E0) ** 2))   # s0: rms of E_L about the eigenvalue E0
    LAST.d = dict(sigma=sig, Ebar=Eb, med=med, s0=s0, ess=float(1 / (w @ w)))
    return med if CRIT == 'median' else (s0 if CRIT == 's0' else sig)

def tsqr(acc, n, nth=None):
    """acc(a, b) -> (R, K) for points a:b. Chunks run in threads; R's are merged by one QR of the stacked factors."""
    nth = nth or NTH
    if nth <= 1 or n < 2 * nth: return acc(0, n)
    from concurrent.futures import ThreadPoolExecutor
    import scipy.linalg as sla
    cuts = np.linspace(0, n, nth + 1).astype(int)
    with ThreadPoolExecutor(nth) as ex: parts = list(ex.map(lambda k: acc(cuts[k], cuts[k + 1]), range(nth)))
    Q, R = sla.qr(np.vstack([p[0] for p in parts]), mode='economic', check_finite=False)
    return R, Q.T @ np.vstack([p[1] for p in parts])
def prows(rowfun, n, nth=None):
    """rowfun(a, b) -> (B c, A c) for points a:b, evaluated in threads."""
    nth = nth or NTH
    if nth <= 1 or n < 2 * nth: return rowfun(0, n)
    from concurrent.futures import ThreadPoolExecutor
    cuts = np.linspace(0, n, nth + 1).astype(int)
    with ThreadPoolExecutor(nth) as ex: parts = list(ex.map(lambda k: rowfun(cuts[k], cuts[k + 1]), range(nth)))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])

# ---------------- process pool (threads are GIL-bound for these small numpy blocks) ----------------
NPROC = int(os.environ.get('TRIOPT_PROCS', '0')); _POOL = None
def pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor; _POOL = ProcessPoolExecutor(min(NPROC, 61))   # Windows limit
    return _POOL
def _acc_r(bas, X, r, V): return rc3.accumulate_qr(bas, X, r, V)
def _rows_r(bas, X, r, V, c): B, A = rc3.rows(bas, X, r, V); return B @ c, A @ c
def _cuts(n, k): k = max(1, min(k, n // 50)); return np.linspace(0, n, k + 1).astype(int)
def tsqr_r(bas, X, r, V):
    """(R, K) of the collocation rows of an r-basis on all points, chunks in worker processes (or threads if NPROC = 0)."""
    n = len(X)
    if NPROC <= 0: return tsqr(lambda a, b: rc3.accumulate_qr(bas, X[a:b], r[a:b], V[a:b]), n)
    cu = _cuts(n, 2 * NPROC); fs = [pool().submit(_acc_r, bas, X[a:b], r[a:b], V[a:b]) for a, b in zip(cu[:-1], cu[1:])]
    parts = [f.result() for f in fs]
    if len(parts) == 1: return parts[0]
    import scipy.linalg as sla
    Q, R = sla.qr(np.vstack([p[0] for p in parts]), mode='economic', check_finite=False)
    return R, Q.T @ np.vstack([p[1] for p in parts])
def prows_r(bas, X, r, V, c):
    """(B c, A c) on all points, chunks in worker processes (or threads if NPROC = 0)."""
    n = len(X)
    if NPROC <= 0:
        def rf(a, b): B, A = rc3.rows(bas, X[a:b], r[a:b], V[a:b]); return B @ c, A @ c
        return prows(rf, n)
    cu = _cuts(n, 2 * NPROC); fs = [pool().submit(_rows_r, bas, X[a:b], r[a:b], V[a:b], c) for a, b in zip(cu[:-1], cu[1:])]
    parts = [f.result() for f in fs]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
# ---------------- evaluation for bases that are functions of r (distances) ----------------
def eval_r(bas, M, thr=1e-11, Xo=None):
    X, r, V = train(M); R, K = tsqr_r(bas, X, r, V)
    E, C, nk, cond = rc3.solve_qr(R, K, 4, -9.0, thr)
    Xo, ro, Vo = optset() if Xo is None else Xo; c = C[:, 0]
    Bc, Ac = prows_r(bas, Xo, ro, Vo, c)
    return E, nk, crit(Bc, Ac, E[0].real, Xo, Vo)
# ---------------- evaluation for bases that are functions of Cartesian X ----------------
SPTS = {}
def spts(start, n, **kw):
    k = (start, n, tuple(sorted(kw.items())))
    if k not in SPTS: SPTS[k] = s3.sample(start, n, **kw)
    return SPTS[k]
def eval_X(bas, M, kind, thr=1e-11):
    if kind == 'slater':
        X, r, V = spts(1, M); Xo, ro, Vo = spts(30_000_000, NOPT, p=0.25, kw=0.25)
        w = (1 + np.maximum(V, 0) / 1000.0) ** -1.0; R, K = tsqr(lambda a, b: s3.accumulate(bas, X[a:b], V[a:b], w[a:b]), M)
        E, C, nk, cond = rc3.solve_qr(R, K, 4, -9.0, thr); c = C[:, 0]
        def rf(a, b): Bo = bas(Xo[a:b]); Ao = s3.fdT(bas, Xo[a:b]) + Vo[a:b, None] * Bo; return Bo @ c, Ao @ c
        Bc, Ac = prows(rf, len(Xo)); return E, nk, crit(Bc, Ac, E[0].real, Xo, Vo, roww=False)
    # eckart: same distance-space points as the other families
    X, r, V = train(M); Xo, ro, Vo = optset(); R, K = tsqr(lambda a, b: nm3.accumulate_qr(bas, X[a:b], V[a:b]), M)
    E, C, nk, cond = rc3.solve_qr(R, K, 4, -9.0, thr); c = C[:, 0]
    def rf(a, b): Bo, Ao = nm3.rows(bas, Xo[a:b], Vo[a:b]); return Bo @ c, Ao @ c
    Bc, Ac = prows(rf, len(Xo)); return E, nk, crit(Bc, Ac, E[0].real, Xo, Vo)

def objective(E, med):
    pen = 0.0
    if abs(E[0].imag) > 1e-6 or not np.isfinite(E[0].real): pen += 100.0
    if E[0].real > THR or E[0].real < -12.0: pen += 100.0
    if len(E) > 1 and E[1].real < THR - 0.02: pen += 10.0          # spurious second bound state
    return med + pen

# ---------------- Eckart reference structure (as in nmopt.py) ----------------
def eckart_ref():
    Vp = lambda r: (1458.05 * np.exp(-3.11 * r) - 578.09 * np.exp(-1.55 * r)) / r
    r0 = minimize_scalar(lambda r: 3 * Vp(r), bounds=(0.3, 6.0), method='bounded', options=dict(xatol=1e-12)).x
    a = np.array([0, 2 * np.pi / 3, 4 * np.pi / 3]); Rr = r0 / np.sqrt(3)
    X0 = np.stack([Rr * np.cos(a), Rr * np.sin(a), np.zeros(3)], 1); X0 -= X0.mean(0)
    VX = lambda x: rc3.V_mtv(rc3.dists(x.reshape(1, 3, 3)))[0]
    h = 2e-3; H = np.zeros((9, 9)); x0 = X0.ravel(); I = np.eye(9)
    for i in range(9):
        for j in range(i, 9):
            H[i, j] = H[j, i] = (VX(x0 + h * I[i] + h * I[j]) - VX(x0 + h * I[i] - h * I[j]) - VX(x0 - h * I[i] + h * I[j]) + VX(x0 - h * I[i] - h * I[j])) / (4 * h * h)
    w, Vec = np.linalg.eigh(H); hw = np.sqrt(np.abs(w[[6, 7, 8]]) * rc3.HB2M)
    return X0, Vec[:, [6, 7, 8]], hw, np.sqrt(rc3.HB2M / hw)
_ECK = {}
def eckart_basis(N, sE, sA, Ec):
    if not _ECK: _ECK['ref'] = eckart_ref()
    X0, modes, hw, wh = _ECK['ref']
    Xc = runmod.pts('mtv', 20_000_000, N, vmax=Ec, p=1.0, kw=0.3, rhomax=6.0)[0]
    Qc = nm3.NMBasis(X0, modes, wh, np.zeros((1, 3))).Q(Xc)
    return nm3.NMBasis(X0, modes, wh * np.array([sE, sE, sA]), Qc)

# ---------------- task definitions: (builder(params) -> (E, kept, med), initial params, names, maxfev) ----------------
def ce(nz, ne_, lmax, M, z0, e0, maxfev):
    def f(p):
        zz = sorted(p[:nz]); ee = [0.0] + sorted(p[nz:]); return eval_r(s3.SlaterL0(zz, lmax, ee), M)
    return f, list(z0) + list(e0), [f'zeta{k+1}' for k in range(nz)] + [f'eta{k+2}' for k in range(ne_ - 1)], maxfev
Z6 = [0.2, 0.4, 0.8, 1.6, 3.2, 6.4]; E5 = [0.3, 0.9, 2.7, 8.1]
OPT5 = [0.27, 0.61, 1.20, 3.86, 6.64]; OPTE5 = [0.31, 1.19, 3.04, 6.56]
def best_of(task):
    try: return json.load(open(BEST))[task]['params']
    except Exception: return None
TASKS = {
 'ce3x3_l1': lambda: ce(3, 3, 1, 12000, [0.4, 1.6, 6.4], [0.9, 8.1], 250),
 'ce4x4_l1': lambda: ce(4, 4, 1, 12000, [0.2, 0.8, 3.2, 6.4], [0.3, 0.9, 2.7], 300),
 'ce5x4_l1': lambda: ce(5, 4, 1, 12000, [0.2, 0.4, 0.8, 1.6, 3.2], [0.3, 0.9, 2.7], 300),
 'ce5x5_l1': lambda: ce(5, 5, 1, 12000, OPT5, OPTE5, 300),
 'ce6x5_l1': lambda: ce(6, 5, 1, 12000, Z6, E5, 300),
 'ce6x5_l2': lambda: (lambda b: ce(6, 5, 2, 12000, b[:6] if b else Z6, b[6:] if b else E5, 220))(best_of('ce6x5_l1')),
 'ce6x5_l3': lambda: (lambda b: ce(6, 5, 3, 12000, b[:6] if b else Z6, b[6:] if b else E5, 220))(best_of('ce6x5_l2')),
 'gauss_N1000': lambda: (lambda p: eval_r(rc3.BasisG(centres(1000, p[3]), bs=p[0], bt=p[1], g=p[2], frame='sym'), 6000),
                         [0.4, 0.4, 0.2, 300.0], ['b_s', 'b_t', 'g', 'E_c'], 90),
 'log_N1000': lambda: (lambda p: eval_r(rc3.Basis(centres(1000, p[2]), p[0], 'log', a=p[1]), 12000),
                       [0.5, 0.5, 300.0], ['beta', 'a', 'E_c'], 60),
 'cusp_N1000': lambda: (lambda p: eval_r(jastrow.JBasis(rc3.BasisG(centres(1000, p[4]), bs=p[1], bt=p[2], g=p[3], frame='sym'),
                         jastrow.make_cusp(b=p[0])), 6000), [0.9, 0.4, 0.4, 0.2, 300.0], ['b_f', 'b_s', 'b_t', 'g', 'E_c'], 100),
 'slater_l1': lambda: (lambda p: eval_X(s3.SlaterBasis(sorted(p), 1), 10000, 'slater'), Z6, [f'zeta{k+1}' for k in range(6)], 250),
 'eckart_N1000': lambda: (lambda p: eval_X(eckart_basis(1000, p[0], p[1], p[2]), 6000, 'eckart'), [1.0, 1.3, 300.0], ['s_E', 's_A', 'E_c'], 45),
 'eckart_N1500': lambda: (lambda p: eval_X(eckart_basis(1500, p[0], p[1], p[2]), 9000, 'eckart'), [1.0, 1.3, 300.0], ['s_E', 's_A', 'E_c'], 40),
 'gauss_N2000': lambda: (lambda p: eval_r(rc3.BasisG(centres(2000, p[3]), bs=p[0], bt=p[1], g=p[2], frame='sym'), 12000),
                         [0.4, 0.4, 0.2, 300.0], ['b_s', 'b_t', 'g', 'E_c'], 60),
}

def optimize(task):
    f, p0, names, maxfev = TASKS[task]()
    hist = {'n': 0, 'best': (np.inf, None, None)}
    def obj(x):
        p = list(np.exp(x)); t0 = time.time()
        try:
            E, nk, med = f(p); val = objective(E, med); rec = dict(E0=float(E[0].real), E1=float(E[1].real), im=float(abs(E[0].imag)), kept=int(nk), crit=med, **last())
        except Exception as e:
            val = 1e3; rec = dict(error=str(e)[:200])
        hist['n'] += 1
        rec.update(task=task, n=hist['n'], params=[round(v, 6) for v in p], obj=val, t=round(time.time() - t0, 1))
        with open(LOG, 'a') as fh: fh.write(json.dumps(rec) + '\n')
        if val < hist['best'][0]: hist['best'] = (val, p, rec)
        return val
    t0 = time.time(); x0 = np.log(np.asarray(p0, float))
    simplex = np.vstack([x0] + [x0 + 0.25 * np.eye(len(x0))[k] for k in range(len(x0))])
    minimize(obj, x0, method='Nelder-Mead', options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-5, initial_simplex=simplex))
    val, p, rec = hist['best']
    try: best = json.load(open(BEST))
    except Exception: best = {}
    best[task] = dict(params=p, names=names, obj=val, rec=rec, nfev=hist['n'], minutes=round((time.time() - t0) / 60, 1))
    json.dump(best, open(BEST, 'w'), indent=1)
    print(f"{task}: best sigma {val:.5f} with {dict(zip(names, np.round(p, 4)))} after {hist['n']} evaluations, "
          f"{(time.time()-t0)/60:.1f} min; E0 {rec.get('E0')}", flush=True)

if __name__ == '__main__':
    for t in sys.argv[1:]: optimize(t)
