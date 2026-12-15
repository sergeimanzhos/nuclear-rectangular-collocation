"""Grow exponent sets from the smallest possible one (triton, Malfliet–Tjon V).
Correlated exponentials exp(-zeta_a r_c1 - zeta_b r_c2 - eta r_12) P_l(cos theta_c): start with zeta = {z1}, eta = {0};
at each step try (A) adding one zeta and (B) adding one eta, re-optimize ALL exponents of each candidate (Nelder-Mead in log),
and keep the candidate with the lower criterion. Criterion (no reference energy): |psi|^2-weighted standard deviation sigma of E_L on the
optimization point set (triopt.optset, disjoint from the validation set). Stop when E0 changes by < 0.3 keV in two consecutive
steps and sigma < SIGSTOP, or N exceeds NMAX. Then vary l_max (0..3) for the final set with re-optimization.
Space-fixed Slater functions: same growth for their single zeta list (l <= 1). M grows with N (M = max(MMIN, MFAC N)).
Gaussian families (gauss, log, cusp, eckart): N = 25, 50, ..., 1600 with M = (6 or 12) N, all parameters re-optimized at
every N starting from the previous optimum (first N: the manuscript settings).
Each step is appended to grow.json (path, all candidates); evaluations go to opt_log.jsonl."""
import os, sys, json, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triopt as T, slater3 as s3, rc3, jastrow
from scipy.optimize import minimize
from concurrent.futures import ThreadPoolExecutor
import threading
_LOCK = threading.Lock()
# optional physical bounds on every exponent (fm^-1), e.g. TRIGROW_ZMIN=0.1: without them the growth from one exponent
# drifts to non-decaying functions (zeta ~ 0.002 fm^-1) that exploit the missing boundary condition at rho_max
ZMIN = float(os.environ.get('TRIGROW_ZMIN', '1e-12')); ZMAX = float(os.environ.get('TRIGROW_ZMAX', 'inf'))
Z1 = float(os.environ.get('TRIGROW_Z1', '1.0'))
SIGSTOP = float(os.environ.get('TRIGROW_SIGSTOP', '0.05'))   # stop only once sigma (MeV) is below this
OUT = T.OUT; GROW = os.path.join(OUT, 'grow.json')
def load():
    try: return json.load(open(GROW))
    except Exception: return {}
def save(key, item):
    g = load(); g.setdefault(key, []).append(item); json.dump(g, open(GROW, 'w'), indent=1)

# the number of collocation points grows with the basis: M = max(MMIN, MFAC N)
MFAC = float(os.environ.get('TRIGROW_MFAC', '10')); MMIN = int(os.environ.get('TRIGROW_MMIN', '1000'))
def mpts(N, fac=None, mmin=None): return int(max(mmin or MMIN, (fac or MFAC) * N))
def ce_eval(zz, ee, l, M=None):
    bas = s3.SlaterL0(sorted(zz), l, [0.0] + sorted(ee)); return T.eval_r(bas, M or mpts(bas.N))
def sl_eval(zz, M=None):
    bas = s3.SlaterBasis(sorted(zz), 1); return T.eval_X(bas, M or mpts(bas.N, 33, 2000), 'slater')

def nm(f, p0, tag, maxfev, bounded=True, step=0.2):
    """Nelder-Mead in log of all parameters; f(params) -> (E, kept, crit). Returns best (obj, params, rec).
    bounded: exponents kept in [ZMIN, ZMAX] (not for the Gaussian families, whose parameters are widths and energies)."""
    zmin, zmax = (ZMIN, ZMAX) if bounded else (1e-12, np.inf)
    best = [np.inf, None, None]; n = [0]
    def obj(x):
        p = list(np.exp(x)); t0 = time.time()
        try:
            E, nk, med = f(p); val = T.objective(E, med); rec = dict(E0=float(E[0].real), E1=float(E[1].real), kept=int(nk), crit=med, **T.last())
        except Exception as e:
            val = 1e3; rec = dict(error=str(e)[:200])
        n[0] += 1; rec.update(task=tag, n=n[0], params=[round(v, 6) for v in p], obj=val, t=round(time.time() - t0, 1))
        with _LOCK, open(T.LOG, 'a') as fh: fh.write(json.dumps(rec) + '\n')
        if val < best[0]: best[:] = [val, p, rec]
        return val
    x0 = np.log(np.clip(np.asarray(p0, float), zmin, zmax))
    if len(x0):
        lo, hi = np.log(zmin), np.log(zmax)
        simplex = np.vstack([x0] + [x0 + step * np.eye(len(x0))[k] for k in range(len(x0))])
        simplex = np.where(simplex > hi, simplex - 2 * step, simplex)     # keep the initial simplex inside the bounds
        bnds = [(lo, hi)] * len(x0) if (bounded and (zmin > 1e-12 or np.isfinite(zmax))) else None
        minimize(obj, x0, method='Nelder-Mead', bounds=bnds, options=dict(maxfev=maxfev, xatol=1e-3, fatol=1e-5, initial_simplex=simplex))
    else:
        obj(x0)
    return best

def insert_candidates(lst, zero_only=False):
    """Starting values for one added exponent: below the smallest, above the largest, in the largest log-gap."""
    fixed = [0.25, 0.6, 1.5, 4.0, 10.0]                     # always also try physically spaced values
    if not lst: return fixed
    s = sorted(lst); c = [s[0] / 2.5, s[-1] * 2.5] + [v for v in fixed if min(abs(np.log(v / x)) for x in s) > 0.3]
    if len(s) > 1:
        g = np.diff(np.log(s)); k = int(np.argmax(g)); c.append(float(np.sqrt(s[k] * s[k + 1])))
    return c
def warm(f, base, add_to, nz):
    """Pick the best insertion point by single evaluations; returns full start vector."""
    zz, ee = list(base[:nz]), list(base[nz:]); best = None
    for c in sorted(set(float(np.clip(v, ZMIN, ZMAX)) for v in insert_candidates(zz if add_to == 'zeta' else ee))):
        p = (zz + [c] + ee) if add_to == 'zeta' else (zz + ee + [c])
        nzz = nz + (add_to == 'zeta')
        try: E, nk, med = f(p, nzz); v = T.objective(E, med)
        except Exception: v = 1e3
        if best is None or v < best[0]: best = (v, p)
    return best[1]

def grow_ce(l=1, NMAX=330, z1=1.0):
    key = f'ce_l{l}'
    f2 = lambda p, nz: ce_eval(p[:nz], p[nz:], l)
    # step 0: one orbital exponent, eta = {0}; or (TRIGROW_CE_START="z1,z2,..|e2,..") a small even-tempered start set, all optimized
    st = os.environ.get('TRIGROW_CE_START'); prev = []
    if os.environ.get('TRIGROW_CE_RESUME'): prev = load().get(key, [])
    if prev:                                     # resume after the last saved step
        b = prev[-1]; cur = dict(nz=b['nz'], ne=b['ne'], params=b['params'], obj=b['obj'], rec=b['rec'])
        E_hist = [d['rec'].get('E0') for d in prev]; step = b['step']; print(key, 'resumed at', b['nz'], 'x', b['ne'], flush=True)
    elif st:
        zs, es = st.split('|'); z0 = [float(v) for v in zs.split(',')]; e0 = [float(v) for v in es.split(',') if v]; nz = len(z0)
        res = nm(lambda p: ce_eval(p[:nz], p[nz:], l), z0 + e0, f'{key} {nz}x{len(e0) + 1}', min(350, 35 * (nz + len(e0))))
        cur = dict(nz=nz, ne=len(e0) + 1, params=res[1], obj=res[0], rec=res[2])
        save(key, dict(step=0, chosen='start', nz=nz, ne=len(e0) + 1, N=nz * (nz + 1) // 2 * (len(e0) + 1) * (l + 1), params=res[1], obj=res[0], rec=res[2]))
    else:
        res = nm(lambda p: ce_eval(p[:1], [], l), [z1], f'{key} 1x1', 40); cur = dict(nz=1, ne=1, params=res[1], obj=res[0], rec=res[2])
        save(key, dict(step=0, chosen='start', nz=1, ne=1, N=(l + 1), params=res[1], obj=res[0], rec=res[2]))
    if not prev: print(key, cur['rec'], flush=True); E_hist = [cur['rec'].get('E0')]; step = 0
    while True:
        step += 1
        def run_cand(add):                       # the two candidates (add zeta / add eta) run in parallel threads
            nz, ne = cur['nz'] + (add == 'zeta'), cur['ne'] + (add == 'eta')
            N = nz * (nz + 1) // 2 * ne * (l + 1)
            if N > NMAX: return None
            p0 = warm(f2, cur['params'], add, cur['nz'])
            tag = f'{key} {nz}x{ne}'; nfev = min(350, 35 * len(p0))
            r = nm(lambda p, nz=nz: ce_eval(p[:nz], p[nz:], l), p0, tag, nfev)
            print(tag, f'N={N} sigma={r[0]:.5f} E0={r[2].get("E0")}', flush=True)
            return dict(add=add, nz=nz, ne=ne, N=N, params=r[1], obj=r[0], rec=r[2])
        with ThreadPoolExecutor(2) as ex: cands = [c for c in ex.map(run_cand, ('zeta', 'eta')) if c is not None]
        if not cands: break
        b = min(cands, key=lambda c: c['obj'])
        save(key, dict(step=step, chosen=b['add'], nz=b['nz'], ne=b['ne'], N=b['N'], params=b['params'], obj=b['obj'], rec=b['rec'],
                       candidates=[dict(add=c['add'], N=c['N'], obj=c['obj'], E0=c['rec'].get('E0'), params=c['params']) for c in cands]))
        cur = dict(nz=b['nz'], ne=b['ne'], params=b['params'], obj=b['obj'], rec=b['rec']); E_hist.append(b['rec'].get('E0'))
        if len(E_hist) >= 3 and None not in E_hist[-3:] and abs(E_hist[-1] - E_hist[-2]) < 3e-4 and abs(E_hist[-2] - E_hist[-3]) < 3e-4 and b['obj'] < SIGSTOP:
            break
    return cur

def lscan(cur, lvals=(0, 2, 3)):
    nz = cur['nz']
    def one(l):                                  # the l_max values run in parallel threads
        N = nz * (nz + 1) // 2 * cur['ne'] * (l + 1); tag = f'ce_lmax{l} {nz}x{cur["ne"]}'
        r = nm(lambda p: ce_eval(p[:nz], p[nz:], l), cur['params'], tag, min(350, 35 * len(cur['params'])))
        print(tag, r[0], r[2].get('E0'), flush=True)
        return dict(lmax=l, nz=nz, ne=cur['ne'], N=N, params=r[1], obj=r[0], rec=r[2])
    with ThreadPoolExecutor(len(lvals)) as ex: res = list(ex.map(one, lvals))
    for d in res: save('ce_lscan', d)

def grow_slater(NZMAX=6):
    key = 'slater'; zz = [float(v) for v in os.environ.get('TRIGROW_SL_START', str(Z1)).split(',')]
    r = nm(lambda p: sl_eval(p), zz, f'{key} {len(zz)}', min(300, 35 * len(zz))); cur = r[1]
    save(key, dict(nz=len(cur), N=len(cur) * 4 * (len(cur) * 4 + 1) // 2, params=cur, obj=r[0], rec=r[2])); print(key, len(cur), r[0], r[2].get('E0'), flush=True)
    for nz in range(len(zz) + 1, NZMAX + 1):
        best = None
        for c in insert_candidates(cur):
            p = cur + [c]
            try: E, nk, med = sl_eval(p); v = T.objective(E, med)
            except Exception: v = 1e3
            if best is None or v < best[0]: best = (v, p)
        r = nm(lambda p: sl_eval(p), best[1], f'{key} {nz}', min(300, 35 * nz)); cur = r[1]
        no = 4 * nz; save(key, dict(nz=nz, N=no * (no + 1) // 2, params=cur, obj=r[0], rec=r[2])); print(key, nz, r[0], r[2].get('E0'), flush=True)

# ---------------- Gaussian families: grow N (and M = MF N) from a small basis, re-optimizing all parameters at each N ----------------
FAM = {   # builder(N, params) -> basis evaluation (E, kept, crit); start = manuscript settings; M/N ratio
 'gauss': (lambda N, M, p: T.eval_r(rc3.BasisG(T.centres(N, p[3]), bs=p[0], bt=p[1], g=p[2], frame='sym'), M),
           [0.4, 0.4, 0.2, 300.0], ['b_s', 'b_t', 'g', 'V_c'], 6),
 'log': (lambda N, M, p: T.eval_r(rc3.Basis(T.centres(N, p[2]), p[0], 'log', a=p[1]), M),
         [0.5, 0.5, 300.0], ['beta', 'delta', 'V_c'], 12),
 'cusp': (lambda N, M, p: T.eval_r(jastrow.JBasis(rc3.BasisG(T.centres(N, p[4]), bs=p[1], bt=p[2], g=p[3], frame='sym'), jastrow.make_cusp(b=p[0])), M),
          [0.9, 0.4, 0.4, 0.2, 300.0], ['b_f', 'b_s', 'b_t', 'g', 'V_c'], 6),
 'eckart': (lambda N, M, p: T.eval_X(T.eckart_basis(N, p[0], p[1], p[2]), M, 'eckart'),
            [1.0, 1.3, 300.0], ['lambda_E', 'lambda_A', 'V_c'], 6)}
FAM_BASIS = {   # the bases themselves (used by trifinal.py)
 'gauss': lambda N, p: rc3.BasisG(T.centres(N, p[3]), bs=p[0], bt=p[1], g=p[2], frame='sym'),
 'log': lambda N, p: rc3.Basis(T.centres(N, p[2]), p[0], 'log', a=p[1]),
 'cusp': lambda N, p: jastrow.JBasis(rc3.BasisG(T.centres(N, p[4]), bs=p[1], bt=p[2], g=p[3], frame='sym'), jastrow.make_cusp(b=p[0]))}
NLIST = [int(v) for v in os.environ.get('TRIGROW_NLIST', '25,50,100,200,400,800,1600').split(',')]
def grow_family(fam):
    f, p, names, mf = FAM[fam]; E_hist = []
    for N in NLIST:
        M = mpts(N, mf, 300); nfev = 40 if N <= 200 else (30 if N <= 400 else (25 if N <= 800 else 20))
        r = nm(lambda q, N=N, M=M: f(N, M, q), p, f'{fam} N{N}', nfev, bounded=False, step=0.2 if N == NLIST[0] else 0.1)
        p = r[1]; save(fam, dict(N=N, M=M, params=p, names=names, obj=r[0], rec=r[2]))
        print(fam, N, M, round(r[0], 5), r[2].get('E0'), [round(v, 4) for v in p], flush=True); E_hist.append(r[2].get('E0'))
        if len(E_hist) >= 3 and None not in E_hist[-3:] and abs(E_hist[-1] - E_hist[-2]) < 3e-4 and abs(E_hist[-2] - E_hist[-3]) < 3e-4:
            break

if __name__ == '__main__':
    what = sys.argv[1:] or ['ce', 'slater']
    if 'ce' in what:
        cur = grow_ce(1, z1=Z1); json.dump(cur, open(os.path.join(OUT, 'ce_final_l1.json'), 'w'), indent=1); lscan(cur)
    if 'slater' in what: grow_slater()
    for fam in FAM:
        if fam in what: grow_family(fam)
    print('GROW DONE', flush=True)
