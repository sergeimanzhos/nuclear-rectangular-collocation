"""4He (Malfliet-Tjon V) helpers for the V_max = 1e4 MeV redo (23 Nov 2026; package-relative paths).
- basis(Z, H): centre-nucleon correlated exponentials with the Lambda cap (combinations with za+zb+zd+3*eta > LAMMAX = 12 fm^-1
  dropped; same N as the workstation he4bases.centre_basis(..., lammax=12)).
- solve(bas, M, vmax): fit with M points (R2 start 1, V <= vmax, rho_max = 10 fm), SVD threshold 1e-13.
- sig(bas, c, E0, start, vmax, n): PLAIN sigma (|psi|^2-weighted std of E_L, quadrature weights with the same vmax) on n points
  of the R2 stream 'start' (V <= vmax), plus sigma_0.2 and the median |E_L - E0| for information."""
import os, sys, json, itertools, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..'); sys.path.insert(0, HERE)
import he4, he4bases as hb, he4sig as H, rc3, he4par
EREF = -31.36; RHO = float(os.environ.get('RHOMAX', '10')); LAMMAX = 12.0
OUT = os.path.join(ROOT, 'he4'); os.makedirs(OUT, exist_ok=True)
SETS = os.path.join(ROOT, 'he4', 'preliminary')
def basis(Z, Hh):
    A, aid = [], []
    for za, zb, zd in itertools.combinations_with_replacement(sorted(Z), 3):
        for eta in Hh:
            if za + zb + zd + 3 * eta > LAMMAX + 1e-12: continue
            for a in range(4): A.append([za, zb, zd, eta, eta, eta]); aid.append(a)
    b = hb.SymBasis4(A, aid, hb.ang_centre); b.angkeys = None; b.angcol = np.array(aid)
    b.ZH = (sorted(Z), list(Hh), LAMMAX)   # workstation (23 Nov): he4par workers rebuild the same basis via hb.centre_basis
    return b
def load_set(name):
    """name = a workstation tag (cd_<tag>_final.json in he4/preliminary) or a path to a *_final/_best.json"""
    f = name if os.path.exists(name) else os.path.join(SETS, f'cd_{name}_final.json')
    b = json.load(open(f))['best']; return b['Z'], b['H']
def solve(bas, M, vmax, thr=1e-13):
    X, r, V = H.pts(1, M, RHO, vmax=vmax)
    if he4par.nprocs() > 1: R, K = he4par.accumulate(bas, X, r, V)   # workstation: HE4_PROCS parallel chunks
    else: R, K = he4.accumulate(bas, X, r, V, batch=max(bas.N, 1000))
    E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0, thr); return E, C[:, 0], int(nk)
def sig(bas, c, E0, start, vmax, n=10000, chunk=5000):
    Xv, rv, Vv = H.pts(start, n, RHO, vmax=vmax); psi, el = [], []
    for a in range(0, n, chunk):
        if he4par.nprocs() > 1: Bc, Ac = he4par.project(bas, Xv[a:a + chunk], rv[a:a + chunk], Vv[a:a + chunk], c)
        else: Bv, Av = he4.rows(bas, Xv[a:a + chunk], rv[a:a + chunk], Vv[a:a + chunk]); Bc, Ac = Bv @ c, Av @ c
        w = (1 + np.maximum(Vv[a:a + chunk], 0) / 1000.0) ** -1.0
        p = Bc.real / w; psi.append(p); el.append(Ac.real / w / p)
    psi, el = np.concatenate(psi), np.concatenate(el); qw = H.qweights(Xv, rv, Vv, RHO, vmax=vmax); out = {}
    for lab, m in (('all', np.ones(n, bool)), ('rc02', rv.min(1) >= 0.2)):
        q = qw[m] * psi[m] ** 2; q /= q.sum(); out[lab] = float(np.sqrt(q @ (el[m] - q @ el[m]) ** 2))
    out['median'] = float(np.median(np.abs(el - E0)))
    out.update(robust(psi, el, qw)); return out
def wquant(x, q, p):
    o = np.argsort(x); cs = np.cumsum(q[o]); cs /= cs[-1]; return float(x[o][min(np.searchsorted(cs, p), len(x) - 1)])
def robust(psi, el, qw, k=10.0):
    """Workstation 23 Nov (criterion test, he4/crit_test): winsorized sigma. m, s = |psi|^2-weighted median of E_L and weighted
    median of |E_L - m| (MAD); deviations E_L - m capped at +-k s; win10 = weighted std of the capped deviations (continuous in the
    exponents). Also: del10 (sigma over points within k s), capw10 (|psi|^2 weight beyond k s), wmad, and trim02 (sigma after removing,
    one by one, every point that carries > 2 % of sigma^2)."""
    q = qw * psi ** 2; q = q / q.sum(); m = wquant(el, q, 0.5); d = el - m; s = wquant(np.abs(d), q, 0.5)
    dc = np.clip(d, -k * s, k * s); keep = np.abs(d) <= k * s; qk = q[keep] / q[keep].sum()
    out = dict(win10=float(np.sqrt(max(q @ dc ** 2 - (q @ dc) ** 2, 0.0))), del10=float(np.sqrt(qk @ (el[keep] - qk @ el[keep]) ** 2)),
               capw10=float(q[~keep].sum()), wmad=s)
    kp = np.ones(len(el), bool)
    while True:
        qk = q[kp] / q[kp].sum(); mu = qk @ el[kp]; con = np.zeros(len(el)); con[kp] = qk * (el[kp] - mu) ** 2; i = int(np.argmax(con))
        if con[i] <= 0.02 * con.sum(): break
        kp[i] = False
    out['trim02'] = float(np.sqrt(con.sum())); out['ntrim02'] = int((~kp).sum()); return out
