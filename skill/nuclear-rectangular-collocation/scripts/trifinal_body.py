"""Final evaluation of every triton table entry and the triton Figure 1 data (Malfliet–Tjon V), using the optimized parameters.
Reads all grow.json and opt_best.json files found under TRIOPT_DIR (recursively, so parallel runs with one subdirectory per
task can be merged), evaluates on the final VALIDATION set (R2 start 10 000 000, 3000 points; never used in the optimization)
and writes TRIOPT_DIR/final.json. Sections can be selected on the command line:
    table2 lscan table3 vmax gauss slater eckart spin            (default: all)
Table 2 = accepted steps of the correlated-exponential growth path (l <= 1) at M = 12 000; lscan = final set at l_max 0..3;
table3 = M series (3000..48 000) for: the smallest path set with sigma < SIGSTOP, the final l <= 1 set, and the
l_max-scan set with the lowest sigma (sigma = |psi|^2-weighted std of E_L on the validation set); vmax = final l <= 1 set at V_max = 300 ... 1e6 MeV (M = 12 000)."""
import os, sys, json, glob, time, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run via trifinal.py
import rc3, run as runmod, slater3 as s3, jastrow, nm3, triopt as T, trigrow as TG
OUT = T.OUT
SIGSTOP = float(os.environ.get('TRIGROW_SIGSTOP', '0.05'))
def merged():
    grow, best = {}, {}
    for f in sorted(glob.glob(os.path.join(OUT, '**', 'grow.json'), recursive=True)):
        for k, v in json.load(open(f)).items(): grow.setdefault(k, []).extend(v)
    for f in sorted(glob.glob(os.path.join(OUT, '**', 'opt_best.json'), recursive=True)):
        best.update(json.load(open(f)))
    return grow, best
G, B = merged(); P = {k: v['params'] for k, v in B.items()}
Xv, rv, Vv = runmod.pts('mtv', 10_000_000, 3000, **runmod.VAL)
FN = os.path.join(OUT, 'final.json')
res_all = json.load(open(FN)) if os.path.exists(FN) else {}
def save(): json.dump(res_all, open(FN, 'w'), indent=1)
def metrics_r(bas, E, C):
    R, _ = rc3.residual(bas, Xv, rv, Vv, E[:1], C[:, :1])          # residual with the fixed validation row weights (V0 = 1000 MeV)
    c = C[:, 0]
    Bc, Ac = T.prows_r(bas, Xv, rv, Vv, c); sig = T.crit(Bc, Ac, E[0].real, Xv, Vv)
    return float(R[0]), T.last()['med'], sig
def acc_more(bas, X, r, V, a0, a1, Rq, K):
    Rn, Kn = T.tsqr_r(bas, X[a0:a1], r[a0:a1], V[a0:a1])
    if Rq is None: return Rn, Kn
    import scipy.linalg as sla
    Q, R2 = sla.qr(np.vstack([Rq, Rn]), mode='economic', check_finite=False); return R2, Q.T @ np.vstack([K, Kn])
def rec(label, N, M, E, nk, R, med, t0, **kw):
    d = dict(label=label, N=int(N), M=M, E0=float(E[0].real), E1=float(E[1].real), im=float(abs(E[0].imag)), kept=int(nk), R=R, med=med,
             t=round(time.time() - t0, 1), **kw)
    print(d, flush=True); return d
def series_r(label, bas, Ms, pts=None, **kw):
    X, r, V = pts or T.train(max(Ms)); Rq = K = None; done = 0; out = []
    for M in Ms:
        t0 = time.time(); Rq, K = acc_more(bas, X, r, V, done, M, Rq, K); done = M
        E, C, nk, _ = rc3.solve_qr(Rq, K, 4, -9.0, 1e-11); R, med, sig = metrics_r(bas, E, C)
        out.append(rec(label, bas.N, M, E, nk, R, med, t0, sigma=sig, **kw))
    return out
def ce_from(step, l=None):
    nz = step['nz']; p = step['params']; zz = sorted(p[:nz]); ee = [0.0] + sorted(p[nz:]); l = step.get('lmax', 1) if l is None else l
    return s3.SlaterL0(zz, l, ee), zz, ee, l
path = G.get('ce_l1', [])
todo = sys.argv[1:] or ['table2', 'lscan', 'table3', 'vmax', 'gauss', 'slater', 'eckart', 'spin']
if path and 'table2' in todo:
    res_all['table2'] = []
    for st in path:
        bas, zz, ee, l = ce_from(st, 1)
        M = TG.mpts(bas.N); out = series_r(f"{st['nz']}x{st['ne']} l<=1", bas, (M, 2 * M), zeta=zz, eta=ee, lmax=1, step=st['step'], added=st['chosen'])
        res_all['table2'].append(out[0]); res_all.setdefault('table2_2M', []).append(out[1])     # growth M, and 2M as a check
    save()
if 'lscan' in todo and path:
    res_all['lscan'] = []
    for st in [dict(path[-1], lmax=1)] + G.get('ce_lscan', []):
        bas, zz, ee, l = ce_from(st)
        M = TG.mpts(bas.N); out = series_r(f"{st['nz']}x{st['ne']} l<={l}", bas, (M, 2 * M), zeta=zz, eta=ee, lmax=l)
        res_all['lscan'].append(out[0]); res_all.setdefault('lscan_2M', []).append(out[1])
    save()
def chosen_sets():
    t2 = res_all.get('table2', []); small = next((d for d in t2 if d.get('sigma') is not None and d['sigma'] < SIGSTOP), t2[-1] if t2 else None)
    ls = res_all.get('lscan', []); bestl = min(ls, key=lambda d: d['sigma']) if ls else None
    out = []
    for d in (small, t2[-1] if t2 else None, bestl):
        if d and all((d['zeta'], d['eta'], d['lmax']) != (o['zeta'], o['eta'], o['lmax']) for o in out): out.append(d)
    return out
if 'table3' in todo and path:
    res_all['table3'] = []
    for d in chosen_sets():
        bas = s3.SlaterL0(d['zeta'], d['lmax'], d['eta'])
        Ms = [m for m in (750, 1500, 3000, 6000, 12000, 24000, 48000) if m >= 1.5 * bas.N]
        res_all['table3'] += series_r(d['label'], bas, Ms, zeta=d['zeta'], eta=d['eta'], lmax=d['lmax'])
    save()
if 'vmax' in todo and path:
    res_all['vmax'] = []; bas, zz, ee, l = ce_from(path[-1], 1)
    for vmax in (300.0, 1e3, 3e3, 1e4, 1e5, 1e6):
        pts = runmod.pts('mtv', 1, 12000, vmax=vmax, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
        res_all['vmax'] += series_r(f'Vmax={vmax:g}', bas, (12000,), pts, vmax=vmax, zeta=zz, eta=ee)
    save()
if 'gauss' in todo:                                   # growth paths of the Gaussian families: each N at its growth M and at 2M
    for fam in os.environ.get('TRIFINAL_FAMS', 'gauss,log,cusp').split(','):
        if not G.get(fam): continue
        res_all[fam] = []
        for st in G[fam]:
            p = st['params']; bas = TG.FAM_BASIS[fam](st['N'], p)
            res_all[fam] += series_r(f"{fam} N{st['N']}", bas, (st['M'], 2 * st['M']), params=dict(zip(st['names'], p))); save()
if 'slater' in todo and G.get('slater'):
    res_all['slater'] = []
    for st in G['slater']:
        t0 = time.time(); p = sorted(st['params']); bas = s3.SlaterBasis(p, 1)
        Ms = TG.mpts(bas.N, 33, 2000); X, r, V = T.spts(1, Ms); w = (1 + np.maximum(V, 0) / 1000.0) ** -1.0; Rq, K = T.tsqr(lambda a, b: s3.accumulate(bas, X[a:b], V[a:b], w[a:b]), len(X))
        E, C, nk, _ = rc3.solve_qr(Rq, K, 4, -9.0, 1e-11)
        Xs, rs, Vs = T.spts(10_000_000, 2000, p=0.25, kw=0.25); Bm = bas(Xs); Am = s3.fdT(bas, Xs) + Vs[:, None] * Bm
        ws = (1 + np.maximum(Vs, 0) / 1000.0) ** -1.0; P0 = Bm @ C[:, 0]
        R = float(np.linalg.norm((Am @ C[:, 0] - E[0] * P0) * ws) / np.linalg.norm(P0 * ws)); sig = T.crit(P0, Am @ C[:, 0], E[0].real, Xs, Vs, roww=False); med = T.last()['med']
        rng = np.random.default_rng(5); Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]; Rm *= np.sign(np.linalg.det(Rm))
        psir = (bas(Xs @ Rm.T) @ C[:, 0]).real
        res_all['slater'].append(rec(f"slater {len(p)} zeta", bas.N, Ms, E, nk, R, med, t0, zeta=p, rot=float(np.linalg.norm(psir - P0.real) / np.linalg.norm(P0.real)), sigma=sig))
        save()
if 'eckart' in todo and G.get('eckart'):
    res_all['eckart'] = []
    for st in G['eckart']:
        e = st['params']; N = st['N']
        for M in (st['M'], 2 * st['M']):
            t0 = time.time(); bas = T.eckart_basis(N, e[0], e[1], e[2]); X, r, V = T.train(M); Rq, K = T.tsqr(lambda a, b: nm3.accumulate_qr(bas, X[a:b], V[a:b]), M)
            E, C, nk, _ = rc3.solve_qr(Rq, K, 4, -9.0, 1e-11); Bm, Am = nm3.rows(bas, Xv, Vv, rc3.VALROW); P0 = Bm @ C[:, 0]
            R = float(np.linalg.norm(Am @ C[:, 0] - E[0] * P0) / np.linalg.norm(P0)); sig = T.crit(P0, Am @ C[:, 0], E[0].real, Xv, Vv); med = T.last()['med']
            res_all['eckart'].append(rec(f'eckart N{N}', N, M, E, nk, R, med, t0, lambda_E=e[0], lambda_A=e[1], V_c=e[2], sigma=sig)); save()
if 'spin' in todo and path:
    import spin3 as sp
    class SpinCorr(sp.SpinBasis):
        def __init__(s, zetas, lmax, etas):
            t = s3.SlaterL0(zetas, lmax, etas); s.za, s.zb, s.zc, s.l = t.za, t.zb, t.zc, t.l; s.N = t.N; s.nf = 4 * s.N
        def gauss(s, r):
            r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2]; ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            return np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
    res_all['spin'] = []
    sets = chosen_sets()
    for d, M in ((sets[0], 8000), (sets[-1], 24000)):
        t0 = time.time(); bas = SpinCorr(d['zeta'], d['lmax'], d['eta']); X, r, V = T.train(M)
        w = (1 + np.maximum(V, 0) / 1000.0) ** -1.0; Rq, K = sp.accumulate(bas, X, sp.V_mtv(r), w, batch=300)
        E, C, nk, _ = rc3.solve_qr(Rq, K, 4, -9.0, 1e-11)
        wv = (1 + np.maximum(Vv, 0) / 1000.0) ** -1.0; R = float(sp.residual(bas, Xv, sp.V_mtv(rv), wv, E[:1], C[:, :1])[0])
        res_all['spin'].append(rec(f"spin {d['label']}", bas.nf, M, E, nk, R, None, t0, zeta=d['zeta'], eta=d['eta'], lmax=d['lmax'])); save()
print('FINAL DONE', flush=True)
