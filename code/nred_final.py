"""Final evaluation of the reduced correlated-exponential sets (20 Nov 2026) for Tables 2, 3 and Figure 1, with the same
protocol as trifinal_body.py: validation set R2 start 10 000 000, 3000 points; R = residual (fixed validation row weights),
sigma = |psi|^2-weighted std of E_L on the validation set.
Sets: for each N, the re-optimized (reopt) or continued (reopt2) set with the lower validation sigma at M = 3000.
Writes ../triton/reduced_basis/final_reduced.json with sections table2 (M = 1000, 3000, 6000), table3 (N = 90, M = 1500 ... 48 000) and
vmax (N = 90, M = 12 000, V_max = 300 ... 1e6 MeV). Run through nred_final_run.py (process pool guard)."""
import os, sys, json, time, numpy as np, scipy.linalg as sla
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import triopt as T, rc3, run as runmod, nred
EREF = -8.25273; FN = os.path.join(nred.OUTROOT, 'final_reduced.json')

def chosen():
    out = {}
    for N in (60, 70, 80, 90, 100):
        c = []
        for tag, st in ((f'reopt_7x4l1_N{N}', 'reoptimized'), (f'reopt2_7x4l1_N{N}', 'continued')):
            f = os.path.join(nred.OUTROOT, tag, 'summary.json')
            if os.path.exists(f): c += [dict(d, tag=tag) for d in json.load(open(f)) if d['stage'] == st]
        out[N] = min(c, key=lambda d: d['val']['3000']['sigma_val'])
    return out

def series(label, bas, Ms, pts=None, **kw):
    Xv, rv, Vv = nred.pset('val'); X, r, V = pts or T.train(max(Ms)); Rq = K = None; done = 0; out = []
    for M in Ms:
        t0 = time.time(); Rn, Kn = T.tsqr_r(bas, X[done:M], r[done:M], V[done:M])
        if Rq is None: Rq, K = Rn, Kn
        else:
            Q, Rq = sla.qr(np.vstack([Rq, Rn]), mode='economic', check_finite=False); K = Q.T @ np.vstack([K, Kn])
        done = M
        E, C, nk, _ = rc3.solve_qr(Rq, K, 4, -9.0, 1e-11)
        R, _ = rc3.residual(bas, Xv, rv, Vv, E[:1], C[:, :1]); Bc, Ac = T.prows_r(bas, Xv, rv, Vv, C[:, 0])
        sig = T.crit(Bc, Ac, E[0].real, Xv, Vv)
        d = dict(label=label, N=int(bas.N), M=M, E0=float(E[0].real), dE_keV=round((float(E[0].real) - EREF) * 1000, 2),
                 E1=float(E[1].real), im=float(abs(E[0].imag)), kept=int(nk), R=float(R[0]), sigma=float(sig), t=round(time.time() - t0, 1), **kw)
        print(json.dumps(d), flush=True); out.append(d)
    return out

def main():
    res = json.load(open(FN)) if os.path.exists(FN) else {}
    save = lambda: json.dump(res, open(FN, 'w'), indent=1)
    S = chosen(); res['sets'] = {str(N): dict(tag=d['tag'], params=d['params'], terms=d['terms']) for N, d in S.items()}; save()
    todo = sys.argv[1:] or ['table2', 'table3', 'vmax']
    if 'table2' in todo:
        res['table2'] = []
        for N, d in S.items(): res['table2'] += series(f'reduced N{N}', nred.CET(d['terms']), (1000, 3000, 6000), source=d['tag'])
        save()
    b90 = nred.CET(S[90]['terms'])
    if 'table3' in todo:
        res['table3'] = series('reduced N90', b90, (1500, 3000, 6000, 12000, 24000, 48000)); save()
    if 'vmax' in todo:
        res['vmax'] = []
        for vmax in (300.0, 1e3, 3e3, 1e4, 1e5, 1e6):
            pts = runmod.pts('mtv', 1, 12000, vmax=vmax, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
            res['vmax'] += series(f'Vmax={vmax:g}', b90, (12000,), pts, vmax=vmax)
        save()
    print('FINAL DONE', flush=True)
