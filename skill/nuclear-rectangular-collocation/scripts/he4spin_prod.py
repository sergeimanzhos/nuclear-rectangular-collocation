"""4He spin-isospin (spinor) calculations as done for the triton (10 Dec 2026): the basis and points of the best spinless result
(Table 3: 7 x 5, N = 1348, exponents optimized on sigma_w; M = 40 000 collocation points up to V_max = 1e5 MeV, R2 start 1) with
4N spinor functions (he4spin.SpinCE), for Malfliet-Tjon V (must reproduce the spinless energy), Malfliet-Tjon I/III in even pair
waves (mt13e) and in all waves (mt13). One accumulation for all potentials (B is potential-independent).
Rows are evaluated by worker processes (1 BLAS thread each, HE4_PROCS of them); the QR of the stacked rows runs in the main process
with the BLAS threads it was started with (OPENBLAS_NUM_THREADS etc. in the launcher). The spinless problem on the same points is
solved with the same relative threshold and with the absolute threshold of the spinor problem (the truncation tau*s_max uses the
largest singular value of the whole matrix, which differs). Output he4_vmax/spin_<tag>_rho<r>.json.
Usage: python he4spin_prod.py --set ..\\he4_vmax\\cdv_c75_V1e4w_final.json --tag c75_V1e4w --rho 10 --M 40000"""
import os, sys, json, time, argparse
import numpy as np, scipy.linalg as sla                       # BLAS initialized here with the launcher's thread count
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'   # workers
POTS = os.environ.get('HE4SPIN_POTS', 'mtv,mt13e,mt13').split(',')   # 10 Dec: diagnostics via env

def _rows(args):
    import he4spin as S, he4vmax as W
    Z, Hh, X, r = args; bas = S.SpinCE(W.basis(Z, Hh)); Bs, As = [], [[] for _ in POTS]
    for i in range(0, len(X), 100):
        B, A = S.rows(bas, X[i:i + 100], r[i:i + 100], POTS); Bs.append(B)
        for k in range(len(POTS)): As[k].append(A[k])
    return np.vstack(Bs), [np.vstack(a) for a in As]

def main():
    import he4vmax as W, he4sig as H, he4spin as S, he4par, rc3
    from concurrent.futures import ProcessPoolExecutor
    a = argparse.ArgumentParser(); a.add_argument('--set', required=True); a.add_argument('--tag', required=True)
    a.add_argument('--rho', type=float, default=10.0); a.add_argument('--M', type=int, default=40000); a.add_argument('--label', default='')
    a.add_argument('--no-spinless', action='store_true'); A = a.parse_args()
    P = he4par.nprocs(); Z, Hh = W.load_set(A.set); Z = sorted(Z); sym = W.basis(Z, Hh); bas = S.SpinCE(sym)
    out = dict(tag=A.tag, rho=A.rho, M=A.M, N=sym.N, nf=bas.nf, vmax_fit=1e5, pots=POTS, procs=P); t0 = time.time()
    X, r, V = H.pts(1, A.M, A.rho, vmax=1e5)
    e = np.linspace(0, A.M, P + 1).astype(int)
    with ProcessPoolExecutor(max_workers=P) as ex:
        parts = list(ex.map(_rows, [(Z, Hh, X[e[i]:e[i + 1]], r[e[i]:e[i + 1]]) for i in range(P)]))
    out['t_rows'] = round(time.time() - t0); print(f'rows: {4 * A.M} x {bas.nf} in {out["t_rows"]} s', flush=True)
    parts = [[p[0]] + list(p[1]) for p in parts]                       # stack one matrix at a time, freeing the pieces
    def stack(k):
        m = np.vstack([p[k] for p in parts])
        for p in parts: p[k] = None
        return m
    B = stack(0); As = [stack(1 + k) for k in range(len(POTS))]; del parts
    t1 = time.time(); Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); del B
    Ks = [Q.T @ Ak for Ak in As]; del Q, As; out['t_qr'] = round(time.time() - t1)
    smax = float(np.linalg.svd(R, compute_uv=False)[0]); out['smax_spinor'] = smax
    print(f'QR + K: {out["t_qr"]} s; s_max {smax:.4e}', flush=True)
    Xv, rv, Vv = H.pts(10_000_000, 2000, A.rho, vmax=1e4)
    for k, name in enumerate(POTS):
        for thr in (1e-13, 1e-14):
            E, C, nk, _ = rc3.solve_qr(R, Ks[k], 8, -35.0, thr)
            d = dict(E=[float(x) for x in E.real], maxIm=float(np.abs(E.imag).max()), kept=int(nk))
            if thr == 1e-13: d['sym_fractions'] = S.sym_fractions(bas, Xv, C[:, 0])
            out[f'{name}_{thr:.0e}'] = d
            print(f"{name} thr {thr:g}: E = {np.round(E.real[:5], 5).tolist()} kept {nk}/{bas.nf} maxIm {d['maxIm']:.1e}"
                  + (f" | {', '.join(f'{a} {b:.5f}' for a, b in d['sym_fractions'].items())}" if 'sym_fractions' in d else ''), flush=True)
    if A.no_spinless:
        json.dump(out, open(os.path.join(W.OUT, f'spin_{A.tag}_rho{A.rho:g}_M{A.M}{A.label}.json'), 'w'), indent=1); print('DONE', flush=True); os._exit(0)
    # spinless problem on the same points: same relative threshold, and the absolute threshold of the spinor problem
    t2 = time.time(); R0, K0 = he4par.accumulate(sym, X, r, V); s0 = float(np.linalg.svd(R0, compute_uv=False)[0]); out['smax_spinless'] = s0
    for thr in (1e-13, 1e-14):
        for lab, th in (('rel', thr), ('abs', thr * smax / s0)):
            E, C, nk, _ = rc3.solve_qr(R0, K0, 4, -35.0, th)
            out[f'spinless_{lab}_{thr:.0e}'] = dict(E=[float(x) for x in E.real], kept=int(nk), thr=th)
            print(f"spinless ({lab} thr {th:.3g}): E = {np.round(E.real, 6).tolist()} kept {nk}/{sym.N}", flush=True)
    out['t_total'] = round(time.time() - t0)
    json.dump(out, open(os.path.join(W.OUT, f'spin_{A.tag}_rho{A.rho:g}_M{A.M}.json'), 'w'), indent=1)
    print('DONE', A.tag, A.rho, out['t_total'], 's', flush=True)
    os._exit(0)

if __name__ == '__main__':
    main()
