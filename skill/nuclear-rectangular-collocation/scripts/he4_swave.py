"""4He with Malfliet-Tjon I/III restricted to pair S waves (the benchmark model; Faddeev-Yakubovsky -30.29 MeV), by rectangular
collocation with the spinor centre-nucleon correlated exponentials of he4spin.py (11 Dec 2026 check of the I/III gap).

S-wave projection of pair (ij), all other relative vectors fixed: (P0_ij psi)(X) = (1/4pi) int dn psi(X with x_i = m - r n/2,
x_j = m + r n/2), m = (x_i + x_j)/2, r = |x_j - x_i|. Rows (one per spin-isospin component):
   A(q) = T B(q) + sum_ij [V_I(r_ij) P(S=0,T=1)_ij + V_III(r_ij) P(S=1,T=0)_ij] (P0_ij B)(q)
with the sphere average by a product rule: nt Gauss-Legendre nodes in cos(theta) x 2nt equally spaced azimuths (exact for
spherical harmonics up to degree 2nt - 1). Several nt can be given; B and T B are computed once. The unprojected even-wave
I/III (he4spin.V_mt13e) is solved on the same points for comparison.
Usage: python he4_swave.py --set ..\\he4_vmax\\cdv_c65_V1e4w_final.json --tag c65 --rho 10 --M 20000 --nt 6,8"""
import os, sys, json, time, argparse
import numpy as np, scipy.linalg as sla
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'): os.environ[_v] = '1'   # workers

def sphere_rule(nt):
    c, w = np.polynomial.legendre.leggauss(nt); nphi = 2 * nt; ph = (np.arange(nphi) + 0.5) * 2 * np.pi / nphi
    s = np.sqrt(1 - c * c); n = np.array([[si * np.cos(p), si * np.sin(p), ci] for ci, si in zip(c, s) for p in ph])
    wt = np.repeat(w / 2, nphi) / nphi; return n, wt

def _rows(args):
    import he4spin as S, he4vmax as W, he4
    Z, Hh, X, r, nts = args; bas = S.SpinCE(W.basis(Z, Hh)); rules = [sphere_rule(nt) for nt in nts]
    SE = np.einsum('pab,pbc->pac', S.P0W, S.P1T); TE = np.einsum('pab,pbc->pac', S.P1W, S.P0T)
    Bs, Ae, As = [], [], [[] for _ in nts]
    X = X.reshape(-1, 4, 3)
    for a in range(0, len(X), 50):
        Xb, rb = X[a:a + 50], r[a:a + 50]; n = len(Xb)
        B = bas(Xb); TB = S.fdT(bas, Xb.reshape(n, 12)); w = S.wrow(rb)[:, None, None]
        Bs.append((B * w).reshape(-1, bas.nf)); Ae.append(((TB + np.einsum('nab,nbf->naf', S.V_mt13e(rb), B)) * w).reshape(-1, bas.nf))
        for k, (nd, wt) in enumerate(rules):
            A = TB.copy()
            sb = max(1, 1500 // len(nd))                                      # points per sub-block (memory)
            for p, (i, j) in enumerate(S.PAIRS):
                m = 0.5 * (Xb[:, i] + Xb[:, j]); rr = rb[:, p]
                PB = np.empty((n, 4, bas.nf))
                for s0 in range(0, n, sb):
                    sl = slice(s0, min(n, s0 + sb)); ns = sl.stop - sl.start
                    Y = np.repeat(Xb[sl, None], len(nd), 1)                  # (ns, nq, 4, 3)
                    d = 0.5 * rr[sl, None, None] * nd[None]                   # (ns, nq, 3)
                    Y[:, :, i] = m[sl, None] - d; Y[:, :, j] = m[sl, None] + d
                    PB[sl] = np.einsum('q,nqcf->ncf', wt, bas(Y.reshape(-1, 4, 3)).reshape(ns, len(nd), 4, bas.nf))
                vI, vIII = S.yuk(rr, 1438.72, 513.968), S.yuk(rr, 1438.72, 626.885)
                Vp = vI[:, None, None] * SE[p][None] + vIII[:, None, None] * TE[p][None]
                A += np.einsum('nab,nbf->naf', Vp, PB)
            As[k].append((A * w).reshape(-1, bas.nf))
    return np.vstack(Bs), np.vstack(Ae), [np.vstack(x) for x in As]

def main():
    import he4vmax as W, he4sig as H, he4spin as S, he4par, rc3
    from concurrent.futures import ProcessPoolExecutor
    a = argparse.ArgumentParser(); a.add_argument('--set', required=True); a.add_argument('--tag', required=True)
    a.add_argument('--rho', type=float, default=10.0); a.add_argument('--M', type=int, default=20000); a.add_argument('--nt', default='6,8')
    A = a.parse_args(); nts = [int(v) for v in A.nt.split(',')]
    P = he4par.nprocs(); Z, Hh = W.load_set(A.set); Z = sorted(Z); sym = W.basis(Z, Hh); bas = S.SpinCE(sym)
    out = dict(tag=A.tag, rho=A.rho, M=A.M, N=sym.N, nf=bas.nf, nt=nts, procs=P); t0 = time.time()
    X, r, V = H.pts(1, A.M, A.rho, vmax=1e5)
    # interleaved split so that every worker gets a similar mix of points
    with ProcessPoolExecutor(max_workers=P) as ex:
        parts = list(ex.map(_rows, [(Z, Hh, X[i::P], r[i::P], nts) for i in range(P)]))
        for pr in list(ex._processes.values()): pr.terminate()        # no idle workers left behind (os._exit below)
    out['t_rows'] = round(time.time() - t0); print(f'rows: {4 * A.M} x {bas.nf}, nt {nts}, in {out["t_rows"]} s', flush=True)
    B = np.vstack([p[0] for p in parts]); Ae = np.vstack([p[1] for p in parts])
    Ass = [np.vstack([p[2][k] for p in parts]) for k in range(len(nts))]; del parts
    t1 = time.time(); Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); del B
    Ks = [('mt13e', Q.T @ Ae)] + [(f'swave_nt{nt}', Q.T @ Ak) for nt, Ak in zip(nts, Ass)]; del Q, Ae, Ass
    out['t_qr'] = round(time.time() - t1); print(f'QR + K: {out["t_qr"]} s', flush=True)
    Xv, rv, Vv = H.pts(10_000_000, 2000, A.rho, vmax=1e4)
    for name, K in Ks:
        for thr in (1e-13, 1e-14):
            E, C, nk, _ = rc3.solve_qr(R, K, 6, -35.0, thr)
            d = dict(E=[float(x) for x in E.real], maxIm=float(np.abs(E.imag).max()), kept=int(nk))
            if thr == 1e-13: d['sym_fractions'] = S.sym_fractions(bas, Xv, C[:, 0])
            out[f'{name}_{thr:.0e}'] = d
            print(f"{name} thr {thr:g}: E = {np.round(E.real[:5], 5).tolist()} kept {nk}/{bas.nf}"
                  + (f" | {', '.join(f'{k} {v:.5f}' for k, v in d['sym_fractions'].items())}" if 'sym_fractions' in d else ''), flush=True)
        json.dump(out, open(os.path.join(W.OUT, f'swave_{A.tag}_rho{A.rho:g}_M{A.M}.json'), 'w'), indent=1)
    out['t_total'] = round(time.time() - t0)
    json.dump(out, open(os.path.join(W.OUT, f'swave_{A.tag}_rho{A.rho:g}_M{A.M}.json'), 'w'), indent=1)
    print('DONE', A.tag, A.rho, out['t_total'], 's', flush=True)
    os._exit(0)

if __name__ == '__main__':
    main()
