"""Triton, Malfliet-Tjon I/III restricted to pair S waves (the benchmark model, Friar et al. PRC 42, 1838 (1990)), by
rectangular collocation with the spinor correlated exponentials of tri_spin_mt13.py (11 Dec 2026 check of the 4He I/III gap).

S-wave projection of pair (ij) in coordinate space, total L = 0: (P0 psi)(r_ij, y) = (1/2) int dc psi(r_ij, y, c), c = cos of the
angle between r_ij and the spectator vector y = x_k - (x_i + x_j)/2 (other coordinates fixed). Rows:
   A(q) = T B(q) + sum_ij [V_I(r_ij) P(S=0,T=1)_ij + V_III(r_ij) P(S=1,T=0)_ij] (P0_ij B)(q)
with P0_ij B evaluated by nq-point Gauss-Legendre quadrature in c (configurations with x_i, x_j moved, x_k fixed).
Expected: about -8.54 MeV (s-wave Faddeev; Hadizadeh et al. PRC 83, 054004 (2011), Table IV)."""
import os, sys, json, time, numpy as np, scipy.linalg as sla

def main():
    import rc3, run, spin3 as s3, slater3 as sl3, spinrun
    class SpinCorr(s3.SpinBasis):          # as in tri_spin_mt13.py
        def __init__(s, zetas, lmax, zetas3):
            t = sl3.SlaterL0(zetas, lmax, zetas3); s.za, s.zb, s.zc, s.l = t.za, t.zb, t.zc, t.l
            s.N = t.N; s.nf = 4 * s.N
        def gauss(s, r):
            r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            return np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
    bas = SpinCorr([0.312, 0.544, 0.836, 1.132, 1.593, 2.575, 4.349], 1, [0.0, 0.870, 4.505, 7.058])
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    nqs = [int(a) for a in sys.argv[2].split(',')] if len(sys.argv) > 2 else [12, 24, 40]
    X, r, _ = run.pts('mtv', 1, M, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02); w = spinrun.wrow(r)
    X = X.reshape(-1, 3, 3)
    SE = np.einsum('pab,pbc->pac', s3.P0W, s3.P1T); TE = np.einsum('pab,pbc->pac', s3.P1W, s3.P0T)   # (S,T)=(0,1), (1,0)
    def yI(rr): return s3.yuk(rr, 1438.72, 513.968)
    def yIII(rr): return s3.yuk(rr, 1438.72, 626.885)

    def proj(Xb, p, c, wq):
        """(P0_ij B) at points Xb for pair index p (PAIRS order), quadrature nodes c, weights wq (sum 1)."""
        i, j = s3.PAIRS[p]; k = 3 - i - j
        m = 0.5 * (Xb[:, i] + Xb[:, j]); rv = Xb[:, j] - Xb[:, i]; rr = np.linalg.norm(rv, axis=1)
        y = Xb[:, k] - m; yn = np.linalg.norm(y, axis=1); yh = y / np.maximum(yn, 1e-300)[:, None]
        yh[yn < 1e-12] = [0, 0, 1.0]
        t = np.cross(yh, [1.0, 0, 0]); bad = np.linalg.norm(t, axis=1) < 1e-6; t[bad] = np.cross(yh[bad], [0, 1.0, 0])
        e = t / np.linalg.norm(t, axis=1)[:, None]
        out = 0
        for cq, wk in zip(c, wq):
            nh = cq * yh + np.sqrt(1 - cq * cq) * e; Y = Xb.copy()
            Y[:, i] = m - 0.5 * rr[:, None] * nh; Y[:, j] = m + 0.5 * rr[:, None] * nh
            out = out + wk * bas(Y)
        return out, rr

    res = {}
    for nq in nqs:
        c, wq = np.polynomial.legendre.leggauss(nq); wq = wq / 2
        t0 = time.time(); R = K = None; R2 = K2 = None
        for a in range(0, len(X), 300):
            Xb = X[a:a + 300]; B = bas(Xb); T = s3.fdT(bas, Xb.reshape(-1, 9))
            A = T.copy(); rb = rc3.dists(Xb)
            for p in range(3):
                PB, rr = proj(Xb, p, c, wq)
                Vp = yI(rr)[:, None, None] * SE[p][None] + yIII(rr)[:, None, None] * TE[p][None]
                A += np.einsum('nab,nbf->naf', Vp, PB)
            ww = w[a:a + 300][:, None, None]
            Bw = (B * ww).reshape(-1, bas.nf); Aw = (A * ww).reshape(-1, bas.nf)
            if R is not None: Bw = np.vstack([R, Bw]); Aw = np.vstack([K, Aw])
            Q, R = sla.qr(Bw, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ Aw
            if nq == nqs[0]:   # unprojected even-wave I/III with the same points, for comparison
                A2 = T + np.einsum('nab,nbf->naf', s3.V_mt13e(rb), B)
                B2 = (B * ww).reshape(-1, bas.nf); A2 = (A2 * ww).reshape(-1, bas.nf)
                if R2 is not None: B2 = np.vstack([R2, B2]); A2 = np.vstack([K2, A2])
                Q2, R2 = sla.qr(B2, mode='economic', overwrite_a=True, check_finite=False); K2 = Q2.T @ A2
        for thr in (1e-11, 1e-13):
            E, C, nk, _ = rc3.solve_qr(R, K, 4, -9.0, thr)
            res[f'swave_nq{nq}_{thr:.0e}'] = dict(E=[float(v) for v in E.real], kept=int(nk))
            print(f'triton MT I/III S-wave nq={nq} thr {thr:g}: E = {np.round(E.real, 5).tolist()} kept {nk}/{bas.nf} ({time.time() - t0:.0f} s)', flush=True)
            if R2 is not None:
                E2, _, nk2, _ = rc3.solve_qr(R2, K2, 4, -9.0, thr)
                res[f'mt13e_{thr:.0e}'] = dict(E=[float(v) for v in E2.real], kept=int(nk2))
                print(f'triton MT I/III even waves (same points) thr {thr:g}: E = {np.round(E2.real, 5).tolist()}', flush=True)
        R2 = None
        json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'triton', 'tri_swave.json'), 'w'), indent=1)

if __name__ == '__main__':
    main()
