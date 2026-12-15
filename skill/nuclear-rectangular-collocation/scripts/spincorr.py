"""Correlated exponentials (6 x 5 exponents, l<=3) inside the full space+spin+isospin antisymmetrizer (spin3.py),
Malfliet–Tjon V triton. Same points, row weights and validation as the spinless correlated-exponential runs."""
import numpy as np, time, rc3, run, spin3 as sp, slater3 as s3
class SpinCorr(sp.SpinBasis):
    def __init__(s, zetas, lmax, zetas3):
        t = s3.SlaterL0(zetas, lmax, zetas3); s.za, s.zb, s.zc, s.l = t.za, t.zb, t.zc, t.l
        s.N = t.N; s.nf = 4 * s.N
    def gauss(s, r):          # unsymmetrized spatial function with centre nucleon 1: r[:,0]=r12, r[:,1]=r13, r[:,2]=r23
        r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2]
        ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
        Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
        return np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
# antisymmetry check of the new basis
rng = np.random.default_rng(0); Xc = rc3.X_of_shape(rng.uniform(.5, 3, 20), rng.uniform(.3, 3, 20), rng.uniform(-1, 1, 20))
b = SpinCorr([0.3, 1.0], 1, [0.0, 0.5]); chi = b(Xc)
for k, p in enumerate(sp.PERM3):
    if (p == np.arange(3)).sum() == 1:
        print('antisymmetry error, transposition', p, f"{np.abs(b(Xc[:, p]) + np.einsum('ab,nbf->naf', sp.UPW[k], chi)).max() / np.abs(chi).max():.1e}", flush=True)
t0 = time.time()
import sys
if len(sys.argv) > 1 and sys.argv[1] == 'opt55':
    bas = SpinCorr([0.27, 0.608, 1.197, 3.855, 6.638], 1, [0.0, 0.308, 1.193, 3.035, 6.556]); MS = (8000, 24000, 36000); LBL = 'opt 5x5 l<=1'
else:
    bas = SpinCorr([0.2, 0.4, 0.8, 1.6, 3.2, 6.4], 3, [0.0, 0.3, 0.9, 2.7, 8.1]); MS = (12000, 24000, 36000); LBL = '6x5 l<=3'
X, r, V = run.pts('mtv', 1, 36000, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
Xv, rv, _ = run.pts('mtv', 10_000_000, 1000, **run.VAL)
Vm = sp.V_mtv(r); Vmv = sp.V_mtv(rv)
w = (1 + np.maximum(rc3.V_mtv(r), 0) / 1000.0) ** -1.0; wv = (1 + np.maximum(rc3.V_mtv(rv), 0) / 1000.0) ** -1.0
R = K = None; done = 0
for M in MS:
    R, K = sp.accumulate(bas, X[done:M], Vm[done:M], w[done:M], R, K, batch=300); done = M
    for thr in (1e-11, 1e-13):
        E, C, nk, _ = rc3.solve_qr(R, K, 4, -9.0, thr)
        res = sp.residual(bas, Xv, Vmv, wv, E[:1], C[:, :1]); ch = sp.channel_weights(bas, Xv, C[:, 0])
        print(f"spin+isospin corr.exp {LBL}: N={bas.nf} M={M} thr={thr:g}: E0 {E[0].real:.5f} err {E[0].real+8.2527:+.4f} E1 {E[1].real:.3f} "
              f"res {res[0]:.4f} kept {nk} P(S) {ch['S (xi_A)']:.6f} | {time.time()-t0:.0f}s", flush=True)
