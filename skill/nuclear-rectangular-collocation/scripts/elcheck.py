"""Does the unweighted local-energy deviation rank triton bases by their true error? (Malfliet–Tjon V, ref -8.2527 recalled)"""
import numpy as np, time, run, rc3, slater3 as s3
rc3.ROW.update(V0=1000.0, q=1.0)
VALS = {'std': run.VAL, 'tail': dict(vmax=1e5, p=0.25, kw=0.05, rhomax=10.0, rmin=0.02)}
def eloc(bas, X, r, V, E, c, batch=2000):
    d = []
    for a in range(0, len(X), batch):
        B, A = rc3.rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch]); psi = B @ c; d.append(np.abs(A @ c / psi - E))
    return np.concatenate(d).real
def solve(bas, M):
    X, r, V = run.pts('mtv', 1, M, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
    R, K = rc3.accumulate_qr(bas, X, r, V); E, C, nk, _ = rc3.solve_qr(R, K, 3, -9.0); return E[0].real, C[:, 0].real
_, rcen, _ = run.pts('mtv', 20_000_000, 1000, vmax=300.0, p=1.0, kw=0.3, rhomax=6.0)
_, rcen5, _ = run.pts('mtv', 20_000_000, 500, vmax=300.0, p=1.0, kw=0.3, rhomax=6.0)
cases = [
 ('plain Gaussians N=1000', rc3.BasisG(rcen, frame='sym', bs=0.4, bt=0.4, g=0.2), 6000),
 ('plain Gaussians N=500', rc3.BasisG(rcen5, frame='sym', bs=0.4, bt=0.4, g=0.2), 3000),
 ('ln(r+0.5) Gaussians N=1000', rc3.Basis(rcen, 0.5, a=0.5), 9000),
 ('corr. exp 6x5 l<=1', s3.SlaterL0([0.2, 0.4, 0.8, 1.6, 3.2, 6.4], 1, [0, 0.3, 0.9, 2.7, 8.1]), 12000),
 ('corr. exp optimized 5x5', s3.SlaterL0([0.27, 0.608, 1.197, 3.855, 6.638], 1, [0, 0.308, 1.193, 3.035, 6.556]), 8000),
 ('Laguerre orbitals 3x1', s3.OrbitalL0([0.347, 1.278, 6.729], [0, 0.388, 3.22], 1, 1, 'lag'), 8000),
 ('cusp orbitals 3x2', s3.OrbitalL0([0.276, 1.213, 5.74], [0, 0.301, 2.959], 2, 1, 'cusp'), 8000),
 ('Hylleraas 2x2 n<=2', s3.HylleraasL0([1.355, 1.758], [0.129, 1.002], 2, 1), 8000),
 ('Hylleraas 1x1 n<=4', s3.HylleraasL0([0.614], [0.223], 4, 1), 8000),
]
print(f"{'basis':30s} {'E0':>9s} {'|err|':>7s} | {'old res':>8s} | mean|EL-E| std / tail | median std / tail")
for name, bas, M in cases:
    E, c = solve(bas, M); row = []
    for key, val in VALS.items():
        Xv, rv, Vv = run.pts('mtv', 10_000_000, 1000, **val); d = eloc(bas, Xv, rv, Vv, E, c); row.append((d.mean(), np.median(d)))
    Xv, rv, Vv = run.pts('mtv', 10_000_000, 1000, **VALS['std']); old, _ = rc3.residual(bas, Xv, rv, Vv, np.array([E]), c[:, None])
    print(f"{name:30s} {E:9.4f} {abs(E+8.2527):7.4f} | {old[0]:8.3f} | {row[0][0]:8.3f} / {row[1][0]:8.3f} | {row[0][1]:7.3f} / {row[1][1]:7.3f}", flush=True)
