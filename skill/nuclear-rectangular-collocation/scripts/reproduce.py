"""Re-run the headline results of the triton / 4He collocation project with the recorded settings.
Usage:  python reproduce.py            # quick set (~6 min on 1 core (measured 372 s))
        python reproduce.py --full     # adds the long runs (~35 min more on 1 core)
Each line prints: label | recorded value | new value | difference.  Energies in MeV.
Recorded values: Oct 2026, 1-core container (numpy 2.4, scipy 1.17). Differences of ~1e-4 MeV can come from
BLAS/LAPACK rounding in the SVD truncation; anything larger means the code or settings changed."""
import sys, time, numpy as np, run, rc3, spinrun
FULL = '--full' in sys.argv
rows = []
def report(label, rec, new):
    rows.append((label, rec, new)); print(f'{label:62s} | rec {rec:12.5f} | new {new:12.5f} | diff {new-rec:+.1e}', flush=True)

t0 = time.time()
# 1. two-body thresholds (radial ODE, independent reference)
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
def radial(VR, VA, n=40000, R=60.0):
    h = R / (n + 1); r = h * np.arange(1, n + 1); V = (VR * np.exp(-3.11 * r) - VA * np.exp(-1.55 * r)) / r
    Hm = sp.diags([-rc3.HB2M / h**2 * np.ones(n - 1), 2 * rc3.HB2M / h**2 + V, -rc3.HB2M / h**2 * np.ones(n - 1)], [-1, 0, 1], format='csc')
    return sla.eigsh(Hm, k=1, sigma=-3, which='LM')[0][0]
report('Malfliet–Tjon V two-body bound state (n=40000 grid)', -0.41396152, radial(1458.05, 578.09))
report('Malfliet–Tjon III (triplet) deuteron (n=40000 grid)', -2.23069577, radial(1438.72, 626.885))

# 2. harmonic trap, 17 levels (plain Gaussians b=1.4 fm, N=1000, M=6000)
VAL0 = dict(run.VAL); run.VAL = dict(vmax=350.0, p=0.0, kw=0.0, rhomax=10.0, rmin=0.02)
r = run.run(pes='ho', gauss=dict(frame='sym', bs=1.4, bt=1.4, g=0.0), N=1000, Ms=[6000], Ec=250.0, pc=0.0, kwc=0.0,
            rhoc=10.0, vmax=350.0, p=0.0, kw=0.0, rhomax=10.0, rmin=0.02, V0=None, nev=17, sigma=50.0, verbose=False)[-1]
run.VAL = VAL0
ex = np.array(sorted(3 + 2 * n + K for K in [0, 4, 6, 8, 10, 12, 12] for n in range(10))[:17]) * run.HW
err = np.array(r['E']) - ex
for i in range(17): print(f'   HO level {i:2d}: ref {ex[i]:8.3f}  computed {r["E"][i]:11.5f}  error {err[i]:+.5f}')
report('HO trap: median |error| of 17 levels', 0.0012, float(np.median(np.abs(err))))

# 3. Malfliet–Tjon V triton, spinless
report('Malfliet–Tjon V, plain Gaussians N=1000 M=6000', -8.2186, run.run(N=1000, Ms=[6000], verbose=False)[-1]['E'][0])
report('Malfliet–Tjon V, ln(r+0.5) Gaussians N=1000 M=9000 beta=0.5',
       -8.24610, run.run(N=1000, Ms=[3000, 6000, 9000], gauss=None, a=0.5, beta=0.5, verbose=False)[-1]['E'][0])
# 4. with spin
report('Malfliet–Tjon V with spin, N=500 M=3000 thr=1e-9', -8.24503, spinrun.runspin('mtv', N=500, M=3000, thr=1e-9, verbose=False)[-1]['E'][0])
o = spinrun.runspin('mt13e', N=500, Ms=[3000, 6000], thr=1e-10, verbose=False)
report("Malfliet–Tjon I/III even waves, N=500 M=6000 thr=1e-10", -8.73961, o[-1]['E'][0])
report("   ... S' (mixed-symmetry) probability", 0.0096, o[-1]['channels']["S' (xi_M)"])

# 5. correlated exponentials (Slater-type, L=0 coupled), triton
import slater3 as s3, spin3 as sp3, he4, he4bases as hb
rc3.ROW.update(V0=1000.0, q=1.0)
Xc, rcc, Vc = run.pts('mtv', 1, 8000, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
bas = s3.SlaterL0([0.27, 0.608, 1.197, 3.855, 6.638], 1, [0.0, 0.308, 1.193, 3.035, 6.556])
R, K = rc3.accumulate_qr(bas, Xc, rcc, Vc); E, C, nk, _ = rc3.solve_qr(R, K, 3, -9.0)
report('Malfliet–Tjon V, corr. exp. optimized 5x5 l<=1 (N=150) M=8000', -8.25187, E[0].real)
# 6. 4He, centre-nucleon correlated exponentials 5x4 (N=560), weighted shape-space points
X4, r4, V4 = he4.sample(1, 20000, vmax=1e5, p=0.25, kw=0.3, rhomax=6.0, rmin=0.02)
b4 = hb.centre_basis([0.6, 1.0, 1.7, 2.9, 5.0], [0, 0.3, 1.0, 3.0]); R = K = None
for a, b in ((0, 10000), (10000, 20000)): R, K = he4.accumulate(b4, X4[a:b], r4[a:b], V4[a:b], R, K, batch=max(b4.N, 600))
E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0)
report('4He Malfliet–Tjon V, centre-nucleon 5x4 (N=560) M=20000', -31.4153, E[0].real)
if FULL:
    report('Malfliet–Tjon V, plain Gaussians N=2000 M=12000', -8.21634, run.run(N=2000, Ms=[4000, 8000, 12000], verbose=False)[-1]['E'][0])
    report("Malfliet–Tjon I/III even waves, N=1000 M=6000 thr=1e-10", -8.67455, spinrun.runspin('mt13e', N=1000, M=6000, thr=1e-10, verbose=False)[-1]['E'][0])
    b7 = hb.centre_basis([0.5, 0.8, 1.3, 2.1, 3.4, 5.5, 9.0], [0, 0.3, 1.0, 3.0, 6.0]); R = K = None
    for a, b in ((0, 10000), (10000, 20000)): R, K = he4.accumulate(b7, X4[a:b], r4[a:b], V4[a:b], R, K, batch=max(b7.N, 600))
    E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0); report('4He Malfliet–Tjon V, centre-nucleon 7x5 (N=1680) M=20000', -31.3559, E[0].real)
print(f'done in {time.time()-t0:.0f} s; max |diff| on energies '
      f'{max(abs(n-r_) for l, r_, n in rows if "probability" not in l and "median" not in l):.1e} MeV')
