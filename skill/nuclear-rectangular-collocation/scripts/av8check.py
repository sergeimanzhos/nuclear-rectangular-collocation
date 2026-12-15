"""Check 1: AV8' from av18pot.f (lpot=2) vs the AV18 combination of Pudliner et al. Eq. (2.19), as printed (OCR'd)."""
import numpy as np, av18
F = [  # coefficients of v9..v14 for v1'..v8'
 [5/4, 3/4, 3/4, 9/4, 3/4, 3/4],
 [1/4, 3/4, 3/4, -3/4, 1/4, 1/4],
 [1/4, 3/4, 3/4, -3/4, 1/4, 1/4],
 [1/4, -1/4, -1/4, 5/4, 1/12, 1/12],
 [0, 0, 0, 0, -5/16, -5/16],
 [0, 0, 0, 0, -5/48, -5/48],
 [-1/2, 3/2, -1/2, 3/2, -9/8, 15/8],
 [1/2, -3/2, 1/2, -3/2, 5/8, -19/8]]
F = np.array(F); worst = np.zeros(8)
for r in np.linspace(0.05, 5.0, 100):
    v18 = av18.av18op(1, r); v8 = av18.av18op(2, r)
    pred = v18[:8] + F @ v18[8:14]
    worst = np.maximum(worst, np.abs(pred - v8[:8]) / (np.abs(v8[:8]) + 1e-3))
names = ['1', 'tau.tau', 'sig.sig', 'sig.sig tau.tau', 'S12', 'S12 tau.tau', 'L.S', 'L.S tau.tau']
for n, w in zip(names, worst): print(f"v'({n:16s}): max relative deviation from Eq. (2.19) = {w:.1e}")
print('AV8prime terms 9-18 (must be zero):', np.abs(np.array([av18.av18op(2, r)[8:] for r in (0.3, 1.0, 2.0)])).max())
