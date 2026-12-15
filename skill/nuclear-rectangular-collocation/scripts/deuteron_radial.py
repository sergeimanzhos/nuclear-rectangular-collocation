"""Exact deuteron (3S1-3D1) from the coupled radial equations, potential from av18pw (official Argonne routine).
-(hb2/2mu)(u'' - l(l+1)u/r^2) + sum_l' V_ll'(r) u_l' = E u_l; second-order FD + Richardson extrapolation."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, av18
def deuteron(lpot, n, R=40.0, hb2m=None):
    hc, mpi0, mpic, mp, mn, *_ = av18.consts(lpot)
    hb2mu2 = hc ** 2 * (mp + mn) / (2 * mp * mn) if hb2m is None else hb2m      # hbar^2/(2 mu), mu = reduced mass
    h = R / (n + 1); r = h * np.arange(1, n + 1)
    V = np.array([av18.av18pw(lpot, 0, 1, 1, 0, 1, -1, x) for x in r])        # (n,2,2): l=0,2 coupled, np pair
    K = sp.diags([-np.ones(n - 1), 2 * np.ones(n), -np.ones(n - 1)], [-1, 0, 1]) * hb2mu2 / h ** 2
    H = sp.bmat([[K + sp.diags(V[:, 0, 0]), sp.diags(V[:, 0, 1])],
                 [sp.diags(V[:, 1, 0]), K + sp.diags(V[:, 1, 1] + 6 * hb2mu2 / r ** 2)]], format='csc')
    E, U = sla.eigsh(H, k=1, sigma=-3.0, which='LM'); u, w = U[:n, 0], U[n:, 0]
    return E[0], (w ** 2).sum() / ((u ** 2).sum() + (w ** 2).sum())
for lpot, name, ref in ((1, 'AV18 (full EM)', '-2.224575 MeV, P_D 5.76% [WSS95 Table X]'), (2, "AV8'", '-2.24 MeV [Wiringa-Pieper 2002]')):
    res = [deuteron(lpot, n) for n in (8000, 16000, 32000)]
    Es = [x[0] for x in res]; E = Es[2] + (Es[2] - Es[1]) / 3; PD = res[2][1]
    print(f"{name:15s}: E = {E:.6f} MeV (n=32000 grid: {Es[2]:.6f}), P_D = {100*PD:.3f}%   reference {ref}", flush=True)
