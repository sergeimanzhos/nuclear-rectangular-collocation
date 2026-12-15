"""Triton with Malfliet-Tjon I/III, spinor correlated exponentials (10 Dec 2026 diagnostic for the 4He spinor results).
Basis: 7 x 4, l <= 1 correlated exponentials with the exponents of manuscript Table 1 (N = 90 set: zeta = 0.312 ... 4.349,
z = 0, 0.870, 4.505, 7.058), all 224 combinations, x 4 spin-isospin states (spincorr.SpinCorr); points as spincorr.py.
Potentials: mtv; MT I/III with the manuscript parameters (1438.72 / 513.968 / 626.885 MeV fm, mu_A 1.55) in even pair waves
(mt13e) and all waves (mt13); the same with the original dimensionless set (7.39 / 2.64 / 3.22 x hbar c, mu_A 1.555).
Reference (MT I/III, s-wave Faddeev): -8.54 MeV (Hadizadeh et al., PRC 83, 054004 (2011), Table 4)."""
import os, sys, json, time, numpy as np
def main():
    import rc3, run, spin3 as s3, slater3 as sl3, spinrun
    class SpinCorr(s3.SpinBasis):          # copied from spincorr.py (which runs its calculation on import)
        def __init__(s, zetas, lmax, zetas3):
            t = sl3.SlaterL0(zetas, lmax, zetas3); s.za, s.zb, s.zc, s.l = t.za, t.zb, t.zc, t.l
            s.N = t.N; s.nf = 4 * s.N
        def gauss(s, r):
            r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            return np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
    HC = 197.327
    def mk(VR, VAI, VAIII, mA, even):
        def V(r):
            vI, vIII = s3.yuk(r, VR, VAI, 3.11, mA), s3.yuk(r, VR, VAIII, 3.11, mA)
            if even:
                return (np.einsum('np,pab->nab', vI, np.einsum('pab,pbc->pac', s3.P0W, s3.P1T)) +
                        np.einsum('np,pab->nab', vIII, np.einsum('pab,pbc->pac', s3.P1W, s3.P0T)))
            return np.einsum('np,pab->nab', vI, s3.P0W) + np.einsum('np,pab->nab', vIII, s3.P1W)
        return V
    pots = {'mtv': s3.V_mtv, 'mt13e': s3.V_mt13e, 'mt13': s3.V_mt13,
            'orig_e': mk(7.39 * HC, 2.64 * HC, 3.22 * HC, 1.555, True), 'orig_a': mk(7.39 * HC, 2.64 * HC, 3.22 * HC, 1.555, False)}
    bas = SpinCorr([0.312, 0.544, 0.836, 1.132, 1.593, 2.575, 4.349], 1, [0.0, 0.870, 4.505, 7.058])
    M = int(sys.argv[1]) if len(sys.argv) > 1 else 6000
    X, r, V = run.pts('mtv', 1, M, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02); w = spinrun.wrow(r); out = {}
    for name, Vf in pots.items():
        t0 = time.time(); R, K = s3.accumulate(bas, X, Vf(r), w, batch=max(bas.nf // 4 + 50, 300))
        for thr in (1e-11, 1e-13):
            E, C, nk, _ = rc3.solve_qr(R, K, 4, -9.0, thr); out[f'{name}_{thr:.0e}'] = dict(E=[float(x) for x in E.real], kept=int(nk))
            print(f'triton {name} thr {thr:g}: E = {np.round(E.real, 5).tolist()} kept {nk}/{bas.nf} ({time.time() - t0:.0f} s)', flush=True)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'triton', 'tri_spin_mt13.json'), 'w'), indent=1)
if __name__ == '__main__':
    main()
