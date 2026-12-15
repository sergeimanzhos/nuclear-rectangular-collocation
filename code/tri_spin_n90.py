"""Table 1, row "Correlated exponentials, 7 x 4, l <= 1, spin-isospin" (triton, Malfliet-Tjon V): the reduced N = 90 set
(triton/reduced_basis/final_reduced.json, sets['90']) times the 4 spin-isospin states (360 functions), on the same M collocation points
(R2 start 1, V_max 1e5 MeV, rho_max 8 fm, kappa 0.2 fm^-1) and row weights as the spatial calculation, thr 1e-11.
The spatially symmetric calculation is solved on the same points for comparison.
Usage: python tri_spin_n90.py [M ...]   (default 3000 6000)  -> ../triton/spin_N90.json"""
import os, sys, json, time, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, '..')


def main():
    import rc3, run, spin3 as s3, spinrun, nred

    class SpinTerms(s3.SpinBasis):         # spinor version of nred.CET (explicit (za, zb, zc, l) terms, centre nucleon 1)
        def __init__(s, terms):
            t = np.asarray(terms, float).reshape(-1, 4)
            s.za, s.zb, s.zc, s.l = t[:, 0], t[:, 1], t[:, 2], t[:, 3].astype(int); s.N = len(t); s.nf = 4 * s.N

        def gauss(s, r):
            r1, r2, r3 = r[:, 0], r[:, 1], r[:, 2]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            return np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl

    terms = json.load(open(os.path.join(ROOT, 'triton', 'reduced_basis', 'final_reduced.json')))['sets']['90']['terms']
    Ms = [int(a) for a in sys.argv[1:]] or [3000, 6000]; out = {}
    rc3.ROW.update(V0=1000.0, q=1.0)
    for M in Ms:
        X, r, V = run.pts('mtv', 1, M, vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
        t0 = time.time(); R, K = rc3.accumulate_qr(nred.CET(terms), X, r, V)
        E, _, nk, _ = rc3.solve_qr(R, K, 4, -9.0, 1e-11)
        d = dict(spatial=dict(E=[float(x) for x in E.real], kept=int(nk)))
        bas = SpinTerms(terms); R, K = s3.accumulate(bas, X, s3.V_mtv(r), spinrun.wrow(r), batch=max(bas.nf // 4 + 50, 300))
        E, _, nk, _ = rc3.solve_qr(R, K, 4, -9.0, 1e-11)
        d['spinor'] = dict(E=[float(x) for x in E.real], kept=int(nk), nf=bas.nf); out[str(M)] = d
        print(f'M = {M}: spatial E0 = {d["spatial"]["E"][0]:.5f} (kept {d["spatial"]["kept"]}/90), '
              f'spinor E0 = {d["spinor"]["E"][0]:.5f} (kept {nk}/{bas.nf}) ({time.time() - t0:.0f} s)', flush=True)
    json.dump(out, open(os.path.join(ROOT, 'triton', 'spin_N90.json'), 'w'), indent=1)


if __name__ == '__main__':
    main()
