"""Production/validation of an optimized 4He set at V_max = 1e4 MeV (23 Nov 2026): E0, E1, kept for M in --Ms and rho_max in
--rhos (fit, validation at the same rho_max and V_max), threshold 1e-13 and 1e-14; plain sigma, sigma_0.2 and median on TWO
independent validation streams (R2 starts 1e7 and 5e7) of --nval points. Output he4_vmax/prod_<tag>.json (appended per point).
Example: python he4_prod_vmax.py --set ..\\he4_vmax\\cdv_c75_V1e4_final.json --tag c75_V1e4 --Ms 10000,20000,40000 --rhos 10,12,14"""
import os, json, argparse
def main():
    import numpy as np, he4vmax as W, rc3, he4, he4sig as H, he4par
    a = argparse.ArgumentParser(); a.add_argument('--set', required=True); a.add_argument('--tag', required=True)
    a.add_argument('--Ms', default='10000,20000,40000'); a.add_argument('--rhos', default='10,12,14'); a.add_argument('--vmax', type=float, default=1e4)
    a.add_argument('--nval', type=int, default=10000)
    a.add_argument('--vmax_fit', type=float, default=None)
    a.add_argument('--streams', default='10000000,50000000')   # validation R2 starts (24 Nov: one stream for the V_max series)   # workstation 23 Nov: V_max of the fit points (default = --vmax)
    A = a.parse_args(); vfit = A.vmax_fit or A.vmax
    Z, Hh = W.load_set(A.set); bas = W.basis(Z, Hh); f = os.path.join(W.OUT, f'prod_{A.tag}.json'); out = json.load(open(f)) if os.path.exists(f) else []
    done = {(d['rho'], d['M']) for d in out}
    for rho in [float(x) for x in A.rhos.split(',')]:
        W.RHO = rho
        X, r, V = H.pts(1, max(int(x) for x in A.Ms.split(',')), rho, vmax=vfit); R = K = None; n0 = 0
        for M in sorted(int(x) for x in A.Ms.split(',')):
            R, K = he4par.accumulate(bas, X[n0:M], r[n0:M], V[n0:M], R, K); n0 = M   # workstation: parallel chunks, continues R, K
            if (rho, M) in done: continue
            d = dict(rho=rho, M=M, N=bas.N, vmax=A.vmax, vmax_fit=vfit)
            for thr in (1e-13, 1e-14):
                E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0, thr); d[f'E0_{thr:.0e}'] = float(E[0].real); d[f'E1_{thr:.0e}'] = float(E[1].real); d[f'kept_{thr:.0e}'] = int(nk)
                if thr == 1e-13: c = C[:, 0]; E0 = E[0].real
            d['dE_keV'] = round(1000 * (E0 - W.EREF), 2)
            for s in [int(float(x)) for x in A.streams.split(',')]: d[f'val_{s:.0e}'] = W.sig(bas, c, E0, s, A.vmax, A.nval)
            out.append(d); json.dump(out, open(f, 'w'), indent=1)
            v2 = d.get('val_5e+07', d['val_1e+07']); print(f"{A.tag} rho {rho:g} M {M}: E0 {E0:.5f} dE {d['dE_keV']:+.2f} keV (thr 1e-14: {1000*(d['E0_1e-14']-W.EREF):+.2f}) E1 {d['E1_1e-13']:.3f} kept {d['kept_1e-13']}/{bas.N} | sigma_w {d['val_1e+07']['win10']:.4f}/{v2['win10']:.4f} sigma {d['val_1e+07']['all']:.3f} median {d['val_1e+07']['median']:.3f}", flush=True)
if __name__ == '__main__':
    main()
