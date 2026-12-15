"""Diagnostic (23 Nov 2026, workstation, idle node): is the E0 shift between the 22 Nov result (V_max 1e5, sigma_0.2 set) and the
V_max = 1e4 run (win10 set) due to the V_max cut of the FIT points or due to the exponents? Fits each set at both V_max values,
M = 40 000, rho_max 10/12/14 fm, SVD thr 1e-13 and 1e-14 (E0, E1, kept only). Output he4_vmax/vmax_swap.json.
Usage: python he4_vmax_swap.py c75_V1e4w:..\\he4_vmax\\cdv_c75_V1e4w_final.json c75_22nov:c75_rho10_L12r"""
import os, sys, json, time

def main():
    import numpy as np, he4vmax as W, he4sig as H, he4par, rc3
    fo = os.path.join(W.OUT, 'vmax_swap.json'); out = json.load(open(fo)) if os.path.exists(fo) else []
    done = {(d['label'], d['vmax'], d['rho']) for d in out}
    for arg in sys.argv[1:]:
        lab, src = arg.split(':', 1); Z, Hh = W.load_set(src); bas = W.basis(sorted(Z), Hh)
        for vmax in (1e5, 1e4):
            for rho in (10.0, 12.0, 14.0):
                if (lab, vmax, rho) in done: continue
                t0 = time.time(); X, r, V = H.pts(1, 40000, rho, vmax=vmax); R, K = he4par.accumulate(bas, X, r, V)
                d = dict(label=lab, src=src, N=bas.N, vmax=vmax, rho=rho, M=40000, rmin=float(r.min()))
                for thr in (1e-13, 1e-14):
                    E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0, thr)
                    d[f'E0_{thr:.0e}'] = float(E[0].real); d[f'E1_{thr:.0e}'] = float(E[1].real); d[f'kept_{thr:.0e}'] = int(nk)
                d['t'] = round(time.time() - t0); out.append(d); json.dump(out, open(fo, 'w'), indent=1)
                print(f"{lab} V_max {vmax:g} rho {rho:g}: dE {1000 * (d['E0_1e-13'] - W.EREF):+.2f} keV (1e-14 {1000 * (d['E0_1e-14'] - W.EREF):+.2f}) "
                      f"E1 {d['E1_1e-13']:.3f} kept {d['kept_1e-13']}/{bas.N} r_min {d['rmin']:.3f} ({d['t']} s)", flush=True)

if __name__ == '__main__':
    main()
