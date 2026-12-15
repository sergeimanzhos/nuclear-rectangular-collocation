"""Test of robust sigma criteria for 4He (23 Nov 2026, workstation). For each 22 Nov sigma_0.2 set (Lambda <= 12): fit at rho_max 10,
V_max 1e4, M = its optimization M; solve at SVD thr 3e-13, 1e-13, 1e-14; evaluate psi and E_L on two independent 10 000-point streams
(R2 starts 3e7 = the optimization stream, and 1e7), V_max 1e4. Saves per-point psi, E_L, quadrature weights, r_min (npz) and statistics
(json) to he4_vmax/crit_test/. Statistics: plain sigma, sigma_0.2, median |E_L - E0|, weighted MAD, weighted quantiles, sigma with
outliers deleted / winsorized at k x MAD (k = 5, 10, 20) around the weighted median, and the |psi|^2 weight fraction beyond k x MAD.
Usage: python he4_crit_test.py c75_rho10_L12r:17000 c64_rho10_L12r:9000 ..."""
import os, sys, json, time
import numpy as np

def wquant(x, q, p):
    o = np.argsort(x); c = np.cumsum(q[o]); c /= c[-1]; return float(x[o][np.searchsorted(c, p)])

def stats(psi, el, qw, rmin, E0):
    q = qw * psi ** 2; q = q / q.sum(); mu = q @ el; out = {}
    out['sigma'] = float(np.sqrt(q @ (el - mu) ** 2))
    m2 = rmin >= 0.2; q2 = q[m2] / q[m2].sum(); out['sigma_rc02'] = float(np.sqrt(q2 @ (el[m2] - q2 @ el[m2]) ** 2))
    out['median'] = float(np.median(np.abs(el - E0)))
    m = wquant(el, q, 0.5); d = el - m; ad = np.abs(d); s = wquant(ad, q, 0.5)
    out['wmedian_EL'] = m; out['wMAD'] = s; out['wMeanAbsDev'] = float(q @ np.abs(el - mu))
    for p in (0.9, 0.99, 0.999): out[f'wq{p:g}'] = wquant(ad, q, p)
    for k in (5, 10, 20):
        keep = ad <= k * s; out[f'wfrac_out_k{k}'] = float(q[~keep].sum()); out[f'nout_k{k}'] = int((~keep).sum())
        qk = q[keep] / q[keep].sum(); out[f'sigma_del_k{k}'] = float(np.sqrt(qk @ (el[keep] - qk @ el[keep]) ** 2))
        dc = np.clip(d, -k * s, k * s); out[f'sigma_win_k{k}'] = float(np.sqrt(q @ dc ** 2 - (q @ dc) ** 2))
    return out

def main():
    import he4vmax as W, he4sig as H, he4par, rc3
    OUT = os.path.join(W.OUT, 'crit_test'); os.makedirs(OUT, exist_ok=True); VMAX = 1e4; THRS = (3e-13, 1e-13, 1e-14)
    for arg in sys.argv[1:]:
        tag, M = arg.split(':'); M = int(M); t0 = time.time()
        Z, Hf = W.load_set(tag); bas = W.basis(sorted(Z), Hf)
        X, r, V = H.pts(1, M, 10.0, vmax=VMAX); R, K = he4par.accumulate(bas, X, r, V)
        sols = [rc3.solve_qr(R, K, 4, -35.0, thr) for thr in THRS]
        C = np.stack([s[1][:, 0] for s in sols], 1); res = dict(tag=tag, N=bas.N, M=M, vmax=VMAX, thr={}); arrs = {}
        for thr, (E, _, nk, _) in zip(THRS, sols):
            res['thr'][f'{thr:g}'] = dict(E0=float(E[0].real), dE_keV=round(1000 * (E[0].real - W.EREF), 3), E1=float(E[1].real), kept=int(nk), streams={})
        for start in (30_000_000, 10_000_000):
            Xv, rv, Vv = H.pts(start, 10000, 10.0, vmax=VMAX); Bc, Ac = he4par.project(bas, Xv, rv, Vv, C)
            w = ((1 + np.maximum(Vv, 0) / 1000.0) ** -1.0)[:, None]; psi = Bc.real / w; el = Ac.real / w / psi
            qw = H.qweights(Xv, rv, Vv, 10.0, vmax=VMAX); rmin = rv.min(1)
            arrs[f'qw_{start:.0e}'] = qw; arrs[f'rmin_{start:.0e}'] = rmin; arrs[f'rho_{start:.0e}'] = np.sqrt((rv ** 2).sum(1) / 4)
            for i, thr in enumerate(THRS):
                E0 = res['thr'][f'{thr:g}']['E0']; res['thr'][f'{thr:g}']['streams'][f'{start:.0e}'] = stats(psi[:, i], el[:, i], qw, rmin, E0)
                arrs[f'psi_{thr:g}_{start:.0e}'] = psi[:, i]; arrs[f'el_{thr:g}_{start:.0e}'] = el[:, i]
        res['t'] = round(time.time() - t0)
        json.dump(res, open(os.path.join(OUT, f'{tag}.json'), 'w'), indent=1); np.savez_compressed(os.path.join(OUT, f'{tag}.npz'), **arrs)
        s = res['thr']['1e-13']['streams']
        print(f"{tag} N {bas.N} M {M}: E0 {res['thr']['1e-13']['E0']:.5f}; sigma {s['3e+07']['sigma']:.3f}/{s['1e+07']['sigma']:.3f} "
              f"win10 {s['3e+07']['sigma_win_k10']:.3f}/{s['1e+07']['sigma_win_k10']:.3f} ({res['t']} s)", flush=True)

if __name__ == '__main__':
    main()
