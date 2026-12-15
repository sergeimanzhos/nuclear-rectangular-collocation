"""4He (Malfliet-Tjon V) quality measures with the triton conventions (22 Nov 2026): validation points with the same
rho_max as the fit, sigma = |psi|^2-weighted standard deviation of E_L with quadrature weights
w = a^2 b^2 c^2 / acceptance (Jacobi lengths a, b, c; acceptance = g(V) exp(-2 kw rho)), residual R (row-weighted),
median |E_L - E0|. Results appended to he4/preliminary/results.jsonl."""
import os, json, time, numpy as np, he4, rc3, he4par
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'he4', 'preliminary'); EREF = -31.36
def pts(start, M, rhomax, kw=0.3, vmax=1e5, p=0.25, vmin=-400.0):
    return he4.sample(start, M, vmax=vmax, vmin=vmin, p=p, kw=kw, rhomax=rhomax, rmin=0.02)
def qweights(X, r, V, rhomax, kw=0.3, vmax=1e5, p=0.25, vmin=-400.0):
    X = X.reshape(-1, 4, 3); a = np.linalg.norm(X[:, 1] - X[:, 0], axis=1)
    b = np.linalg.norm(X[:, 2] - (X[:, 0] + X[:, 1]) / 2, axis=1); c = np.linalg.norm(X[:, 3] - X[:, :3].mean(1), axis=1)
    acc = np.clip((vmax - V) / (vmax - vmin), 1e-300, 1) ** p * np.exp(-2 * kw * he4.hyperrho(r))
    return a ** 2 * b ** 2 * c ** 2 / acc
def evaluate(bas, X, r, V, Xv, rv, Vv, rhomax, thr=1e-13, sigma0=-35.0, label='', extra=None):
    t0 = time.time(); R, K = he4par.accumulate(bas, X, r, V); E, C, nk, _ = rc3.solve_qr(R, K, 4, sigma0, thr)
    c = C[:, 0]; Bc, Ac = he4par.project(bas, Xv, rv, Vv, c); w = (1 + np.maximum(Vv, 0) / 1000.0) ** -1.0
    psi = Bc.real / w; Hpsi = Ac.real / w; el = Hpsi / psi; E0 = E[0].real; e = el - E0
    qw = qweights(Xv, rv, Vv, rhomax) * psi ** 2; q = qw / qw.sum(); sig = float(np.sqrt(q @ (el - q @ el) ** 2))
    # sigma_rc02: the same sigma over points with all r_ij >= 0.2 fm (22 Nov 2026). At pair coincidences Malfliet-Tjon V ~ 880/r MeV and a
    # basis without the cusp gives |E_L - E0| ~ 1e4-1e5 MeV there; the full estimate then has a heavy tail (1-10 points carry most of
    # sigma^2, values differ 3-10x between 3000-point sets), while sigma_rc02 is reproducible between point sets to ~25 %.
    m = rv.min(1) >= 0.2; q2 = qw[m] / qw[m].sum(); sig02 = float(np.sqrt(q2 @ (el[m] - q2 @ el[m]) ** 2))
    Rres = float(np.linalg.norm(w * (Hpsi - E0 * psi)) / np.linalg.norm(w * psi))
    d = dict(label=label, N=int(bas.N), M=int(len(X)), rhomax=rhomax, E0=float(E0), dE_keV=round(1000 * (E0 - EREF), 1), E1=float(E[1].real),
             im=float(abs(E[0].imag)), kept=int(nk), sigma=sig, sigma_rc02=sig02, R=Rres, median=float(np.median(np.abs(e))), t=round(time.time() - t0))
    if extra: d.update(extra)
    os.makedirs(OUT, exist_ok=True); open(os.path.join(OUT, 'results.jsonl'), 'a').write(json.dumps(d) + '\n'); return d
