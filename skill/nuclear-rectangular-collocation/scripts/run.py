import numpy as np, time, json, sys, rc3
D = rc3.Designer()
HW = 18.0   # hbar*omega (MeV) of the harmonic trap test
PES = {'des': lambda X, r: D.VX(X), 'mtv': lambda X, r: rc3.V_mtv(r),
       'ho': lambda X, r: HW ** 2 / (6 * rc3.HB2M) * (r ** 2).sum(1)}
VMIN = {'des': -270.0, 'mtv': -182.0, 'ho': -1.0}
VAL = dict(vmax=1e5, p=0.25, kw=0.25, rhomax=8.0, rmin=0.02)   # fixed validation density (covers the whole core)
_cache = {}
def pts(pes, start, n, **kw):
    key = (pes, start, n, tuple(sorted(kw.items())))
    if key not in _cache: _cache[key] = rc3.sample(start, n, PES[pes], vmin=VMIN[pes], **kw)
    return _cache[key]
PLAIN = dict(frame='sym', bs=0.4, bt=0.4, g=0.2)   # best plain-Gaussian basis for Malfliet–Tjon cores
def run(pes='mtv', N=1000, Mfac=6, beta=0.5, coord='log', Ec=300.0, pc=1.0, kwc=0.3, rhoc=6.0,
        vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02, nev=4, sigma=-9.0, Ms=None, verbose=True, qr=True, thr=1e-11, a=0.5, V0=1000.0, q=1.0, gauss=PLAIN, jast=None):
    """Defaults = best settings found (Oct 2026): plain Gaussians, whole core sampled, row weights V0=1000 MeV.
    gauss=None selects the shifted-log basis s=ln(r+a) with width beta."""
    rc3.ROW.update(V0=V0, q=q)
    t0 = time.time(); V = PES[pes]
    Ms = Ms or [Mfac * N]
    Xc, rc, _ = pts(pes, 20_000_000, N, vmax=Ec, p=pc, kw=kwc, rhomax=rhoc)
    bas = rc3.Basis(rc, beta, coord, a=a) if gauss is None else rc3.BasisG(rc, **gauss)
    if jast is not None:
        import jastrow; j = dict(jast); kind = j.pop('kind', 'heal')
        bas = jastrow.JBasis(bas, jastrow.make_cusp(**j) if kind == 'cusp' else jastrow.make_f(**j))
    Xf, rf, Vf = pts(pes, 1, max(Ms), vmax=vmax, p=p, kw=kw, rhomax=rhomax, rmin=rmin)
    Xv, rv, Vv = pts(pes, 10_000_000, 1000, **VAL)
    S = H = None; done = 0; out = []
    for M in Ms:
        if qr:
            S, H = rc3.accumulate_qr(bas, Xf[done:M], rf[done:M], Vf[done:M], S, H); done = M
            E, C, nk, cond = rc3.solve_qr(S, H, nev, sigma, thr)
        else:
            S, H = rc3.accumulate(bas, Xf[done:M], rf[done:M], Vf[done:M], S, H); done = M
            E, C, nk, cond = rc3.solve(S, H, nev, sigma, thr)
        res, tsc = rc3.residual(bas, Xv, rv, Vv, E, C)
        mk = rv.min(1) >= 0.3; res_s, _ = rc3.residual(bas, Xv[mk], rv[mk], Vv[mk], E[:1], C[:, :1])
        rec = dict(N=N, M=M, E=E.real.tolist(), maxIm=float(np.abs(E.imag).max()), kept=nk, cond=float(cond),
                   res0=float(res[0]), res_s=float(res_s[0]), Tscale0=float(tsc[0]), t=time.time() - t0)
        if pes == 'des':
            psi = (bas(rv) @ C[:, 0]).real; p0 = D.psi(rv)
            rec['infid'] = float(1 - (psi @ p0) ** 2 / (psi @ psi) / (p0 @ p0)); rec['dE0'] = float(E[0].real - D.E0)
        out.append(rec)
        if verbose:
            s = f"N={N} M={M} E0={E[0].real:.5f} E1..={np.round(E.real[1:],3)} res0={res[0]:.3f} MeV (|Tpsi|/|psi| {tsc[0]:.0f}) kept {nk} cond {cond:.1e} maxIm {rec['maxIm']:.1e}"
            if pes == 'des': s += f" | dE0 {rec['dE0']:+.5f} infid {rec['infid']:.1e}"
            print(s + f" | {rec['t']:.0f}s", flush=True)
    return out
if __name__ == '__main__':
    kw = json.loads(sys.argv[1]) if len(sys.argv) > 1 else {}
    run(**kw)
