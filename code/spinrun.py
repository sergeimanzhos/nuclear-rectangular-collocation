import numpy as np, time, json, sys, rc3, run, spin3 as s3
def wrow(r, V0=1000.0): return (1 + np.maximum(rc3.V_mtv(r), 0) / V0) ** -1.0
def runspin(pot='mtv', N=500, M=3000, b=0.4, g=0.2, Ec=300.0, nev=6, sigma=-9.0, thr=1e-11, Ms=None, verbose=True):
    t0 = time.time()
    _, rc, _ = run.pts('mtv', 20_000_000, N, vmax=Ec, p=1.0, kw=0.3, rhomax=6.0)
    bas = s3.SpinBasis(rc, b, g)
    Ms = Ms or [M]; Xf, rf, _ = run.pts('mtv', 1, max(Ms), vmax=1e5, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02)
    Xv, rv, _ = run.pts('mtv', 10_000_000, 1000, **run.VAL)
    Vf = s3.POT[pot](rf); Vv = s3.POT[pot](rv); wf = wrow(rf); wv = wrow(rv)
    R = K = None; done = 0; out = []
    for Mi in Ms:
        R, K = s3.accumulate(bas, Xf[done:Mi], Vf[done:Mi], wf[done:Mi], R, K); done = Mi
        E, C, nk, cond = rc3.solve_qr(R, K, nev, sigma, thr)
        res = s3.residual(bas, Xv, Vv, wv, E, C)
        ch = s3.channel_weights(bas, Xv, C[:, 0])
        rec = dict(pot=pot, N=N, M=Mi, b=b, g=g, E=E.real.tolist(), maxIm=float(np.abs(E.imag).max()), kept=nk,
                   res=res.tolist(), channels=ch, t=time.time() - t0)
        out.append(rec)
        if verbose:
            print(f"{pot} N={N} ({bas.nf} fns) M={Mi}: E = {np.round(E.real, 5).tolist()}  res0 {res[0]:.3f}  kept {nk}  maxIm {rec['maxIm']:.1e}  "
                  f"channels(gs) {', '.join(f'{k} {v:.4f}' for k, v in ch.items())}  | {rec['t']:.0f}s", flush=True)
    return out
if __name__ == '__main__':
    for kw in json.loads(sys.argv[1]):
        o = runspin(**kw); json.dump(o, open(f"spin_{kw.get('pot','mtv')}_N{kw.get('N',500)}.json", 'w'))
