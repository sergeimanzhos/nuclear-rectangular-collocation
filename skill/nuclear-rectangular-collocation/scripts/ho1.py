import run, numpy as np, json
# exact symmetric L=0 levels of 3 identical particles in a HO trap: E/hw = 3 + 2n + K, K in {0,4,6,8,10,12,12,...}
Ks = [0, 4, 6, 8, 10, 12, 12]
ex = sorted(3 + 2 * n + K for K in Ks for n in range(10))[:17]
print('exact (units of hw):', ex, flush=True)
run.VAL = dict(vmax=350.0, p=0.0, kw=0.0, rhomax=10.0, rmin=0.02)
def go(N, M, gauss, Ec):
    r = run.run(pes='ho', gauss=gauss, N=N, Ms=[M], Ec=Ec, pc=0.0, kwc=0.0, rhoc=10.0, vmax=350.0, p=0.0, kw=0.0,
                rhomax=10.0, rmin=0.02, V0=None, nev=17, sigma=50.0, verbose=False)[-1]
    E = np.array(r['E']) / run.HW; err = (E - np.array(ex)) * run.HW
    print(f"N={N} M={M} Ec={Ec} {json.dumps(gauss)}: |err| MeV med {np.median(np.abs(err)):.4f} max {np.abs(err).max():.4f} | "
          f"E0 err {err[0]:+.4f} | res0 {r['res0']:.3f} kept {r['kept']} maxIm {r['maxIm']:.1e} | {r['t']:.0f}s", flush=True)
    print('    E/hw:', np.round(E, 3).tolist(), flush=True)
if __name__ == '__main__':
    for b in (0.8, 1.0, 1.2):
        go(1000, 6000, dict(frame='sym', bs=b, bt=b, g=0.0), 150.0)
