"""Text of the 4He section ("with V_max = 1e5 MeV and 3000 points ... two point sets differ by a factor of 2 on average"): plain sigma of
the preliminary (22 Nov) sets on two independent 3000-point validation streams (R2 starts 1e7 and 5e7) whose V_max equals that of the
fit points; fit with M = 20 000 points, rho_max = 10 fm, thr 1e-13. Output he4/vmax_test_results.jsonl (one line per set and V_max).
Usage: python he4_vmax_test.py [HE4_PROCS workers via the environment]"""
import os, sys, json, time


def main():
    import he4vmax as W
    runs = [('c65_rho10_L12r', (1e5, 3e4, 1e4, 3e3)), ('c74_rho10_L12r', (1e5, 1e4)), ('c75_rho10_L12r', (1e5, 1e4))]
    fo = os.path.join(W.OUT, 'vmax_test_results.jsonl'); M = 20000
    done = {json.loads(l)['key'] for l in open(fo)} if os.path.exists(fo) else set()
    for tag, vmaxes in runs:
        Z, Hh = W.load_set(tag); bas = W.basis(sorted(Z), Hh)
        for vmax in vmaxes:
            key = f'{tag}|{vmax:g}|{M}'
            if key in done: continue
            t0 = time.time(); E, c, nk = W.solve(bas, M, vmax)
            d = dict(key=key, tag=tag, vmax=vmax, M=M, N=int(bas.N), kept=nk, E0=float(E[0].real),
                     dE_keV=round((float(E[0].real) - W.EREF) * 1000, 2), E1=float(E[1].real), im=float(abs(E[0].imag)))
            for lab, start in (('val1', 10_000_000), ('val2', 50_000_000)):
                s = W.sig(bas, c, E[0].real, start, vmax, n=3000); d[lab] = {k: s[k] for k in ('all', 'rc02', 'median')}
            d['t'] = round(time.time() - t0, 1); print(json.dumps(d), flush=True)
            with open(fo, 'a') as f: f.write(json.dumps(d) + '\n')
    import he4par
    if he4par._POOL is not None:                     # terminate the workers explicitly before os._exit (else they are orphaned)
        for pr in list(he4par._POOL._processes.values()): pr.terminate()
    os._exit(0)


if __name__ == '__main__':
    main()
