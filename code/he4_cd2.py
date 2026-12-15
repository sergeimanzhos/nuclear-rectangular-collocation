"""4He (Malfliet-Tjon V) basis optimization for the workstation (22 Nov 2026), vibrational-skill procedure:
coordinate descent over every exponent of the centre-nucleon correlated-exponential lists (orbital list Z, correlation
list H with 0 always included): stage 2 x0.95 / x1.05 (sweeps until nothing is accepted, cap 5), stage 3 x0.99 / x1.01
(cap 8). The two trials of each step run in parallel (--procs 2). Objective: sigma (|psi|^2-weighted std of E_L,
quadrature weights; he4sig.py) on an optimization set (R2 start 3e7, --nopt points, same rho_max) + penalties
(complex E0; E0 above the 3H+n threshold -8.2529 MeV or below -40 MeV; E1 below the threshold).
Resumable: every trial is cached in he4/preliminary/cd_<tag>.jsonl (a rerun fast-forwards); the best set so far is always in
he4/preliminary/cd_<tag>_best.json, the final one in he4/preliminary/cd_<tag>_final.json.
Example:  python he4_cd2.py --tag c64_rho10 --Z 0.40,0.60,0.90,1.35,2.2,3.8 --H 0.3,0.9,2.6 --rho 10 --M 9000"""
import os, sys, json, time, argparse
def parse():
    a = argparse.ArgumentParser()
    a.add_argument('--tag', required=True); a.add_argument('--Z', required=True); a.add_argument('--H', required=True)
    a.add_argument('--rho', type=float, default=10.0); a.add_argument('--M', type=int, required=True)
    a.add_argument('--nopt', type=int, default=3000); a.add_argument('--procs', type=int, default=2)
    a.add_argument('--hours', type=float, default=1e6)
    a.add_argument('--lammax', type=float, default=0.0, help='drop combinations with za+zb+zd+3eta > lammax (0 = no cap)')
    a.add_argument('--crit', default='sigma', choices=['sigma', 'sigma_rc02'], help='objective: sigma (all points) or sigma over r_ij >= 0.2 fm')
    return a.parse_args()
_PTS = {}
def _points(rho, M, nopt):
    import he4sig as H
    k = (rho, M, nopt)
    if k not in _PTS: _PTS[k] = (H.pts(1, M, rho), H.pts(30_000_000, nopt, rho))
    return _PTS[k]
def evaluate(p, nz, rho, M, nopt, tag, lam=0.0, crit='sigma'):
    import numpy as np, he4bases as hb, he4sig as H
    Z = sorted(p[:nz]); Hh = [0.0] + sorted(p[nz:]); key = [round(x, 5) for x in p]
    if len(set(np.round(Z, 4))) < nz or len(set(np.round(Hh, 4))) < len(Hh): return dict(key=key, obj=1e9, note='duplicate exponent')
    try:
        (X, r, V), (Xo, ro, Vo) = _points(rho, M, nopt)
        bas = hb.centre_basis(Z, Hh, lammax=lam or None)
        if bas.N < 20: return dict(key=key, obj=1e9, note=f'only {bas.N} functions under the Lambda cap')
        d = H.evaluate(bas, X, r, V, Xo, ro, Vo, rho, label=f'cd {tag}', extra=dict(Z=Z, H=Hh, lammax=lam))
        pen = (100 if d['im'] > 1e-6 or d['E0'] > -8.2529 or d['E0'] < -40 else 0) + (10 if d['E1'] < -8.2529 - 0.05 else 0)
        return dict(key=key, obj=d[crit] + pen, E0=d['E0'], dE_keV=d['dE_keV'], E1=d['E1'], sigma=d['sigma'], sigma_rc02=d['sigma_rc02'], kept=d['kept'], R=d['R'],
                    median=d['median'], N=d['N'], t=d['t'], Z=Z, H=Hh)
    except Exception as ex: return dict(key=key, obj=1e9, error=str(ex)[:160])
def main():
    import he4sig as H
    from concurrent.futures import ProcessPoolExecutor
    A = parse(); Z0 = [float(x) for x in A.Z.split(',')]; H0 = [float(x) for x in A.H.split(',') if float(x) > 0]; nz = len(Z0)
    os.makedirs(H.OUT, exist_ok=True); F = os.path.join(H.OUT, f'cd_{A.tag}.jsonl'); cache = {}; t0 = time.time()
    if os.path.exists(F):
        for l in open(F): d = json.loads(l); cache[tuple(d['key'])] = d
    pool = ProcessPoolExecutor(max_workers=A.procs) if A.procs > 1 else None
    def put(d):
        cache[tuple(d['key'])] = d; open(F, 'a').write(json.dumps(d) + '\n')
        b = min(cache.values(), key=lambda x: x['obj'])
        json.dump(dict(tag=A.tag, rho=A.rho, M=A.M, nopt=A.nopt, lammax=A.lammax, crit=A.crit, ntrials=len(cache), best=b), open(os.path.join(H.OUT, f'cd_{A.tag}_best.json'), 'w'), indent=1)
    def run(ps):
        todo = [p for p in ps if tuple(round(x, 5) for x in p) not in cache]
        if time.time() - t0 > A.hours * 3600: raise TimeoutError
        if todo:
            res = list(pool.map(evaluate, todo, [nz] * len(todo), [A.rho] * len(todo), [A.M] * len(todo), [A.nopt] * len(todo), [A.tag] * len(todo),
                                [A.lammax] * len(todo), [A.crit] * len(todo))) if pool \
                else [evaluate(p, nz, A.rho, A.M, A.nopt, A.tag, A.lammax, A.crit) for p in todo]
            for d in res: put(d); print(f"{A.tag}: trial {len(cache)} sigma {d['obj']:.4g} E0 {d.get('E0')} ({time.time()-t0:.0f}s)", flush=True)
        return [cache[tuple(round(x, 5) for x in p)]['obj'] for p in ps]
    p = Z0 + H0; obj = run([p])[0]
    try:
        for step, cap in ((0.05, 5), (0.01, 8)):
            for sweep in range(cap):
                moved = False
                for k in range(len(p)):
                    trials = []
                    for f in (1 - step, 1 + step):
                        tr = list(p); tr[k] *= f
                        if 0.05 <= tr[k] <= 20: trials.append(tr)
                    if not trials: continue
                    objs = run(trials); j = min(range(len(trials)), key=lambda i: objs[i])
                    if objs[j] < obj: p, obj, moved = trials[j], objs[j], True
                if not moved: break
        best = cache[tuple(round(x, 5) for x in p)]
        json.dump(dict(tag=A.tag, rho=A.rho, M=A.M, nopt=A.nopt, lammax=A.lammax, crit=A.crit, ntrials=len(cache), best=best), open(os.path.join(H.OUT, f'cd_{A.tag}_final.json'), 'w'), indent=1)
        print('DONE', A.tag, json.dumps(best), flush=True)
    except TimeoutError:
        print('STOPPED (time limit)', A.tag, flush=True)
    if pool: pool.shutdown()
if __name__ == '__main__':
    main()
