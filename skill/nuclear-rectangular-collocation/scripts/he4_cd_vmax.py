"""4He re-optimization at V_max = 1e4 MeV with the PLAIN sigma on 10 000 optimization points (23 Nov 2026).
Coordinate descent x0.95/x1.05 then x0.99/x1.01 (vibrational skill, stages 2-3); the two trials of a step in parallel
(--procs 2). Lambda <= 12 fm^-1, rho_max 10 fm (env RHOMAX), SVD threshold 1e-13. Warm start from a workstation set.
Resumable: every trial in he4_vmax/cdv_<tag>.jsonl; best so far cdv_<tag>_best.json; final cdv_<tag>_final.json.
Example: python he4_cd_vmax.py --tag c65_V1e4 --start c65_rho10_L12r --M 11000 --vmax 1e4 --nopt 10000 --procs 2"""
import os, sys, json, time, argparse
def trial(p, nz, M, vmax, nopt, crit='all'):
    import numpy as np, he4vmax as W
    Z = sorted(p[:nz]); Hh = [0.0] + sorted(p[nz:]); key = [round(x, 5) for x in p]; t0 = time.time()
    if len(set(np.round(Z, 4))) < nz or len(set(np.round(Hh, 4))) < len(Hh): return dict(key=key, obj=1e9, note='duplicate')
    try:
        bas = W.basis(Z, Hh); E, c, nk = W.solve(bas, M, vmax); E0 = E[0].real; s = W.sig(bas, c, E0, 30_000_000, vmax, nopt)
        pen = (100 if abs(E[0].imag) > 1e-6 or E0 > -8.2529 or E0 < -40 else 0) + (10 if E[1].real < -8.2529 - 0.05 else 0)
        return dict(key=key, obj=s[crit] + pen, crit=crit, sigma=s['all'], sigma_rc02=s['rc02'], median=s['median'], win10=s['win10'], del10=s['del10'],
                    capw10=s['capw10'], wmad=s['wmad'], trim02=s['trim02'], ntrim02=s['ntrim02'], E0=E0, dE_keV=round(1000 * (E0 - W.EREF), 2),
                    E1=float(E[1].real), N=bas.N, kept=nk, Z=Z, H=Hh, t=round(time.time() - t0))
    except Exception as ex: return dict(key=key, obj=1e9, error=str(ex)[:160])
def main():
    import numpy as np, he4vmax as W
    from concurrent.futures import ProcessPoolExecutor
    a = argparse.ArgumentParser(); a.add_argument('--tag', required=True); a.add_argument('--start', required=True); a.add_argument('--M', type=int, required=True)
    a.add_argument('--vmax', type=float, default=1e4); a.add_argument('--nopt', type=int, default=10000); a.add_argument('--procs', type=int, default=2)
    a.add_argument('--crit', default='all', choices=['all', 'rc02', 'median', 'win10', 'del10', 'trim02'])   # workstation 23 Nov
    A = a.parse_args(); Z0, Hf = W.load_set(A.start); H0 = [h for h in Hf if h > 0]; nz = len(Z0)
    F = os.path.join(W.OUT, f'cdv_{A.tag}.jsonl'); cache = {}
    if os.path.exists(F):
        for l in open(F): d = json.loads(l); cache[tuple(d['key'])] = d
    pool = ProcessPoolExecutor(max_workers=A.procs) if A.procs > 1 else None
    def run(ps):
        todo = [p for p in ps if tuple(round(x, 5) for x in p) not in cache]
        if todo:
            args = ([nz] * len(todo), [A.M] * len(todo), [A.vmax] * len(todo), [A.nopt] * len(todo), [A.crit] * len(todo))
            res = list(pool.map(trial, todo, *args)) if pool else [trial(p, nz, A.M, A.vmax, A.nopt, A.crit) for p in todo]
            for d in res:
                cache[tuple(d['key'])] = d; open(F, 'a').write(json.dumps(d) + '\n')
                print(f"{A.tag} trial {len(cache)}: obj {d['obj']:.4g} win10 {d.get('win10')} sigma {d.get('sigma', d['obj']):.4g} E0 {d.get('E0')} dE {d.get('dE_keV')} E1 {d.get('E1')} kept {d.get('kept')}/{d.get('N')} ({d.get('t')}s)", flush=True)
            b = min(cache.values(), key=lambda x: x['obj'])
            json.dump(dict(tag=A.tag, M=A.M, vmax=A.vmax, nopt=A.nopt, crit=A.crit, ntrials=len(cache), best=b), open(os.path.join(W.OUT, f'cdv_{A.tag}_best.json'), 'w'), indent=1)
        return [cache[tuple(round(x, 5) for x in p)]['obj'] for p in ps]
    p = list(Z0) + H0; obj = run([p])[0]
    for step, cap in ((0.05, 5), (0.01, 8)):
        for sw in range(cap):
            moved = False
            for k in range(len(p)):
                trs = []
                for f in (1 - step, 1 + step):
                    tr = list(p); tr[k] *= f
                    if 0.05 <= tr[k] <= 20: trs.append(tr)
                o = run(trs); j = int(np.argmin(o))
                if o[j] < obj: p, obj, moved = trs[j], o[j], True
            if not moved: break
    json.dump(dict(tag=A.tag, M=A.M, vmax=A.vmax, nopt=A.nopt, crit=A.crit, ntrials=len(cache), best=cache[tuple(round(x, 5) for x in p)]), open(os.path.join(W.OUT, f'cdv_{A.tag}_final.json'), 'w'), indent=1)
    print('DONE', A.tag, flush=True)
    # workstation 23 Nov: with HE4_PROCS > 1 each trial worker owns a he4par pool and pool.shutdown() hung after DONE
    # (all results already written); exit hard so the job's processes and cores are released.
    os._exit(0)
if __name__ == '__main__':
    main()
