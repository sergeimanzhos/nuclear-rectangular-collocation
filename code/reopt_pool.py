"""Re-optimize the exponents of the N-function subset selected from the 7 x 4, l <= LMAX pool (as nred.reopt for l <= 1:
Nelder-Mead on sigma, M = 3000, keep which exponents each function uses), in resumable chunks restarted from the best point.
Usage: python reopt_pool.py LMAX N MAXEVALS_TOTAL SECONDS   -> writes triton/reduced_basis/reopt_7x4l<L>_N<N>_val.json when done"""
import os, sys, json, time, numpy as np
os.environ['TRIOPT_PROCS'] = '0'; os.environ.setdefault('TRIOPT_NOPT', '10000')
import nred, triopt as T, trigrow
L, N, total, budget = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]); t0 = time.time()
tag = f'reopt_7x4l{L}_N{N}' + ('_nopt10k' if L == 1 else '')
if L == 1:      # l <= 1 subsets come from the workstation pruning (nred format)
    terms = np.array([c for c in json.load(open(os.path.join(nred.OUTROOT, 'prune_7x4l1', 'summary.json'))) if c['N'] == N][0]['terms'])
else:
    terms = np.array(json.load(open(os.path.join(nred.OUTROOT, f'prune_7x4l{L}', 'state.json')))['checks'][str(N)])
z = sorted(set(terms[:, 0]) | set(terms[:, 1])); e = sorted(set(terms[:, 2])); ez = [x for x in e if x > 0]
ia = [z.index(a) for a in terms[:, 0]]; ib = [z.index(b) for b in terms[:, 1]]; ic = [e.index(c) for c in terms[:, 2]]
def build(p):
    zz = list(p[:len(z)]); it = iter(p[len(z):]); ee = [0.0 if x == 0 else next(it) for x in e]
    return np.stack([[zz[i] for i in ia], [zz[i] for i in ib], [ee[i] for i in ic], terms[:, 3]], 1)
def done():
    L_ = [json.loads(l) for l in open(T.LOG)] if os.path.exists(T.LOG) else []
    return [x for x in L_ if x.get('task') == tag and 'params' in x]
while True:
    mine = done(); n = len(mine)
    if n >= total or time.time() - t0 > budget - 30: break
    p0 = min(mine, key=lambda x: x['obj'])['params'] if mine else z + ez
    est = max(1.0, np.mean([x['t'] for x in mine[-20:]])) if mine else 2.0
    chunk = int(min(total - n, max(10, (budget - 30 - (time.time() - t0)) / (est + 0.2))))
    if chunk < 10: chunk = max(1, min(total - n, 10))
    trigrow.nm(lambda p: T.eval_r(nred.CET(build(p)), 3000), p0, tag, chunk, step=0.1 if not mine else 0.05)
mine = done(); b = min(mine, key=lambda x: x['obj'])
if len(mine) >= total:
    v = nred.validate(build(b['params']), None, 3000)
    json.dump(dict(N=N, lmax=L, params=b['params'], terms=build(b['params']).tolist(), nevals=len(mine), val={str(m): d for m, d in v.items()}),
              open(os.path.join(nred.OUTROOT, f'{tag}_val.json'), 'w'), indent=1)  # nopt10k suffix for l<=1
    print(f'DONE l<={L} N={N}:', {m: (round(d['E0'], 5), d['dE_keV'], d['sigma_val']) for m, d in v.items()}, flush=True)
else:
    print(f'PARTIAL l<={L} N={N}: {len(mine)}/{total} evaluations, best obj {b["obj"]:.4f} E0 {b.get("E0")}', flush=True)
