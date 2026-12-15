"""Test (24 Nov 2026, workstation): fit points from the full shape space (he4.sample, all 24 permutation copies, R2 low discrepancy
lost after folding) vs R2 points restricted to a symmetry-unique zone of S4.
Unique zone: the labelling in which r01 is the smallest of the six distances and r02 the smallest of the four cross distances
(r02, r03, r12, r13). Every generic configuration has exactly one such labelling (6 choices of the closest pair x 4 = 24).
Points: same R2 sequence, Jacobi box, acceptance and cuts as he4.sample, plus the zone condition (an indicator restriction of a
low-discrepancy set keeps it low-discrepancy inside the zone).
For each set: fit at V_max 1e5 (protocol favoured on 23 Nov), M = 10 000 / 20 000 / 40 000, rho_max 10 / 12 / 14; thr 1e-13 and 1e-14;
sigma_w etc. on the standard validation stream (R2 start 1e7, 10 000 points, V_max 1e4; identical for both samplers).
Output he4_vmax/symzone_<tag>.json (resumable).
Usage: python he4_symzone_test.py --set ..\\he4_vmax\\cdv_c75_V1e4w_final.json --tag c75_V1e4w"""
import os, sys, json, time, argparse
import numpy as np

def sample_zone(start, n, vmax=1e5, vmin=-400.0, p=0.25, kw=0.3, rhomax=10.0, rmin=0.02, chunk=200000):
    import he4, rc3
    am, bm, cm = np.sqrt(2) * rhomax, np.sqrt(1.5) * rhomax, np.sqrt(4 / 3) * rhomax; out = []; i = start; got = 0; tried = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 7); i += chunk; tried += chunk
        X = he4.X_of_jacobi(u[:, 0] * am, u[:, 1] * bm, u[:, 2] * cm, 2 * u[:, 3] - 1, 2 * u[:, 4] - 1, 2 * np.pi * u[:, 5])
        r = he4.dists(X); rho = he4.hyperrho(r)
        ok = (r.min(1) > rmin) & (rho <= rhomax) & (r[:, 0] <= r.min(1)) & (r[:, 1] <= r[:, 1:5].min(1))   # zone condition
        V = np.full(len(X), np.inf); V[ok] = he4.V_mtv(r[ok]); ok &= V <= vmax
        g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p; ok &= u[:, 6] <= g * np.exp(-2 * kw * rho)
        out.append((X[ok], r[ok], V[ok])); got += ok.sum()
    res = tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3)); return res, tried


WCAP = 350.0   # cap of the matched-density weight (~99.9 % quantile at rho_max 10; ~2 % of the weight above it)
def jacobi_lengths(X):
    a = np.linalg.norm(X[:, 1] - X[:, 0], axis=1); b = np.linalg.norm(X[:, 2] - (X[:, 0] + X[:, 1]) / 2, axis=1)
    c = np.linalg.norm(X[:, 3] - X[:, :3].mean(1), axis=1); return a, b, c
def match_weight(X):
    """folded density of the full sampler / density of the zone sampler at zone points: (abc)^2 sum_P (a_P b_P c_P)^-2 (>= 2)"""
    import he4
    a, b, c = jacobi_lengths(X); S = 0.0
    for P in he4.PERM4:
        aP, bP, cP = jacobi_lengths(X[:, P]); S = S + (aP * bP * cP) ** -2.0
    return (a * b * c) ** 2 * S
def _zone_block(args):
    """matched-density zone sampling of R2 indices [i0, i0 + n): same as sample_zone, with the acceptance multiplied by min(w/WCAP, 1)"""
    import he4, rc3
    i0, n, rhomax, vmax, vmin, p, kw, rmin = args
    am, bm, cm = np.sqrt(2) * rhomax, np.sqrt(1.5) * rhomax, np.sqrt(4 / 3) * rhomax
    u = rc3.r2seq(np.arange(i0, i0 + n), 7)
    X = he4.X_of_jacobi(u[:, 0] * am, u[:, 1] * bm, u[:, 2] * cm, 2 * u[:, 3] - 1, 2 * u[:, 4] - 1, 2 * np.pi * u[:, 5])
    r = he4.dists(X); rho = he4.hyperrho(r)
    ok = (r.min(1) > rmin) & (rho <= rhomax) & (r[:, 0] <= r.min(1)) & (r[:, 1] <= r[:, 1:5].min(1))
    X, r, rho, u = X[ok], r[ok], rho[ok], u[ok]; V = he4.V_mtv(r); ok = V <= vmax
    g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p * np.exp(-2 * kw * rho)
    w = np.zeros(len(X)); w[ok] = match_weight(X[ok]); ok &= u[:, 6] <= g * np.minimum(w / WCAP, 1.0)
    return X[ok], r[ok], V[ok]
def sample_zone_matched(start, n, vmax=1e5, vmin=-400.0, p=0.25, kw=0.3, rhomax=10.0, rmin=0.02, block=2_000_000):
    import he4par
    out = []; got = 0; i = start; tried = 0; P = max(he4par.nprocs(), 1)
    while got < n:
        args = [(i + k * block, block, rhomax, vmax, vmin, p, kw, rmin) for k in range(P)]; i += P * block; tried += P * block
        res = list(he4par._pool().map(_zone_block, args)) if P > 1 else [_zone_block(a) for a in args]
        for X, r, V in res: out.append((X, r, V)); got += len(X)
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3)), tried

def check_zone(nchk=2000):
    """each random configuration must have exactly one of the 24 labellings in the zone"""
    import he4
    rng = np.random.default_rng(1); X = rng.normal(size=(nchk, 4, 3)); cnt = np.zeros(nchk, int)
    for P in he4.PERM4:
        r = he4.dists(X[:, P]); cnt += (r[:, 0] <= r.min(1)) & (r[:, 1] <= r[:, 1:5].min(1))
    return int((cnt == 1).sum()), nchk

def main():
    import he4vmax as W, he4sig as H, he4par, rc3
    a = argparse.ArgumentParser(); a.add_argument('--set', required=True); a.add_argument('--tag', required=True)
    a.add_argument('--Ms', default='10000,20000,40000'); a.add_argument('--rhos', default='10,12,14'); a.add_argument('--samplers', default='full,zone')
    a.add_argument('--make-points', action='store_true'); A = a.parse_args()
    if A.make_points:   # generate and save matched-density zone points (V_max 1e5) for each rho_max in --rhos
        import he4vmax as W
        for rho in [float(x) for x in A.rhos.split(',')]:
            t0 = time.time(); (X, r, V), tried = sample_zone_matched(1, max(int(x) for x in A.Ms.split(',')), vmax=1e5, rhomax=rho)
            np.savez(os.path.join(W.OUT, f'zonem_pts_rho{rho:g}.npz'), X=X, r=r, V=V, tried=tried)
            print(f'zonem points rho {rho:g}: {len(X)} from {tried} candidates in {time.time() - t0:.0f} s', flush=True)
        return
    ok1, n1 = check_zone(); print(f'zone check: {ok1}/{n1} configurations have exactly one labelling in the zone', flush=True)
    assert ok1 == n1
    Z, Hh = W.load_set(A.set); bas = W.basis(sorted(Z), Hh); Ms = sorted(int(x) for x in A.Ms.split(','))
    fo = os.path.join(W.OUT, f'symzone_{A.tag}.json'); out = json.load(open(fo)) if os.path.exists(fo) else []
    done = {(d['sampler'], d['rho'], d['M']) for d in out}
    for smp in A.samplers.split(','):
        for rho in [float(x) for x in A.rhos.split(',')]:
            if all((smp, rho, M) in done for M in Ms): continue
            W.RHO = rho; t0 = time.time()
            if smp == 'full': (X, r, V), tried = H.pts(1, Ms[-1], rho, vmax=1e5), None
            elif smp == 'zone': (X, r, V), tried = sample_zone(1, Ms[-1], vmax=1e5, rhomax=rho)
            else:   # 'zonem': matched density; points generated once per rho_max (--make-points) and shared by all sets
                z = np.load(os.path.join(W.OUT, f'zonem_pts_rho{rho:g}.npz')); X, r, V, tried = z['X'][:Ms[-1]], z['r'][:Ms[-1]], z['V'][:Ms[-1]], int(z['tried'])
            ts = time.time() - t0; R = K = None; n0 = 0
            for M in Ms:
                R, K = he4par.accumulate(bas, X[n0:M], r[n0:M], V[n0:M], R, K); n0 = M
                if (smp, rho, M) in done: continue
                d = dict(sampler=smp, rho=rho, M=M, N=bas.N, vmax_fit=1e5, vmax_val=1e4, t_sample=round(ts), tried=tried,
                         rmin_fit=float(r[:M].min()), a_med=float(np.median(r[:M, 0])))
                for thr in (1e-13, 1e-14):
                    E, C, nk, _ = rc3.solve_qr(R, K, 4, -35.0, thr); d[f'E0_{thr:.0e}'] = float(E[0].real); d[f'E1_{thr:.0e}'] = float(E[1].real); d[f'kept_{thr:.0e}'] = int(nk)
                    if thr == 1e-13: c = C[:, 0]; E0 = E[0].real
                d['val'] = W.sig(bas, c, E0, 10_000_000, 1e4, 10000); out.append(d); json.dump(out, open(fo, 'w'), indent=1)
                print(f"{A.tag} {smp:4s} rho {rho:g} M {M}: dE {1000 * (E0 - W.EREF):+.2f} keV (1e-14 {1000 * (d['E0_1e-14'] - W.EREF):+.2f}) "
                      f"E1 {d['E1_1e-13']:.3f} kept {d['kept_1e-13']}/{bas.N} sigma_w {d['val']['win10']:.4f} (sampling {ts:.0f} s)", flush=True)

if __name__ == '__main__':
    main()
