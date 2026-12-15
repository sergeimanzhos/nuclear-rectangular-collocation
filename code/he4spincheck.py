"""Checks of he4spin.py (10 Dec 2026): spin-isospin algebra, antisymmetry, invariance, potential covariance, reduction of the
spatially symmetric component to the spinless basis, and E0 of the spinor vs the spinless calculation (Malfliet-Tjon V) on
the same points (small set). Usage: python he4spincheck.py [set=c54_V1e4w] [M=2500]"""
import sys, os, time, numpy as np, scipy.linalg as sla
def main():
    import he4, he4spin as S, he4vmax as W, he4sig as H, rc3
    tag = sys.argv[1] if len(sys.argv) > 1 else 'c54_V1e4w'; M = int(sys.argv[2]) if len(sys.argv) > 2 else 2500
    print('W dims: spin singlets', S.SPIN.shape, 'iso singlets', S.ISO.shape)
    print('U_P orthogonal in W:', f"{max(np.abs(U @ U.T - np.eye(4)).max() for U in S.UPW):.1e}")
    print('irrep ranks in W ([1^4] -> spatially sym, [2,2], [4] -> spatially antisym):',
          [int(round(np.trace(P))) for P in (S.P_A, S.P_M, S.P_S)], ' projector errors',
          f"{max(np.abs(P @ P - P).max() for P in (S.P_A, S.P_M, S.P_S)):.1e}", f"{np.abs(S.P_A + S.P_M + S.P_S - np.eye(4)).max():.1e}")
    Z, Hh = W.load_set(os.path.join(W.OUT, f'cdv_{tag}_final.json')); sym = W.basis(sorted(Z), Hh); bas = S.SpinCE(sym)
    print(f'set {tag}: N = {sym.N}, spinor functions {bas.nf}')
    X, r, V = H.pts(1, 40, 10.0, vmax=1e5); chi = bas(X)
    for k, p in enumerate(S.PERM4):
        if (p == np.arange(4)).sum() != 2: continue                                   # transpositions only
        err = np.abs(bas(X[:, p]) + np.einsum('ab,nbf->naf', S.UPW[k], chi)).max() / np.abs(chi).max()
        print('transposition', p, 'antisymmetry error', f'{err:.1e}')
    rng = np.random.default_rng(0); Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    print('rotation+translation invariance:', f"{np.abs(bas(X @ Rm.T + 1.3) - chi).max() / np.abs(chi).max():.1e}")
    for name, Vf in S.POT.items():
        V0 = Vf(r); err = 0
        for k, p in enumerate(S.PERM4):
            Vp = Vf(he4.dists(X[:, p])); err = max(err, np.abs(Vp - S.UPW[k] @ V0 @ S.UPW[k].T).max())
        print(name, 'V symmetric', f"{np.abs(V0 - V0.transpose(0, 2, 1)).max():.1e}", ' permutation covariance err', f'{err:.1e}')
    # spatially symmetric component = spinless basis: a^T chi_{j w} = (a.w) phi_j for the antisymmetric spin-isospin state a
    a = np.linalg.eigh(S.P_A)[1][:, -1]; phi = sym(r)
    proj = np.einsum('c,ncf->nf', a, chi).reshape(len(X), sym.N, 4)                  # (n, j, w)
    pred = np.einsum('nj,w->njw', phi, a)
    print('spatially symmetric component vs spinless basis:', f"{np.abs(proj - pred).max() / np.abs(pred).max():.1e}")
    # E0: spinor vs spinless, Malfliet-Tjon V, same M points (V_max 1e5, rho_max 10), thr 1e-13
    X, r, V = H.pts(1, M, 10.0, vmax=1e5); t0 = time.time()
    R0, K0 = he4.accumulate(sym, X, r, V, batch=max(sym.N, 1000)); E0s = rc3.solve_qr(R0, K0, 4, -35.0, 1e-13)
    t1 = time.time(); Bs, As = [], []
    for i in range(0, M, 200):
        B, (A,) = S.rows(bas, X[i:i + 200], r[i:i + 200], ['mtv']); Bs.append(B); As.append(A)
    B = np.vstack(Bs); A = np.vstack(As); Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    Esp = rc3.solve_qr(R, K, 6, -35.0, 1e-13); t2 = time.time()
    print(f"MT V, M = {M}: spinless E = {np.round(E0s[0].real, 6).tolist()} kept {E0s[2]}/{sym.N} ({t1 - t0:.0f} s)")
    print(f"             spinor   E = {np.round(Esp[0].real, 6).tolist()} kept {Esp[2]}/{bas.nf} ({t2 - t1:.0f} s)")
    print('symmetry fractions of the spinor ground state:', {k: round(v, 6) for k, v in S.sym_fractions(bas, X[:300], Esp[1][:, 0]).items()})
if __name__ == '__main__':
    main()
