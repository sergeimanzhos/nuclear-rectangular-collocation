import numpy as np, rc3, spin3 as s3
print('W dims: spin doublets', s3.SPIN.shape, 'iso', s3.ISO.shape)
print('U_P orthogonal in W:', max(np.abs(U @ U.T - np.eye(4)).max() for U in s3.UPW))
fixed = [int((p == np.arange(3)).sum()) for p in s3.PERM3]; chiE = {3: 2, 1: 0, 0: -1}
Pa = sum(s * U for s, U in zip(s3.SGN, s3.UPW)) / 6; Ps = sum(s3.UPW) / 6; Pm = sum(chiE[f] * U for f, U in zip(fixed, s3.UPW)) / 3
print('irrep ranks in W (anti, sym, mixed):', [int(round(np.trace(P))) for P in (Pa, Ps, Pm)])
rng = np.random.default_rng(0)
X = rc3.X_of_shape(rng.uniform(.5, 3, 30), rng.uniform(.3, 3, 30), rng.uniform(-1, 1, 30))
C = rc3.dists(X[:10]) + 0.2
bas = s3.SpinBasis(C, 0.5, 0.2); chi = bas(X)
for k, p in enumerate(s3.PERM3):
    if sorted(p) == list(p) or (p == np.arange(3)).sum() != 1: continue      # transpositions only
    err = np.abs(bas(X[:, p]) + np.einsum('ab,nbf->naf', s3.UPW[k], chi)).max() / np.abs(chi).max()
    print('transposition', p, 'antisymmetry error', f'{err:.1e}')
# rotation/translation invariance
Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]
print('rotation+translation invariance:', np.abs(bas(X @ Rm.T + 1.3) - chi).max() / np.abs(chi).max())
# numerical rank of the 4N functions
print('rank of', bas.nf, 'functions on', len(X), 'pts x 4:', np.linalg.matrix_rank(chi.reshape(-1, bas.nf), 1e-10))
# potential covariance: V(X o P) = U_P V(X) U_P^T  (perm8 composes in reverse order)
for name, Vf in s3.POT.items():
    V0 = Vf(rc3.dists(X)); err = 0
    for k, p in enumerate(s3.PERM3):
        Vp = Vf(rc3.dists(X[:, p])); err = max(err, np.abs(Vp - s3.UPW[k] @ V0 @ s3.UPW[k].T).max())
    print(name, 'V symmetric', np.abs(V0 - V0.transpose(0, 2, 1)).max(), ' permutation covariance err', f'{err:.1e}')
print('sigma.sigma eigenvalues in W (pair 12):', np.round(np.linalg.eigvalsh(s3.SIGW[0]), 6))
