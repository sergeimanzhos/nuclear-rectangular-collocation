import numpy as np, rc3, slater3 as s3
rng = np.random.default_rng(0)
X = rc3.X_of_shape(rng.uniform(.3, 3, 40), rng.uniform(.3, 3, 40), rng.uniform(-1, 1, 40))
X = np.einsum('nij,nkj->nki', s3.quat_rot(rng.uniform(size=(40, 3))), X)
bas = s3.SlaterBasis([0.4, 1.0], lmax=2)
# 1. single orbital o(r2-r1): FD KEO vs analytic -(hb2m)(zeta^2 - 2 zeta/r - l(l+1)/r^2) o
for k in range(bas.norb):
    f = lambda Y: bas.orbitals(Y.reshape(-1, 3, 3)[:, 1] - Y.reshape(-1, 3, 3)[:, 0])[:, k:k + 1]
    v = X[:, 1] - X[:, 0]; r = np.linalg.norm(v, axis=1); z = bas.z[k // bas.nang]; l = bas.ls[k % bas.nang]
    ex = -rc3.HB2M * (z * z - 2 * z / r - l * (l + 1) / r ** 2) * f(X)[:, 0]
    fd = rc3.fd_T(f, X)[:, 0]; err = np.abs(fd - ex).max() / np.abs(ex).max()
    if k % 9 in (0, 1, 4, 8): print(f'orbital zeta={z} l={l}: FD vs analytic KEO, max rel err {err:.1e}')
# 2. permutation symmetry and translation invariance of the symmetrized products
B0 = bas(X)
for p in s3.PERM3: assert np.abs(bas(X[:, p]) - B0).max() < 1e-12 * np.abs(B0).max()
print('permutation symmetry: ok;  translation:', f'{np.abs(bas(X + 1.7) - B0).max() / np.abs(B0).max():.1e}')
Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]; Rm *= np.sign(np.linalg.det(Rm))
print('rotation changes the functions (space-fixed Ylm), rel. change', f'{np.abs(bas(X @ Rm.T) - B0).max() / np.abs(B0).max():.2f}')
print('N basis functions for 2 zetas, lmax=2:', bas.N)
