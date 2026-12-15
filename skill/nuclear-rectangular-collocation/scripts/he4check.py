import numpy as np, he4, rc3
rng = np.random.default_rng(0); n = 30
X = he4.X_of_jacobi(rng.uniform(.5, 2.5, n), rng.uniform(.3, 2, n), rng.uniform(.3, 2, n), rng.uniform(-1, 1, n), rng.uniform(-1, 1, n), rng.uniform(0, 6.28, n))
print('CM at origin:', np.abs(X.mean(1)).max())
# 1. FD KEO vs analytic Laplacian of exp(-sum a_ij r_ij^2)
a = rng.uniform(0.1, 0.5, 6)
f = lambda Y: np.exp(-(he4.dists(Y) ** 2 @ a))[:, None]
F = f(X)[:, 0]; lap = 0
for i in range(4):
    g = np.zeros((n, 3)); s = 0
    for k, (p, q) in enumerate(he4.PAIRS):
        if i in (p, q):
            j = q if i == p else p; g += 2 * a[k] * (X[:, i] - X[:, j]); s += a[k]
    lap = lap + (g ** 2).sum(1) - 6 * s
ex = -0.5 * rc3.HB2M * F * lap; fd = he4.fd_T(f, X)[:, 0]
print(f'FD vs analytic KEO (4 bodies): max rel err {np.abs(fd - ex).max() / np.abs(ex).max():.1e}')
# 2. f(r12) radial check
g1 = lambda Y: np.exp(-0.7 * he4.dists(Y)[:, :1])
r = he4.dists(X)[:, 0]; ex2 = -rc3.HB2M * (0.49 - 2 * 0.7 / r) * np.exp(-0.7 * r)
print(f'f(r12) check: {np.abs(he4.fd_T(g1, X)[:, 0] - ex2).max() / np.abs(ex2).max():.1e}')
# 3. basis symmetry / invariance
bas = he4.CorrExp4([0.0, 0.5, 2.0]); B0 = bas(he4.dists(X)); print('N for list of 3 exponents:', bas.N)
err = max(np.abs(bas(he4.dists(X[:, p])) - B0).max() for p in he4.PERM4) / np.abs(B0).max()
Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]
print(f'permutation symmetry {err:.1e}; rotation+translation {np.abs(bas(he4.dists(X @ Rm.T + 0.8)) - B0).max() / np.abs(B0).max():.1e}')
for L in ([0.0, 0.3, 1.2, 3.5], [0.0, 0.3, 1.0, 2.5, 6.0]): print('list', L, '-> N =', he4.CorrExp4(L).N)
