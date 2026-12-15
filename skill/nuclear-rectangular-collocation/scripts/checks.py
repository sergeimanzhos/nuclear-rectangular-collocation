import numpy as np, rc3
rng = np.random.default_rng(0)
X = rc3.X_of_shape(rng.uniform(0.5, 3, 40), rng.uniform(0.3, 3, 40), rng.uniform(-1, 1, 40))
# 1. FD vs analytic Laplacian of a correlated Gaussian exp(-sum a_ij r_ij^2)
a = {(0, 1): 0.3, (0, 2): 0.5, (1, 2): 0.2}
def f(Y):
    r = rc3.dists(Y); return np.exp(-(0.3 * r[:, 0]**2 + 0.5 * r[:, 1]**2 + 0.2 * r[:, 2]**2))[:, None]
def Tf_exact(Y):
    lap = 0; F = f(Y)[:, 0]
    for i in range(3):
        g = np.zeros((len(Y), 3)); s = 0
        for j in range(3):
            if i == j: continue
            aij = a[tuple(sorted((i, j)))]; g += 2 * aij * (Y[:, i] - Y[:, j]); s += aij
        lap = lap + (g**2).sum(1) - 6 * s
    return -0.5 * rc3.HB2M * F * lap
ex = Tf_exact(X)
for h in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4):
    fd = rc3.fd_T(f, X, h)[:, 0]; print(f'1. corr. Gaussian  h={h:g}: max rel err {np.max(np.abs(fd-ex))/np.max(np.abs(ex)):.1e}')
# 2. log-Gaussian of one distance vs -(hb2m)(f''+2f'/r)
b = 0.3
def g1(Y): r = rc3.dists(Y)[:, 0]; return np.exp(-np.log(r)**2 / (2*b*b))[:, None]
r = rc3.dists(X)[:, 0]; s = np.log(r); G = np.exp(-s**2/(2*b*b))
d1 = -s/(b*b*r)*G; d2 = G*((s/(b*b*r))**2 + (s-1)/(b*b*r*r))
ex2 = -rc3.HB2M*(d2 + 2*d1/r); fd2 = rc3.fd_T(g1, X)[:, 0]
print(f'2. f(r12) exact-KEO check: max rel err {np.max(np.abs(fd2-ex2))/np.max(np.abs(ex2)):.1e}')
# 3. designer: (T+V) psi0 = E0 psi0 via FD
D = rc3.Designer(); ps = lambda Y: D.psi(rc3.dists(Y))[:, None]
res = rc3.fd_T(ps, X)[:, 0] + D.VX(X) * ps(X)[:, 0] - D.E0 * ps(X)[:, 0]
print(f'3. designer (T+V-E0)psi0 / |V psi0|: {np.max(np.abs(res))/np.max(np.abs(D.VX(X)*ps(X)[:,0])):.1e}')
# 4. invariance of the symmetrized basis under permutation, rotation, translation
C = rc3.dists(rc3.X_of_shape(rng.uniform(0.7, 2, 50), rng.uniform(0.5, 2, 50), rng.uniform(-1, 1, 50)))
bas = rc3.Basis(C, 0.3); B0 = bas(rc3.dists(X))
Rm = np.linalg.qr(rng.normal(size=(3, 3)))[0]
Xp = X[:, [2, 0, 1]] @ Rm.T + np.array([1.0, -2.0, 0.5])
print(f'4. basis invariance (perm+rot+transl): {np.max(np.abs(bas(rc3.dists(Xp))-B0))/np.max(B0):.1e}')
