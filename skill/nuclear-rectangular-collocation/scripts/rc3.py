"""Rectangular collocation for 3 nucleons (spatially symmetric L=0 states), units fm and MeV.

Exact KEO: T = -(hb2m/2) sum_{i=1..9} d^2/dx_i^2 applied by 5-point Cartesian finite differences
to basis functions of the interparticle distances (translation/rotation invariant -> CM drops out).
Basis: Gaussians in s_ij = ln(r_ij / r0) (coord='log') or in r_ij (coord='lin'),
symmetrized over the 6 permutations of (r12, r13, r23) = all nucleon permutations.
Points: R2 quasi-random in shape space (r12, |xi2|, cos theta) with acceptance w = g(V) h(rho).
"""
import numpy as np, numexpr as ne, itertools, scipy.linalg as sla
from scipy.sparse.linalg import eigs, LinearOperator

HB2M = 41.47                                   # hbar^2/m, MeV fm^2
FDW = np.array([-1, 16, -30, 16, -1]) / 12.0; FDS = np.array([-2, -1, 0, 1, 2])
PERMS = np.array(list(itertools.permutations(range(3))))

def r2seq(idx, d):
    g = 2.0
    for _ in range(100): g = (1 + g) ** (1 / (d + 1))
    a = (1 / g) ** np.arange(1, d + 1); return (0.5 + np.outer(np.asarray(idx, float), a)) % 1.0

# ---------------- geometry ----------------
def X_of_shape(x, y, ct):
    """Cartesian geometry (n,3,3), CM at origin: r12 = x along e_x, nucleon 3 at y from the 12 midpoint at angle theta."""
    n = len(x); st = np.sqrt(np.clip(1 - ct ** 2, 0, None)); X = np.zeros((n, 3, 3))
    X[:, 0, 0] = -x / 2; X[:, 1, 0] = x / 2; X[:, 2, 0] = y * ct; X[:, 2, 1] = y * st
    X -= X.mean(1, keepdims=True)
    # generic orientation (avoids special alignment of FD axes; result is invariant anyway)
    ang = 0.37; c, s = np.cos(ang), np.sin(ang)
    R = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return X @ R.T
def dists(X):
    X = X.reshape(-1, 3, 3)
    return np.stack([np.linalg.norm(X[:, 0] - X[:, 1], axis=1), np.linalg.norm(X[:, 0] - X[:, 2], axis=1),
                     np.linalg.norm(X[:, 1] - X[:, 2], axis=1)], 1)
def hyperrho(r): return np.sqrt((r ** 2).sum(1) / 3)

# ---------------- potentials (functions of the distance array (n,3)) ----------------
def V_mtv(r):
    return ((1458.05 * np.exp(-3.11 * r) - 578.09 * np.exp(-1.55 * r)) / r).sum(1)

class Designer:
    """Exactly solvable test: psi0 = prod_pairs exp(u(r_ij)), u = ln(1-exp(-(r/c)^2)) - kap r;
    V = E0 + (hb2m/2) sum_i [lap_i ln psi + |grad_i ln psi|^2]  =>  (T+V) psi0 = E0 psi0, psi0 > 0 (ground state)."""
    def __init__(s, c=0.65, kap=0.45, E0=-8.0): s.c, s.kap, s.E0 = c, kap, E0
    def u(s, r):
        z = (r / s.c) ** 2; return np.log(-np.expm1(-z)) - s.kap * r
    def du(s, r):
        z = (r / s.c) ** 2; g = 1 / np.expm1(z)
        d1 = 2 * r / s.c ** 2 * g - s.kap
        d2 = 2 / s.c ** 2 * g - (2 * r / s.c ** 2) ** 2 * np.exp(z) * g ** 2
        return d1, d2
    def psi(s, r): return np.exp(s.u(r).sum(1))
    def VX(s, X):
        X = X.reshape(-1, 3, 3); tot = 0
        pairs = [(0, 1), (0, 2), (1, 2)]; grad = np.zeros_like(X)
        for (i, j) in pairs:
            d = X[:, i] - X[:, j]; r = np.linalg.norm(d, axis=1); d1, d2 = s.du(r)
            tot = tot + 2 * (d2 + 2 * d1 / r)               # lap of u(r_ij) w.r.t. particle i and j
            e = d / r[:, None] * d1[:, None]; grad[:, i] += e; grad[:, j] -= e
        tot = tot + (grad ** 2).sum((1, 2))
        return s.E0 + 0.5 * HB2M * tot

# ---------------- basis ----------------
class Basis:
    def __init__(s, centres_r, beta, coord='log', r0=1.0, a=0.0):
        s.coord, s.r0, s.beta, s.a = coord, r0, beta, a
        c = s.tr(centres_r)                                   # (N,3)
        s.N = len(c); s.C = (c[:, PERMS].reshape(-1, 3)) / beta   # (6N,3), index j*6+P
        s.c2 = (s.C ** 2).sum(1)
    def tr(s, r): return np.log((r + s.a) / s.r0) if s.coord == 'log' else r   # a>0: finite psi and slope at r=0
    def __call__(s, r):
        q = s.tr(r) / s.beta; G = q @ s.C.T; q2 = (q ** 2).sum(1)[:, None]; c2 = s.c2[None, :]
        E = ne.evaluate('exp(-0.5*(q2+c2-2*G))'); return E.reshape(len(r), s.N, 6).sum(2)

def fd_T(f, X, h=1e-3):
    """Exact KEO by 5-pt Cartesian FD: f maps geometries (n,3,3) -> (n,K). Returns T f (n,K)."""
    n = len(X); Xf = X.reshape(n, 9); out = FDW[2] * 9 * f(X)
    for i in range(9):
        for sft, w in zip(FDS, FDW):
            if sft == 0: continue
            Xd = Xf.copy(); Xd[:, i] += sft * h; out += w * f(Xd.reshape(n, 3, 3))
    return -0.5 * HB2M * out / h ** 2

# ---------------- points ----------------
def sample(start, n, Vfun, vmax, p=1.0, vmin=None, kw=0.0, rhomax=8.0, rmin=0.2, vcut_only=False, chunk=100000):
    """Quasi-random points in shape space, accepted with prob g(V) h(rho). Returns (X, r, V)."""
    xmax, ymax = np.sqrt(3) * rhomax, np.sqrt(1.5) * rhomax; out = []; i = start; got = 0
    while got < n:
        u = r2seq(np.arange(i, i + chunk), 4); i += chunk
        x, y, ct = u[:, 0] * xmax, u[:, 1] * ymax, 2 * u[:, 2] - 1
        X = X_of_shape(x, y, ct); r = dists(X); rho = hyperrho(r)
        ok = (r.min(1) > rmin) & (rho <= rhomax)
        V = np.full(len(x), np.inf); V[ok] = Vfun(X[ok], r[ok]); ok &= V <= vmax
        if not vcut_only:
            vm = vmin
            g = np.clip((vmax - V) / (vmax - vm), 0, 1) ** p
            ok &= u[:, 3] <= g * np.exp(-2 * kw * rho)
        out.append((X[ok], r[ok], V[ok])); got += ok.sum()
    X, r, V = (np.concatenate([o[k] for o in out])[:n] for k in range(3)); return X, r, V

# ---------------- accumulation / solve / residual ----------------
ROW = dict(V0=None, q=1.0)        # optional row weights (1 + max(V,0)/V0)^-q, balancing core rows
def rows(bas, X, r, V, row=None):
    row = row or ROW
    B = bas(r); A = fd_T(lambda Y: bas(dists(Y)), X) + V[:, None] * B
    if row['V0']:
        w = (1 + np.maximum(V, 0) / row['V0'])[:, None] ** (-row['q']); B = B * w; A = A * w
    return B, A
def accumulate(bas, X, r, V, S=None, H=None, batch=None):
    N = bas.N; batch = batch or max(10, int(1.5e7 / (6 * N)))
    if S is None: S = np.zeros((N, N)); H = np.zeros((N, N))
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch]); S += B.T @ B; H += B.T @ A
    return S, H
def solve(S, H, nev, sigma, thr=1e-13):
    lam, U = np.linalg.eigh(S); keep = lam > thr * lam[-1]
    Xo = U[:, keep] / np.sqrt(lam[keep]); A = Xo.T @ H @ Xo
    lu = sla.lu_factor(A - sigma * np.eye(len(A)))
    op = LinearOperator(A.shape, matvec=lambda v: sla.lu_solve(lu, v), dtype=float)
    nu, vec = eigs(op, k=nev, which='LM', tol=1e-12, maxiter=20000)
    E = sigma + 1 / nu; o = np.argsort(E.real)
    return E[o], Xo @ vec[:, o], int(keep.sum()), lam[-1] / lam[keep][0]
VALROW = dict(V0=1000.0, q=1.0)   # fixed weighting of the validation residual (never tuned)
def residual(bas, X, r, V, E, C, batch=2000):
    num = np.zeros(len(E)); den = np.zeros(len(E)); tnorm = np.zeros(len(E))
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], VALROW)
        P = B @ C; R = A @ C - P * E[None, :]; TP = (A - V[a:a + batch, None] * B) @ C
        num += (np.abs(R) ** 2).sum(0); den += (np.abs(P) ** 2).sum(0); tnorm += (np.abs(TP) ** 2).sum(0)
    return np.sqrt(num / den), np.sqrt(tnorm / den)          # residual and |T psi|/|psi| scale (MeV)

def solve_direct(S, H, nev, sigma):
    """Generalized shift-invert on (H - sigma S)^-1 S without orthogonalizing S (as in collo.py)."""
    lu = sla.lu_factor(H - sigma * S, check_finite=False)
    op = LinearOperator(S.shape, matvec=lambda x: sla.lu_solve(lu, S @ x, check_finite=False), dtype=float)
    nu, vec = eigs(op, k=nev, which='LM', tol=1e-12, maxiter=20000)
    E = sigma + 1 / nu; o = np.argsort(E.real); return E[o], vec[:, o]

# ---- square-root (QR) accumulation: avoids squaring cond(B) in S = B^T B ----
def accumulate_qr(bas, X, r, V, R=None, K=None, batch=None):
    """Keeps R (N x N, B = Q R) and K = Q^T A (N x N); only square matrices are stored."""
    N = bas.N; batch = batch or max(N, 500)
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch])
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K
def solve_qr(R, K, nev, sigma, thr=1e-11):
    U, s, Vt = np.linalg.svd(R); keep = s > thr * s[0]; Uk, sk, Vk = U[:, keep], s[keep], Vt[keep].T
    A = (Uk.T @ K @ Vk) / sk[None, :]
    if len(A) <= nev + 2:                                   # tiny bases: dense eigenproblem
        E, vec = sla.eig(A); o = np.argsort(E.real); E, vec = E[o], vec[:, o]
        if len(E) < nev: E = np.concatenate([E, np.full(nev - len(E), np.inf)]); vec = np.hstack([vec, np.zeros((len(A), nev - vec.shape[1]))])
        return E[:nev], (Vk / sk[None, :]) @ vec[:, :nev], int(keep.sum()), s[0] / sk[-1]
    lu = sla.lu_factor(A - sigma * np.eye(len(A)))
    op = LinearOperator(A.shape, matvec=lambda v: sla.lu_solve(lu, v), dtype=float)
    nu, vec = eigs(op, k=nev, which='LM', tol=1e-12, maxiter=20000)
    E = sigma + 1 / nu; o = np.argsort(E.real)
    return E[o], (Vk / sk[None, :]) @ vec[:, o], int(keep.sum()), s[0] / sk[-1]

# ---- plain Gaussians in r_ij with anisotropic widths ----
QSYM = np.array([[1, 1, 1] / np.sqrt(3), [1, -1, 0] / np.sqrt(2), [1, 1, -2] / np.sqrt(6)])   # breathing, shape1, shape2
class BasisG:
    """phi_j(r) = sum_P exp(-1/2 sum_k (y_k - c'_k)^2 / w'_k^2) in a frame y = Q r.
    frame='sym': widths (bs, bt, bt) * (1 + g * rho_c)  -> covariance invariant under permutations
    frame='r'  : widths b * (1 + g * c_jk) per pair axis (permuted together with the centre)."""
    def __init__(s, centres_r, bs=0.6, bt=0.6, g=0.0, frame='sym', b=None):
        N = len(centres_r); s.N = N
        Cp = centres_r[:, PERMS]                                   # (N,6,3) permuted centres in r
        if frame == 'sym':
            s.Q = QSYM; rc = np.sqrt((centres_r ** 2).sum(1) / 3)
            W = np.array([bs, bt, bt])[None, :] * (1 + g * rc)[:, None]           # (N,3)
            W = np.repeat(W[:, None, :], 6, 1)
        else:
            s.Q = np.eye(3); W = (b if b is not None else bs) * (1 + g * Cp)
        Y = Cp @ s.Q.T
        s.iw = (1 / W ** 2).reshape(-1, 3); s.C = Y.reshape(-1, 3)
        s.ciw = s.C * s.iw; s.k0 = (s.C ** 2 * s.iw).sum(1)
    def __call__(s, r):
        y = r @ s.Q.T; a = (y ** 2) @ s.iw.T; b = y @ s.ciw.T; k0 = s.k0[None, :]
        E = ne.evaluate('exp(-0.5*(a - 2*b + k0))'); return E.reshape(len(r), s.N, 6).sum(2)

# ---- potential-derivative (gradient) rows ----
D1W = np.array([1, -8, 0, 8, -1]) / 12.0
def internal_dirs(X):
    """Constant Cartesian directions a_k = J^+ e_k (J = dr/dX), so that D_k = a_k . grad = d/dr_k at the point.
    They are orthogonal to translations and rotations."""
    n = len(X); J = np.zeros((n, 3, 9)); pairs = [(0, 1), (0, 2), (1, 2)]
    for k, (i, j) in enumerate(pairs):
        e = (X[:, i] - X[:, j]); e /= np.linalg.norm(e, axis=1)[:, None]
        J[:, k, 3 * i:3 * i + 3] = e; J[:, k, 3 * j:3 * j + 3] = -e
    return np.linalg.pinv(J).transpose(0, 2, 1)            # (n, 3 dirs, 9)
def rows_grad(bas, X, r, V, Vfun, lam, eps=5e-3, row=None):
    """Energy rows plus 3 derivative rows per point (weights sqrt(lam) * row weight)."""
    row = row or ROW; n = len(X); B, A = rows(bas, X, r, V, row=dict(V0=None, q=1.0))
    Ad = A - V[:, None] * B                                     # T phi
    a = internal_dirs(X); Bs, As = [B], [A]
    w = (1 + np.maximum(V, 0) / row['V0'])[:, None] ** (-row['q']) if row['V0'] else np.ones((n, 1))
    Bs[0] = B * w; As[0] = A * w
    Xf = X.reshape(n, 9)
    for k in range(3):
        dB = 0; dT = 0; dV = 0
        for sft, c in zip(FDS, D1W):
            if sft == 0: continue
            Xs = (Xf + sft * eps * a[:, k]).reshape(n, 3, 3); rs = dists(Xs)
            dB = dB + c * bas(rs); dT = dT + c * fd_T(lambda Y: bas(dists(Y)), Xs); dV = dV + c * Vfun(Xs, rs)
        dB /= eps; dT /= eps; dV /= eps
        Ak = dT + V[:, None] * dB + dV[:, None] * B
        s = np.sqrt(lam) * w; Bs.append(dB * s); As.append(Ak * s)
    return np.vstack(Bs), np.vstack(As)
def accumulate_qr_grad(bas, X, r, V, Vfun, lam, R=None, K=None, batch=None):
    N = bas.N; batch = batch or max(N // 4, 100)
    for a in range(0, len(X), batch):
        B, A = rows_grad(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], Vfun, lam)
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K
