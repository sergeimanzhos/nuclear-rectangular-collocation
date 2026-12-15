"""Four nucleons (4He), spatially symmetric L=0 states, Malfliet–Tjon V. Units fm, MeV.
Exact KEO by 5-point Cartesian FD in all 12 coordinates; basis of symmetrized correlated exponentials in the 6 distances."""
import numpy as np, itertools, numexpr as ne, scipy.linalg as sla, rc3
HB2M = rc3.HB2M
PAIRS = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
PERM4 = [np.array(p) for p in itertools.permutations(range(4))]
def dists(X):
    X = X.reshape(-1, 4, 3); return np.stack([np.linalg.norm(X[:, i] - X[:, j], axis=1) for i, j in PAIRS], 1)
def hyperrho(r): return np.sqrt((r ** 2).sum(1) / 4)
def V_mtv(r): return ((1458.05 * np.exp(-3.11 * r) - 578.09 * np.exp(-1.55 * r)) / r).sum(1)
ROT = rc3.X_of_shape(np.array([1.0]), np.array([0.0]), np.array([1.0]))   # unused; generic rotation below
_a = 0.37; _c, _s = np.cos(_a), np.sin(_a)
GROT = np.array([[_c, -_s, 0], [_s, _c, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, _c, -_s], [0, _s, _c]])
def X_of_jacobi(a, b, c, ct2, ct3, ph3):
    """Geometry (n,4,3), CM at origin, from Jacobi lengths a=|r2-r1|, b=|r3-(r1+r2)/2|, c=|r4-(r1+r2+r3)/3| and angles."""
    n = len(a); st2 = np.sqrt(np.clip(1 - ct2 ** 2, 0, None)); st3 = np.sqrt(np.clip(1 - ct3 ** 2, 0, None))
    x1 = np.stack([np.zeros(n), np.zeros(n), a], 1); x2 = np.stack([b * st2, np.zeros(n), b * ct2], 1)
    x3 = np.stack([c * st3 * np.cos(ph3), c * st3 * np.sin(ph3), c * ct3], 1)
    c3 = -x3 / 4; p12 = c3 - x2 / 3
    X = np.stack([p12 - x1 / 2, p12 + x1 / 2, p12 + x2, c3 + x3], 1)
    return X @ GROT.T
def sample(start, n, vmax=1e5, vmin=-400.0, p=0.25, kw=0.3, rhomax=6.0, rmin=0.02, chunk=100000):
    """R2 in 7D (6 shape + acceptance), accepted with ((vmax-V)/(vmax-vmin))^p exp(-2 kw rho)."""
    am, bm, cm = np.sqrt(2) * rhomax, np.sqrt(1.5) * rhomax, np.sqrt(4 / 3) * rhomax; out = []; i = start; got = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 7); i += chunk
        X = X_of_jacobi(u[:, 0] * am, u[:, 1] * bm, u[:, 2] * cm, 2 * u[:, 3] - 1, 2 * u[:, 4] - 1, 2 * np.pi * u[:, 5])
        r = dists(X); rho = hyperrho(r); ok = (r.min(1) > rmin) & (rho <= rhomax)
        V = np.full(len(X), np.inf); V[ok] = V_mtv(r[ok]); ok &= V <= vmax
        g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p; ok &= u[:, 6] <= g * np.exp(-2 * kw * rho)
        out.append((X[ok], r[ok], V[ok])); got += ok.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))

# permutation of nucleons acting on the 6 pair indices
PAIRPERM = []
for p in PERM4:
    PAIRPERM.append([PAIRS.index(tuple(sorted((p[i], p[j])))) for i, j in PAIRS])
PAIRPERM = np.array(PAIRPERM)                      # (24,6): pair k of the permuted function -> pair index of the original
def connected(al):
    nz = [PAIRS[k] for k in range(6) if al[k] > 0]; seen = {0}; ch = True
    while ch:
        ch = False
        for i, j in nz:
            if (i in seen) ^ (j in seen): seen |= {i, j}; ch = True
    return len(seen) == 4
class CorrExp4:
    """phi_alpha(r) = sum_P exp(-sum_k alpha_k r_{P(pair k)}); alpha_k from a list; one representative per S4 orbit;
    only exponent sets whose nonzero exponents connect all 4 nucleons."""
    def __init__(s, zlist, nmax_terms=None):
        reps = {}
        for al in itertools.product(range(len(zlist)), repeat=6):
            a = np.array([zlist[k] for k in al])
            if not connected(a): continue
            key = min(tuple(np.array(al)[np.argsort(PAIRPERM[q])]) for q in range(24))
            reps.setdefault(key, a)
        s.alpha = np.array(list(reps.values())); s.N = len(s.alpha)
        # all 24 permuted exponent vectors: alpha_perm[q, j, k] = alpha_j at pair PAIRPERM[q,k]
        Ap = np.zeros((24, s.N, 6))
        for q in range(24): Ap[q][:, PAIRPERM[q]] = s.alpha
        s.Ap = Ap.reshape(24 * s.N, 6)
    def __call__(s, r):
        G = r @ s.Ap.T; E = ne.evaluate('exp(-G)'); return E.reshape(len(r), 24, s.N).sum(1)
FDW = np.array([-1, 16, -30, 16, -1]) / 12.0; FDS = np.array([-2, -1, 0, 1, 2])
def fd_T(f, X, h=1e-3):
    n = len(X); Xf = X.reshape(n, 12); out = FDW[2] * 12 * f(X)
    for i in range(12):
        for sft, w in zip(FDS, FDW):
            if sft == 0: continue
            Xd = Xf.copy(); Xd[:, i] += sft * h; out += w * f(Xd.reshape(n, 4, 3))
    return -0.5 * HB2M * out / h ** 2
def rows(bas, X, r, V, V0=1000.0):
    B = bas(r); A = fd_T(lambda Y: bas(dists(Y)), X) + V[:, None] * B
    w = (1 + np.maximum(V, 0) / V0)[:, None] ** -1.0 if V0 else 1.0
    return B * w, A * w
def accumulate(bas, X, r, V, R=None, K=None, batch=None, V0=1000.0):
    batch = batch or max(bas.N, 300)
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], V0)
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K
def residual(bas, X, r, V, E, C, V0=1000.0, batch=500):
    num = den = 0
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], V0)
        P = B @ C; Rr = A @ C - P * E[None, :]; num = num + (np.abs(Rr) ** 2).sum(0); den = den + (np.abs(P) ** 2).sum(0)
    return np.sqrt(num / den)

def X_of_eta(eta):
    """Positions (n,4,3), CM at 0, from mass-scaled Jacobi coordinates eta (n,9): rho^2 = |eta|^2 = sum_i (r_i - R)^2."""
    e1, e2, e3 = eta[:, 0:3], eta[:, 3:6], eta[:, 6:9]
    x1, x2, x3 = np.sqrt(2) * e1, np.sqrt(1.5) * e2, (2 / np.sqrt(3)) * e3
    c3 = -x3 / 4; p12 = c3 - x2 / 3
    return np.stack([p12 - x1 / 2, p12 + x1 / 2, p12 + x2, c3 + x3], 1)
def sample_even(start, n, rhomax=5.0, vmax=1e5, rmin=0.02, chunk=400000):
    """Vibrational-style points: R2 sequence evenly filling the 9D ball |eta| <= rhomax (Cartesian measure), kept if V <= vmax."""
    out = []; i = start; got = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 9); i += chunk
        eta = (2 * u - 1) * rhomax; ok = (eta ** 2).sum(1) <= rhomax ** 2; eta = eta[ok]
        X = X_of_eta(eta); r = dists(X); ok = r.min(1) > rmin
        V = np.full(len(X), np.inf); V[ok] = V_mtv(r[ok]); ok &= V <= vmax
        out.append((X[ok], r[ok], V[ok])); got += ok.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))

# ---------- vibrational-style points: R2 evenly filling the 6D space of the interparticle distances ----------
def X_of_dists(d):
    """Geometry (n,4,3), CM at origin, from distances d (n,6) in PAIRS order; returns (X, valid mask)."""
    d01, d02, d03, d12, d13, d23 = d.T
    x2 = (d01 ** 2 + d02 ** 2 - d12 ** 2) / (2 * d01); y2s = d02 ** 2 - x2 ** 2
    x3 = (d01 ** 2 + d03 ** 2 - d13 ** 2) / (2 * d01)
    y2 = np.sqrt(np.clip(y2s, 1e-30, None))
    y3 = (d02 ** 2 + d03 ** 2 - d23 ** 2 - 2 * x2 * x3) / (2 * y2); z3s = d03 ** 2 - x3 ** 2 - y3 ** 2
    ok = (y2s > 1e-8) & (z3s > 1e-8); z3 = np.sqrt(np.clip(z3s, 0, None)); n = len(d); zero = np.zeros(n)
    X = np.stack([np.stack([zero, zero, zero], 1), np.stack([d01, zero, zero], 1),
                  np.stack([x2, y2, zero], 1), np.stack([x3, y3, z3], 1)], 1)
    X -= X.mean(1, keepdims=True); return X @ GROT.T, ok
def sample_dist(start, n, rmin=0.2, rmax=5.0, vmax=1e5, chunk=200000):
    """R2 in [rmin, rmax]^6 (the basis coordinates), kept if the distances form a tetrahedron and V <= vmax."""
    out = []; i = start; got = 0
    while got < n:
        d = rmin + (rmax - rmin) * rc3.r2seq(np.arange(i, i + chunk), 6); i += chunk
        X, ok = X_of_dists(d); X, d = X[ok], d[ok]
        V = V_mtv(d); keep = V <= vmax
        out.append((X[keep], d[keep], V[keep])); got += keep.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))
def vib_residual(bas, X, r, V, E, C, batch=500):
    """Exactly the vibrational residual: ||(H - E) psi|| / ||psi|| over the validation points, no weights."""
    num = den = 0
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], V0=None)
        P = B @ C; Rr = A @ C - P * E[None, :]; num = num + (np.abs(Rr) ** 2).sum(0); den = den + (np.abs(P) ** 2).sum(0)
    return np.sqrt(num / den)

def sample_dist_w(start, n, rmin=0.02, rmax=6.0, vmax=1e5, vmin=-400.0, p=0.25, kw=0.3, rhomax=6.0, chunk=400000):
    """R2 in the 6 distances (box [rmin, rmax]^6) + 1 acceptance dimension; kept if the distances form a tetrahedron,
    V <= vmax, rho <= rhomax, and u <= ((vmax-V)/(vmax-vmin))^p exp(-2 kw rho)  (the weighted triton recipe)."""
    out = []; i = start; got = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 7); i += chunk
        d = rmin + (rmax - rmin) * u[:, :6]; X, ok = X_of_dists(d); X, d, u7 = X[ok], d[ok], u[ok, 6]
        V = V_mtv(d); rho = hyperrho(d); g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p
        keep = (V <= vmax) & (rho <= rhomax) & (u7 <= g * np.exp(-2 * kw * rho))
        out.append((X[keep], d[keep], V[keep])); got += keep.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))
def eloc_dev(bas, X, r, V, E, c, batch=500):
    """Unweighted local-energy deviation |E_L - E| at each validation point (row weights cancel in the ratio)."""
    d = []
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], V0=None); d.append(np.abs((A @ c) / (B @ c) - E))
    return np.concatenate(d).real

# ---------- weighted R2 sampling directly in the six distances ----------
def sample_distw(start, n, rmin=0.02, rmax=6.0, vmax=1e5, vmin=-400.0, p=0.25, kw=0.3, rhomax=6.0, chunk=200000):
    """R2 in 7D: six distances in [rmin, rmax] + acceptance u <= ((vmax-V)/(vmax-vmin))^p exp(-2 kw rho); valid tetrahedra only."""
    out = []; i = start; got = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 7); i += chunk
        d = rmin + (rmax - rmin) * u[:, :6]; X, ok = X_of_dists(d); X, d, u = X[ok], d[ok], u[ok]
        rho = hyperrho(d); V = V_mtv(d); g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p
        keep = (rho <= rhomax) & (V <= vmax) & (u[:, 6] <= g * np.exp(-2 * kw * rho))
        out.append((X[keep], d[keep], V[keep])); got += keep.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))
def eloc_dev(bas, X, r, V, E, c, batch=500):
    """Unweighted local-energy deviation |E_L - E| at each validation point (E_L = H psi / psi)."""
    d = []
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], V0=None); d.append(np.abs((A @ c) / (B @ c) - E))
    return np.concatenate(d).real

# ---------- potential-derivative (gradient) rows ----------
D1W = np.array([1, -8, 0, 8, -1]) / 12.0
def internal_dirs(X):
    """a_k = J^+ e_k (J = d r_ij / dX, 6 x 12): constant Cartesian directions with D_k = d/dr_k at the point."""
    n = len(X); J = np.zeros((n, 6, 12))
    for k, (i, j) in enumerate(PAIRS):
        e = X[:, i] - X[:, j]; e /= np.linalg.norm(e, axis=1)[:, None]; J[:, k, 3 * i:3 * i + 3] = e; J[:, k, 3 * j:3 * j + 3] = -e
    return np.linalg.pinv(J).transpose(0, 2, 1)          # (n, 6, 12)
def rows_grad(bas, X, r, V, lam, rcut=0.5, eps=5e-3, V0=1000.0):
    B, A = rows(bas, X, r, V, V0=V0)
    sel = r.min(1) >= rcut; Bs, As = [B], [A]
    if lam > 0 and sel.any():
        Xs, Vs = X[sel], V[sel]; n = len(Xs); a = internal_dirs(Xs); Xf = Xs.reshape(n, 12)
        Bs0 = bas(dists(Xs)); w = (1 + np.maximum(Vs, 0) / V0)[:, None] ** -1.0 if V0 else 1.0
        for k in range(6):
            dB = 0; dT = 0; dV = 0
            for sft, cw in zip(FDS, D1W):
                if sft == 0: continue
                Y = (Xf + sft * eps * a[:, k]).reshape(n, 4, 3); ry = dists(Y)
                dB = dB + cw * bas(ry); dT = dT + cw * fd_T(lambda Z: bas(dists(Z)), Y); dV = dV + cw * V_mtv(ry)
            dB /= eps; dT /= eps; dV /= eps
            s = np.sqrt(lam) * w; Bs.append(dB * s); As.append((dT + Vs[:, None] * dB + dV[:, None] * Bs0) * s)
    return np.vstack(Bs), np.vstack(As)
def accumulate_grad(bas, X, r, V, lam, R=None, K=None, batch=100, **kw):
    for a in range(0, len(X), batch):
        B, A = rows_grad(bas, X[a:a + batch], r[a:a + batch], V[a:a + batch], lam, **kw)
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K
