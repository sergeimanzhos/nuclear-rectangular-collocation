"""Slater-type basis in the space-fixed Cartesian frame (after Manzhos & Carrington, JCP 149, 204105 (2018)).

"Orbitals" centred on a nucleon:  o_a(v) = exp(-zeta_a |v|) * Y_{l m}(v/|v|)   (real spherical harmonics, l <= lmax),
with v the vector from the centre nucleon to another nucleon. A basis function is a product of two orbitals sharing
a centre nucleon c, one for each of the other two nucleons, symmetrized over all 6 permutations of the nucleons:
    phi_ab(X) = sum_P  o_a(x_P1 - x_P0) o_b(x_P2 - x_P0)        (a <= b)
Functions are translation invariant but NOT rotation invariant (space-fixed Ylm), so collocation points must sample
orientations. The KEO is the usual 5-point Cartesian FD in all 9 coordinates. Units fm, MeV."""
import numpy as np, itertools, scipy.linalg as sla, rc3
PERM3 = [np.array(p) for p in itertools.permutations(range(3))]

def real_ylm(u, lmax):
    """Unnormalized real solid-harmonic angular factors of unit vectors u (n,3): l=0..lmax (lmax<=2). Returns (n, (lmax+1)^2)."""
    x, y, z = u[:, 0], u[:, 1], u[:, 2]; cols = [np.ones_like(x)]
    if lmax >= 1: cols += [x, y, z]
    if lmax >= 2: cols += [np.sqrt(3) * x * y, np.sqrt(3) * y * z, np.sqrt(3) * z * x, np.sqrt(3) / 2 * (x * x - y * y), 0.5 * (3 * z * z - 1)]
    return np.stack(cols, 1)
LVAL = {0: [0], 1: [0, 1, 1, 1], 2: [0, 1, 1, 1, 2, 2, 2, 2, 2]}

class SlaterBasis:
    def __init__(s, zetas, lmax=2, lmax_total=None, solid=False):
        s.solid = solid; s.z = np.asarray(zetas, float); s.lmax = lmax; s.nang = (lmax + 1) ** 2; s.ls = np.array(LVAL[lmax])
        s.norb = len(s.z) * s.nang                                # orbital index a = iz * nang + iang
        pairs = [(a, b) for a in range(s.norb) for b in range(a, s.norb)]
        if lmax_total is not None:                                 # optional cap on l_a + l_b
            pairs = [(a, b) for a, b in pairs if s.ls[a % s.nang] + s.ls[b % s.nang] <= lmax_total]
        s.ia = np.array([p[0] for p in pairs]); s.ib = np.array([p[1] for p in pairs]); s.N = len(pairs)
    def orbitals(s, v):
        r = np.linalg.norm(v, axis=1); u = v / r[:, None]
        rad = np.exp(-np.outer(r, s.z))                            # (n, nz)
        ang = real_ylm(u, s.lmax)                                  # (n, nang)
        if s.solid: ang = ang * r[:, None] ** s.ls[None, :]       # regular solid harmonics r^l Y_lm
        return (rad[:, :, None] * ang[:, None, :]).reshape(len(v), s.norb)
    def __call__(s, X):
        X = X.reshape(-1, 3, 3); out = 0
        for p in PERM3:
            c, e1, e2 = p
            O1 = s.orbitals(X[:, e1] - X[:, c]); O2 = s.orbitals(X[:, e2] - X[:, c])
            out = out + O1[:, s.ia] * O2[:, s.ib]
        return out

def fdT(bas, X, h=1e-3): return rc3.fd_T(lambda Y: bas(Y), X, h)

# ---------- points with orientations ----------
def quat_rot(u):
    """Uniform random rotations from 3 uniforms (Shoemake)."""
    a, b, c = u[:, 0], 2 * np.pi * u[:, 1], 2 * np.pi * u[:, 2]
    q = np.stack([np.sqrt(1 - a) * np.sin(b), np.sqrt(1 - a) * np.cos(b), np.sqrt(a) * np.sin(c), np.sqrt(a) * np.cos(c)], 1)
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], 1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], 1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], 1)], 1)
def sample(start, n, vmax=1e5, vmin=-182.0, p=0.25, kw=0.2, rhomax=8.0, rmin=0.02, chunk=100000):
    """R2 in 7D: 3 shape + 3 rotation + 1 acceptance; accept with ((vmax-V)/(vmax-vmin))^p exp(-2 kw rho)."""
    xmax, ymax = np.sqrt(3) * rhomax, np.sqrt(1.5) * rhomax; out = []; i = start; got = 0
    while got < n:
        u = rc3.r2seq(np.arange(i, i + chunk), 7); i += chunk
        X = rc3.X_of_shape(u[:, 0] * xmax, u[:, 1] * ymax, 2 * u[:, 2] - 1)
        X = np.einsum('nij,nkj->nki', quat_rot(u[:, 3:6]), X)
        r = rc3.dists(X); rho = rc3.hyperrho(r); ok = (r.min(1) > rmin) & (rho <= rhomax)
        V = np.full(len(X), np.inf); V[ok] = rc3.V_mtv(r[ok]); ok &= V <= vmax
        g = np.clip((vmax - V) / (vmax - vmin), 0, 1) ** p
        ok &= u[:, 6] <= g * np.exp(-2 * kw * rho)
        out.append((X[ok], r[ok], V[ok])); got += ok.sum()
    return tuple(np.concatenate([o[k] for o in out])[:n] for k in range(3))

# ---------- accumulation / solve / residuals ----------
def rows(bas, X, V, w):
    B = bas(X); A = fdT(bas, X) + V[:, None] * B; return B * w[:, None], A * w[:, None]
def accumulate(bas, X, V, w, R=None, K=None, batch=None):
    batch = batch or max(bas.N, 400)
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], V[a:a + batch], w[a:a + batch])
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K
def residuals(bas, X, V, E, C, batch=1000):
    """L2 residual (unweighted) and the Manzhos-Carrington |psi|-weighted L1 residual <|psi| |H psi - E psi|>/<psi|psi>."""
    n2 = d2 = l1 = 0
    for a in range(0, len(X), batch):
        B = bas(X[a:a + batch]); A = fdT(bas, X[a:a + batch]) + V[a:a + batch, None] * B
        P = B @ C; Rr = A @ C - P * E[None, :]
        n2 = n2 + (np.abs(Rr) ** 2).sum(0); d2 = d2 + (np.abs(P) ** 2).sum(0); l1 = l1 + (np.abs(P) * np.abs(Rr)).sum(0)
    return np.sqrt(n2 / d2), l1 / d2

# ---------- L = 0 projection of the same functions (rotation-invariant, functions of r12, r13, r23) ----------
from numpy.polynomial.legendre import legval
PAIRIDX = {(0, 1): 0, (1, 0): 0, (0, 2): 1, (2, 0): 1, (1, 2): 2, (2, 1): 2}
class SlaterL0:
    """sum_m Y_lm(u1) Y_lm(u2) ~ P_l(cos theta): coupling the two orbitals on centre c to L = 0 gives
    phi = sum_P exp(-za r_c,e1 - zb r_c,e2 [- zc r_e1,e2]) P_l(cos theta_c), theta_c = angle at the centre nucleon.
    Called with distances r (n,3) in the order (r12, r13, r23)."""
    def __init__(s, zetas, lmax=2, zetas3=None):
        z = list(zetas); z3 = list(zetas3) if zetas3 is not None else [0.0]
        s.terms = [(a, b, c, l) for i, a in enumerate(z) for b in z[i:] for c in z3 for l in range(lmax + 1)]
        s.N = len(s.terms); T = np.array(s.terms); s.za, s.zb, s.zc, s.l = T[:, 0], T[:, 1], T[:, 2], T[:, 3].astype(int)
        # factorized evaluation (Nov 2026): exp(-za r1 - zb r2 - zc r3) = e_a(r1) e_b(r2) e_c(r3), exponentials only for the
        # distinct exponents; identical to the direct form to rounding, ~3x faster
        s.uz = np.unique(np.concatenate([s.za, s.zb])); s.uc = np.unique(s.zc)
        s.ia, s.ib = np.searchsorted(s.uz, s.za), np.searchsorted(s.uz, s.zb); s.ic = np.searchsorted(s.uc, s.zc)
    def __call__(s, r):
        out = 0
        for p in PERM3:
            c, e1, e2 = p
            r1, r2, r3 = r[:, PAIRIDX[(c, e1)]], r[:, PAIRIDX[(c, e2)]], r[:, PAIRIDX[(e1, e2)]]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)
            Ea, Eb, Ec = np.exp(-np.outer(r1, s.uz)), np.exp(-np.outer(r2, s.uz)), np.exp(-np.outer(r3, s.uc))
            out = out + Ea[:, s.ia] * Eb[:, s.ib] * Ec[:, s.ic] * Pl[:, s.l]
        return out
    def direct(s, r):
        """Original (unfactorized) evaluation, kept for checking."""
        out = 0
        for p in PERM3:
            c, e1, e2 = p
            r1, r2, r3 = r[:, PAIRIDX[(c, e1)]], r[:, PAIRIDX[(c, e2)]], r[:, PAIRIDX[(e1, e2)]]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            out = out + np.exp(-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)) * Pl
        return out

# ---------- Hylleraas-type: polynomial x exponential in the three distances, L = 0 ----------
class HylleraasL0:
    """phi = sum_P (r_c1/r0)^i (r_c2/r0)^j (r_12/r0)^k exp(-za r_c1 - zb r_c2 - zc r_12) P_l(cos theta_c),
    i+j+k <= nmax, za,zb in zab, zc in zc_list, l <= lmax. (i,za) <= (j,zb) removes duplicates under the 1<->2 swap."""
    def __init__(s, zab, zc_list, nmax=4, lmax=1, r0=1.5):
        s.r0 = r0; terms = []
        for za in zab:
            for zb in zab:
                for zc in zc_list:
                    for i in range(nmax + 1):
                        for j in range(nmax + 1 - i):
                            if (i, za) > (j, zb): continue
                            for k in range(nmax + 1 - i - j):
                                for l in range(lmax + 1): terms.append((i, za, j, zb, k, zc, l))
        s.terms = terms; T = np.array(terms, float); s.N = len(terms)
        s.i, s.za, s.j, s.zb, s.k, s.zc, s.l = T[:, 0], T[:, 1], T[:, 2], T[:, 3], T[:, 4], T[:, 5], T[:, 6].astype(int)
    def __call__(s, r):
        out = 0
        for p in PERM3:
            c, e1, e2 = p
            r1, r2, r3 = r[:, PAIRIDX[(c, e1)]], r[:, PAIRIDX[(c, e2)]], r[:, PAIRIDX[(e1, e2)]]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            lr1, lr2, lr3 = np.log(r1 / s.r0), np.log(r2 / s.r0), np.log(r3 / s.r0)
            ex = (-np.outer(r1, s.za) - np.outer(r2, s.zb) - np.outer(r3, s.zc)
                  + np.outer(lr1, s.i) + np.outer(lr2, s.j) + np.outer(lr3, s.k))
            out = out + np.exp(ex) * Pl
        return out

# ---------- hydrogen-like orbitals: exp x (1 + polynomial), L = 0 coupling ----------
from scipy.special import eval_genlaguerre
KATO_MTV = (1458.05 - 578.09) / (2 * rc3.HB2M)      # Malfliet–Tjon V pair cusp, psi'/psi at r = 0 (fm^-1)
class OrbitalL0:
    """phi = sum_P o_a(r_c1) o_b(r_c2) g(r_12) P_l(cos theta_c), a <= b (orbital index), l <= lmax.
    kind='lag' : o_{zeta,n}(r) = exp(-zeta r) L_n^(2)(2 zeta r), n = 0..nmax      (hydrogen-like, free polynomial)
                 g = exp(-zc r12), zc in zc_list (0 allowed)
    kind='cusp': o_{zeta,0}(r) = exp(-zeta r) (1 + (zeta + kappa) r)  [exact pair cusp], o_{zeta,n} = r^n exp(-zeta r), n = 2..nmax
                 g = exp(-zc r12) (1 + (zc + kappa) r12)                 [exact cusp for the third pair as well]
    so that every basis function has the spherically averaged Kato cusp psi'/psi = kappa for every pair."""
    def __init__(s, zetas, zc_list, nmax=1, lmax=1, kind='lag', kappa=KATO_MTV):
        s.kind, s.kappa = kind, kappa
        ns = list(range(nmax + 1)) if kind == 'lag' else [0] + list(range(2, nmax + 1))
        s.orbs = [(z, n) for z in zetas for n in ns]; no = len(s.orbs)
        s.terms = [(a, b, zc, l) for a in range(no) for b in range(a, no) for zc in zc_list for l in range(lmax + 1)]
        T = np.array(s.terms, float); s.ia, s.ib, s.zc, s.l = T[:, 0].astype(int), T[:, 1].astype(int), T[:, 2], T[:, 3].astype(int)
        s.N = len(s.terms)
    def orb(s, r):
        cols = []
        for z, n in s.orbs:
            e = np.exp(-z * r)
            if s.kind == 'lag': cols.append(e * eval_genlaguerre(n, 2, 2 * z * r))
            else: cols.append(e * (1 + (z + s.kappa) * r) if n == 0 else e * r ** n)
        return np.stack(cols, 1)
    def __call__(s, r):
        out = 0
        for p in PERM3:
            c, e1, e2 = p
            r1, r2, r3 = r[:, PAIRIDX[(c, e1)]], r[:, PAIRIDX[(c, e2)]], r[:, PAIRIDX[(e1, e2)]]
            ct = np.clip((r1 ** 2 + r2 ** 2 - r3 ** 2) / (2 * r1 * r2), -1, 1)
            Pl = np.stack([np.ones_like(ct), ct, 1.5 * ct ** 2 - 0.5, 2.5 * ct ** 3 - 1.5 * ct], 1)[:, s.l]
            g = np.exp(-np.outer(r3, s.zc))
            if s.kind == 'cusp': g = g * (1 + np.outer(r3, s.zc + s.kappa))
            out = out + s.orb(r1)[:, s.ia] * s.orb(r2)[:, s.ib] * g * Pl
        return out
