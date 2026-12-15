"""Three nucleons with spin and isospin, central (spin-dependent) forces, total S=1/2, T=1/2, Ms=1/2, Tz=-1/2 (1p+2n).
Central forces conserve S and T, so Psi(X) lies in the 4-dim space W = {S=1/2 doublets} x {T=1/2 doublets}
at every point, and all spatial functions stay rotation-invariant (functions of r12, r13, r23).
Basis:  chi_{jw}(X) = sum_P sgn(P) U_P w  g_j(X o P)   (full antisymmetrizer over space+spin+isospin)
with g_j plain (unsymmetrized) Gaussians in (r12,r13,r23); KEO by the same 5-point Cartesian FD (componentwise)."""
import numpy as np, itertools, numexpr as ne, scipy.linalg as sla, rc3

PERM3 = [np.array(p) for p in itertools.permutations(range(3))]
def sgn(p): return int(round(np.linalg.det(np.eye(3)[p])))

# ---------- 3-particle two-state (spin or isospin) algebra, 8-dim ----------
sx = np.array([[0, 1], [1, 0]], float); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1.]); I2 = np.eye(2)
def op1(o, i):
    m = [I2, I2, I2]; m[i] = o; return np.kron(np.kron(m[0], m[1]), m[2])
def dot(i, j): return sum(op1(o, i) @ op1(o, j) for o in (sx, sy, sz)).real
def perm8(p):
    """U for X' = X[:, p] (nucleon k of the new labelling is old nucleon p[k]): |a0 a1 a2> -> |a_p0 a_p1 a_p2>."""
    U = np.zeros((8, 8))
    for a in itertools.product((0, 1), repeat=3):
        b = tuple(a[p[k]] for k in range(3)); U[b[0] * 4 + b[1] * 2 + b[2], a[0] * 4 + a[1] * 2 + a[2]] = 1
    return U
def doublets(mz_sign):
    """Orthonormal basis of the two total-1/2 doublets with M = +1/2 (mz_sign=+1) or -1/2."""
    Sz = sum(op1(sz, i) for i in range(3)) / 2; S2 = sum(sum(op1(o, i) for i in range(3)) @ sum(op1(o, i) for i in range(3)) for o in (sx, sy, sz)).real / 4
    m = np.isclose(np.diag(Sz), mz_sign / 2); sub = np.eye(8)[:, m]
    w, v = np.linalg.eigh(sub.T @ S2 @ sub); return sub @ v[:, np.isclose(w, 0.75)]
SPIN = doublets(+1)             # Ms = +1/2
ISO = doublets(-1)              # Tz = -1/2 (convention: neutron = down) -> 1p + 2n
WB = np.kron(SPIN, ISO)         # (64, 4) orthonormal basis of W
UPW = np.array([WB.T @ np.kron(perm8(p), perm8(p)) @ WB for p in PERM3])     # (6,4,4) permutations restricted to W
SGN = np.array([sgn(p) for p in PERM3], float)
PAIRS = [(0, 1), (0, 2), (1, 2)]
SIGW = np.array([WB.T @ np.kron(dot(i, j), np.eye(8)) @ WB for i, j in PAIRS])   # sigma_i.sigma_j in W
TAUW = np.array([WB.T @ np.kron(np.eye(8), dot(i, j)) @ WB for i, j in PAIRS])   # tau_i.tau_j in W
P0W = (np.eye(4) - SIGW) / 4; P1W = (3 * np.eye(4) + SIGW) / 4                 # pair spin singlet / triplet projectors

# ---------- potentials: return V(X) as (n,4,4) ----------
def yuk(r, VR, VA, mR=3.11, mA=1.55): return (VR * np.exp(-mR * r) - VA * np.exp(-mA * r)) / r
def V_mtv(r): return np.einsum('np,ab->nab', yuk(r, 1458.05, 578.09), np.eye(4))
def V_mt13(r):
    """MT-I/III applied locally in all partial waves: V_ij = V_I(r) P0_ij(spin singlet) + V_III(r) P1_ij(spin triplet)."""
    vI, vIII = yuk(r, 1438.72, 513.968), yuk(r, 1438.72, 626.885)
    return np.einsum('np,pab->nab', vI, P0W) + np.einsum('np,pab->nab', vIII, P1W)
POT = {'mtv': V_mtv, 'mt13': V_mt13}

# ---------- basis ----------
class SpinBasis:
    """4N functions chi_{jw}; isotropic Gaussian widths b(1 + g rho_c) (same spatial functions as rc3.BasisG sym, bs=bt)."""
    def __init__(s, centres_r, b=0.4, g=0.2):
        s.C = centres_r; s.N = len(centres_r); rc = np.sqrt((centres_r ** 2).sum(1) / 3)
        s.iw = 1 / (b * (1 + g * rc)) ** 2; s.c2 = (centres_r ** 2).sum(1) * s.iw; s.ciw = centres_r * s.iw[:, None]
        s.nf = 4 * s.N
    def gauss(s, r):
        a = (r ** 2).sum(1)[:, None] * s.iw[None, :]; b_ = r @ s.ciw.T; c2 = s.c2[None, :]
        return ne.evaluate('exp(-0.5*(a - 2*b_ + c2))')
    def __call__(s, X):
        """(n, 4 components, 4N functions) values; column index = j*4 + w."""
        X = X.reshape(-1, 3, 3)
        G = np.stack([s.gauss(rc3.dists(X[:, p])) for p in PERM3])          # (6,n,N)
        out = np.einsum('pnj,pwc->ncjw', G * SGN[:, None, None], UPW)   # U_P^T = U_{P^-1} (perm8 is an anti-homomorphism)
        return out.reshape(len(X), 4, s.nf)

def fdT(bas, X, h=1e-3):
    n = len(X); f = lambda Y: bas(Y).reshape(len(Y), -1)
    return rc3.fd_T(f, X, h).reshape(n, 4, bas.nf)

def rows(bas, X, Vmat, wrow):
    B = bas(X); A = fdT(bas, X) + np.einsum('nab,nbf->naf', Vmat, B)
    B *= wrow[:, None, None]; A *= wrow[:, None, None]
    return B.reshape(-1, bas.nf), A.reshape(-1, bas.nf)

def accumulate(bas, X, Vmat, wrow, R=None, K=None, batch=200):
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], Vmat[a:a + batch], wrow[a:a + batch])
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q.T @ A
    return R, K

def residual(bas, X, Vmat, wrow, E, C, batch=200):
    num = np.zeros(len(E)); den = np.zeros(len(E))
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], Vmat[a:a + batch], wrow[a:a + batch])
        P = B @ C; Rr = A @ C - P * E[None, :]; num += (np.abs(Rr) ** 2).sum(0); den += (np.abs(P) ** 2).sum(0)
    return np.sqrt(num / den)

def channel_weights(bas, X, c):
    """Probabilities of the spatial-symmetry components (S, S', A) of a solution, sampled at points X (unweighted)."""
    psi = np.einsum('ncf,f->nc', bas(X), c).real                          # (n,4) components in W
    # projectors onto spin-isospin irreps of S3 within W
    chiE = {3: 2, 1: 0, 0: -1}                                             # character of E by number of fixed points
    fixed = [int((p == np.arange(3)).sum()) for p in PERM3]
    Pa = sum(s_ * U for s_, U in zip(SGN, UPW)) / 6; Ps = sum(UPW) / 6
    Pm = sum(chiE[f] * U for f, U in zip(fixed, UPW)) * 2 / 6
    tot = (psi ** 2).sum()
    return {k: float((np.einsum('ab,nb->na', P, psi) ** 2).sum() / tot) for k, P in (('S (xi_A)', Pa), ("S' (xi_M)", Pm), ('A (xi_S)', Ps))}

# even-partial-wave version: for an antisymmetric pair state, even l <-> (S,T) = (0,1) or (1,0)
P0T = (np.eye(4) - TAUW) / 4; P1T = (3 * np.eye(4) + TAUW) / 4
def V_mt13e(r):
    """MT-I/III restricted to even pair waves: V_I in (S=0,T=1), V_III in (S=1,T=0); zero in odd channels."""
    vI, vIII = yuk(r, 1438.72, 513.968), yuk(r, 1438.72, 626.885)
    return (np.einsum('np,pab->nab', vI, np.einsum('pab,pbc->pac', P0W, P1T)) +
            np.einsum('np,pab->nab', vIII, np.einsum('pab,pbc->pac', P1W, P0T)))
POT['mt13e'] = V_mt13e
