"""Four nucleons (4He) with spin and isospin, central forces, total S = 0, T = 0 (Ms = 0, Tz = 0) (10 Dec 2026).
Generalization of spin3.py (triton). Central forces conserve S and T, so Psi(X) lies in the 4-dim space
W = {2 spin singlets} x {2 isospin singlets} at every point; spatial functions stay rotation-invariant (functions of r_ij).
Basis: chi_{jw}(X) = sum_P sgn(P) U_P w g_j(X o P)  (full antisymmetrizer over space + spin + isospin),
g_j = UNsymmetrized centre-nucleon correlated exponentials of he4bases.centre_basis (same exponent rows A and angular
columns, i.e. the same Lambda cap), so the spatially symmetric component reproduces the spinless basis exactly.
KEO by the same 5-point Cartesian finite differences (componentwise), rows weighted by (1 + max(0, V_MTV)/V0)^-1."""
import numpy as np, itertools, numexpr as ne, he4, he4bases as hb

PERM4 = he4.PERM4; PAIRS = he4.PAIRS                     # same order as he4.PAIRPERM
def sgn(p): return int(round(np.linalg.det(np.eye(4)[p])))
SGN = np.array([sgn(p) for p in PERM4], float)

# ---------- 4-particle two-state (spin or isospin) algebra, 16-dim ----------
sx = np.array([[0, 1], [1, 0]], float); sy = np.array([[0, -1j], [1j, 0]]); sz = np.diag([1., -1.]); I2 = np.eye(2)
def op1(o, i):
    m = [I2] * 4; m = list(m); m[i] = o; out = m[0]
    for k in range(1, 4): out = np.kron(out, m[k])
    return out
def dot(i, j): return sum(op1(o, i) @ op1(o, j) for o in (sx, sy, sz)).real
def perm16(p):
    """U for X' = X[:, p] (nucleon k of the new labelling is old nucleon p[k]): |a0 a1 a2 a3> -> |a_p0 a_p1 a_p2 a_p3>."""
    U = np.zeros((16, 16)); idx = lambda a: a[0] * 8 + a[1] * 4 + a[2] * 2 + a[3]
    for a in itertools.product((0, 1), repeat=4):
        b = tuple(a[p[k]] for k in range(4)); U[idx(b), idx(a)] = 1
    return U
def singlets():
    """Orthonormal basis of the two total-0 states (M = 0) of four spins 1/2."""
    Sz = sum(op1(sz, i) for i in range(4)) / 2
    Stot = [sum(op1(o, i) for i in range(4)) for o in (sx, sy, sz)]
    S2 = sum(s @ s for s in Stot).real / 4
    m = np.isclose(np.diag(Sz), 0); sub = np.eye(16)[:, m]
    w, v = np.linalg.eigh(sub.T @ S2 @ sub); return sub @ v[:, np.isclose(w, 0.0)]
SPIN = singlets(); ISO = singlets()
WB = np.kron(SPIN, ISO)                                                      # (256, 4) orthonormal basis of W
UPW = np.array([WB.T @ np.kron(perm16(p), perm16(p)) @ WB for p in PERM4])  # (24, 4, 4)
SIGW = np.array([WB.T @ np.kron(dot(i, j), np.eye(16)) @ WB for i, j in PAIRS])   # sigma_i.sigma_j in W
TAUW = np.array([WB.T @ np.kron(np.eye(16), dot(i, j)) @ WB for i, j in PAIRS])   # tau_i.tau_j in W
P0W = (np.eye(4) - SIGW) / 4; P1W = (3 * np.eye(4) + SIGW) / 4               # pair spin singlet / triplet
P0T = (np.eye(4) - TAUW) / 4; P1T = (3 * np.eye(4) + TAUW) / 4               # pair isospin singlet / triplet

# ---------- potentials: V(r) as (n, 4, 4) ----------
def yuk(r, VR, VA, mR=3.11, mA=1.55): return (VR * np.exp(-mR * r) - VA * np.exp(-mA * r)) / r
def V_mtv(r): return np.einsum('np,ab->nab', yuk(r, 1458.05, 578.09), np.eye(4))
def V_mt13(r):
    """MT-I/III applied locally in all partial waves: V_ij = V_I P0_ij(spin singlet) + V_III P1_ij(spin triplet)."""
    vI, vIII = yuk(r, 1438.72, 513.968), yuk(r, 1438.72, 626.885)
    return np.einsum('np,pab->nab', vI, P0W) + np.einsum('np,pab->nab', vIII, P1W)
def V_mt13e(r):
    """MT-I/III in even pair waves only: V_I in (S=0,T=1), V_III in (S=1,T=0), zero in the odd channels (S=0,T=0), (S=1,T=1)."""
    vI, vIII = yuk(r, 1438.72, 513.968), yuk(r, 1438.72, 626.885)
    return (np.einsum('np,pab->nab', vI, np.einsum('pab,pbc->pac', P0W, P1T)) +
            np.einsum('np,pab->nab', vIII, np.einsum('pab,pbc->pac', P1W, P0T)))
POT = {'mtv': V_mtv, 'mt13e': V_mt13e, 'mt13': V_mt13}
def wrow(r, V0=1000.0): return (1 + np.maximum(he4.V_mtv(r), 0) / V0) ** -1.0

# ---------- S4 irreps of the spin-isospin part (for symmetry fractions of a solution) ----------
def _cycle_type(p):
    seen, out = set(), []
    for i in range(4):
        if i in seen: continue
        n, j = 0, i
        while j not in seen: seen.add(j); j = p[j]; n += 1
        out.append(n)
    return tuple(sorted(out, reverse=True))
CHI22 = {(1, 1, 1, 1): 2, (2, 1, 1): 0, (2, 2): 2, (3, 1): -1, (4,): 0}
P_A = sum(s * U for s, U in zip(SGN, UPW)) / 24             # spin-isospin antisymmetric [1^4] <-> spatially symmetric
P_S = sum(UPW) / 24                                         # spin-isospin symmetric [4] <-> spatially antisymmetric
P_M = 2 * sum(CHI22[_cycle_type(p)] * U for p, U in zip(PERM4, UPW)) / 24   # [2,2] <-> spatial [2,2]

# ---------- basis ----------
class SpinCE:
    """4N functions chi_{jw} built from the spatial functions of a he4bases.SymBasis4 (centre basis)."""
    def __init__(s, sym):
        s.A, s.angcol, s.angfun, s.N = sym.A, sym.angcol, sym.angfun, sym.N; s.nf = 4 * s.N
        s.ZH = getattr(sym, 'ZH', None)
    def _eval(s, r):
        n = len(r); G = np.empty((24, n, s.N))
        for q in range(24):
            rl = r[:, he4.PAIRPERM[q]]; Q = rl @ s.A.T
            G[q] = ne.evaluate('exp(-Q)') * s.angfun(rl)[:, s.angcol] * SGN[q]     # sgn(P) g_j(X o P_q)
        T = np.tensordot(G, UPW, axes=([0], [0]))                                # (n, N, w, c) = sum_q G U_q[w, c]
        return T.transpose(0, 3, 1, 2).reshape(n, 4, s.nf)                       # U_P^T, as in spin3.py
    def __call__(s, X):
        """(n, 4 components, 4N functions); column index = j*4 + w."""
        r = he4.dists(X); blk = int(min(128, max(8, 36000 // max(s.N, 1))))
        if len(r) > blk: return np.concatenate([s._eval(r[i:i + blk]) for i in range(0, len(r), blk)])
        return s._eval(r)

def fdT(bas, X, h=1e-3):
    n = len(X); f = lambda Y: bas(Y.reshape(-1, 4, 3)).reshape(len(Y), -1)
    return he4.fd_T(f, X, h).reshape(n, 4, bas.nf)

def rows(bas, X, r, pots, batch=None):
    """B (4n x nf) and A_k (4n x nf) for each potential name in pots, weighted rows."""
    B = bas(X); TB = fdT(bas, X); w = wrow(r)[:, None, None]
    As = [((TB + np.einsum('nab,nbf->naf', POT[k](r), B)) * w).reshape(-1, bas.nf) for k in pots]
    return (B * w).reshape(-1, bas.nf), As

def sym_fractions(bas, X, c):
    """Probabilities of the spatial-symmetry components of a solution sampled at points X (unweighted)."""
    psi = np.einsum('ncf,f->nc', bas(X), c).real; tot = (psi ** 2).sum()
    return {k: float((np.einsum('ab,nb->na', P, psi) ** 2).sum() / tot) for k, P in
            (('spatially symmetric', P_A), ('spatial [2,2]', P_M), ('spatially antisymmetric', P_S))}

# ---------- diagnostic potentials (10 Dec 2026) ----------
HBARC = 197.327
def _mk(VR, VAI, VAIII, mR, mA, even):
    def V(r):
        vI, vIII = yuk(r, VR, VAI, mR, mA), yuk(r, VR, VAIII, mR, mA)
        if even:
            return (np.einsum('np,pab->nab', vI, np.einsum('pab,pbc->pac', P0W, P1T)) +
                    np.einsum('np,pab->nab', vIII, np.einsum('pab,pbc->pac', P1W, P0T)))
        return np.einsum('np,pab->nab', vI, P0W) + np.einsum('np,pab->nab', vIII, P1W)
    return V
POT['eqv_e'] = _mk(1458.05, 578.09, 578.09, 3.11, 1.55, True)      # V_I = V_III = MT V, even waves: must equal mtv for a sym. state
POT['eqv_a'] = _mk(1458.05, 578.09, 578.09, 3.11, 1.55, False)     # V_I = V_III = MT V, all waves: identical to mtv
POT['orig_e'] = _mk(7.39 * HBARC, 2.64 * HBARC, 3.22 * HBARC, 3.11, 1.555, True)    # MT I/III original dimensionless set
POT['orig_a'] = _mk(7.39 * HBARC, 2.64 * HBARC, 3.22 * HBARC, 3.11, 1.555, False)   # (Hadizadeh et al. 2011, Table 1)
