"""AV8' deuteron by rectangular collocation — first test of the non-central machinery.
Two nucleons (1 = proton, 2 = neutron), 6 Cartesian coordinates, KEO -(hbar^2/2m_p) lap_1 - (hbar^2/2m_n) lap_2 by 5-point FD.
Psi(X) = sum_s psi_s(X) |s>, spin product basis |s1 s2> (4 components); isospin T=0 (tau.tau = -3).
Potential: AV8' operators 1, s.s, S12, L.S (and their tau.tau partners) from av18op; L.S applied by finite differences:
L = -i r x grad_r with grad_r = (grad_1 - grad_2)/2, r = r_1 - r_2, S = (s_1 + s_2)/2.
Basis (exact J=1, M=1): S-type  r^k exp(-zeta r) |up up>,  D-type  r^2 exp(-zeta r) S12(rhat) |up up>.
Complex rectangular collocation with QR accumulation; P_D from the D-type coefficients by 1D quadrature."""
import numpy as np, scipy.linalg as sla, time, sys
from scipy.sparse.linalg import eigs, LinearOperator
import av18, rc3
LPOT = 2
hc, mpi0, mpic, MP, MN, *_ = av18.consts(LPOT)
HB2 = hc ** 2
sx = np.array([[0, 1], [1, 0]], complex); sy = np.array([[0, -1j], [1j, 0]]); sz = np.array([[1, 0], [0, -1]], complex); I2 = np.eye(2)
S1 = [np.kron(s, I2) for s in (sx, sy, sz)]; S2 = [np.kron(I2, s) for s in (sx, sy, sz)]
SIGSIG = sum(a @ b for a, b in zip(S1, S2)); STOT = [(a + b) / 2 for a, b in zip(S1, S2)]
def S12(rhat):                       # (n,4,4)
    s1r = sum(rhat[:, k, None, None] * S1[k] for k in range(3)); s2r = sum(rhat[:, k, None, None] * S2[k] for k in range(3))
    return 3 * s1r @ s2r - SIGSIG[None]
class DeutBasis:
    def __init__(s, zetas, kS=(0, 1), kD=(2,)):
        s.terms = [('S', z, k) for z in zetas for k in kS] + [('D', z, k) for z in zetas for k in kD]; s.N = len(s.terms)
    def __call__(s, X):
        """(n, 4, N) complex values."""
        X = X.reshape(-1, 2, 3); rv = X[:, 0] - X[:, 1]; r = np.linalg.norm(rv, axis=1); rh = rv / r[:, None]
        out = np.zeros((len(X), 4, s.N), complex); Dcol = S12(rh)[:, :, 0]          # S12 |up up>
        for j, (typ, z, k) in enumerate(s.terms):
            f = r ** k * np.exp(-z * r)
            if typ == 'S': out[:, 0, j] = f
            else: out[:, :, j] = f[:, None] * Dcol
        return out
FDW = np.array([-1, 16, -30, 16, -1]) / 12.0; D1W = np.array([1, -8, 0, 8, -1]) / 12.0; FDS = np.array([-2, -1, 0, 1, 2])
def derivs(f, X, h=1e-3):
    """T f (kinetic, componentwise) and grad_rel f (n,3,...) by FD over the 6 Cartesian coordinates."""
    n = len(X); Xf = X.reshape(n, 6); f0 = f(X); T = np.zeros_like(f0); G = np.zeros((n, 6) + f0.shape[1:], complex)
    for i in range(6):
        m = MP if i < 3 else MN
        acc2 = FDW[2] * f0; acc1 = 0
        for sft, w2, w1 in zip(FDS, FDW, D1W):
            if sft == 0: continue
            Xd = Xf.copy(); Xd[:, i] += sft * h; fd = f(Xd.reshape(n, 2, 3)); acc2 = acc2 + w2 * fd; acc1 = acc1 + w1 * fd
        T += -HB2 / (2 * m) * acc2 / h ** 2; G[:, i] = acc1 / h
    grad_rel = (G[:, 0:3] - G[:, 3:6]) / 2
    return f0, T, grad_rel
KW = 0.0                    # row weight exp(KW * r): makes tail rows count in relative terms
def rows(bas, X):
    n = len(X); B, T, g = derivs(bas, X)
    rv = X[:, 0] - X[:, 1]; r = np.linalg.norm(rv, axis=1); rh = rv / r[:, None]
    v = np.array([av18.av18op(LPOT, x)[:8] for x in r]); tt = -3.0                    # T = 0
    vc, vs, vt, vls = v[:, 0] + tt * v[:, 1], v[:, 2] + tt * v[:, 3], v[:, 4] + tt * v[:, 5], v[:, 6] + tt * v[:, 7]
    Vloc = vc[:, None, None] * np.eye(4) + vs[:, None, None] * SIGSIG + vt[:, None, None] * S12(rh)
    # L_k f = -i (r x grad_rel f)_k ; L.S f = sum_k S_k L_k f
    Lf = -1j * np.stack([rv[:, 1, None, None] * g[:, 2] - rv[:, 2, None, None] * g[:, 1],
                         rv[:, 2, None, None] * g[:, 0] - rv[:, 0, None, None] * g[:, 2],
                         rv[:, 0, None, None] * g[:, 1] - rv[:, 1, None, None] * g[:, 0]], 1)      # (n,3,4,N)
    LS = sum(np.einsum('ab,nbf->naf', STOT[k], Lf[:, k]) for k in range(3))
    A = T + np.einsum('nab,nbf->naf', Vloc, B) + vls[:, None, None] * LS
    w = np.exp(KW * r)[:, None, None]; B = B * w; A = A * w
    return B.reshape(-1, bas.N), A.reshape(-1, bas.N)
def accumulate(bas, X, R=None, K=None, batch=400):
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch])
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q, R = sla.qr(B, mode='economic'); K = Q.conj().T @ A
    return R, K
def solve(R, K, nev=3, sigma=-3.0, thr=1e-11):
    U, s, Vh = np.linalg.svd(R); keep = s > thr * s[0]; Uk, sk, Vk = U[:, keep], s[keep], Vh[keep].conj().T
    A = (Uk.conj().T @ K @ Vk) / sk[None, :]; lu = sla.lu_factor(A - sigma * np.eye(len(A)))
    op = LinearOperator(A.shape, matvec=lambda x: sla.lu_solve(lu, x), dtype=complex)
    nu, vec = eigs(op, k=min(nev, len(A) - 2), which='LM', tol=1e-12); E = sigma + 1 / nu; o = np.argsort(E.real)
    return E[o], (Vk / sk[None, :]) @ vec[:, o], int(keep.sum())
def points(start, n, a=0.25, rmax=25.0, rmin=0.02):
    u = rc3.r2seq(np.arange(start, start + n), 3)
    r = rmin - np.log(1 - u[:, 0] * (1 - np.exp(-a * rmax))) / a; ct = 2 * u[:, 1] - 1; ph = 2 * np.pi * u[:, 2]
    st = np.sqrt(1 - ct ** 2); d = np.stack([st * np.cos(ph), st * np.sin(ph), ct], 1) * r[:, None]
    return np.stack([d / 2, -d / 2], 1)
def PD(bas, c):
    rg = np.linspace(1e-4, 60, 60001); S = 0; D = 0
    for j, (typ, z, k) in enumerate(bas.terms):
        f = rg ** k * np.exp(-z * rg)
        if typ == 'S': S = S + c[j] * f
        else: D = D + c[j] * f
    nS = np.trapezoid(np.abs(S) ** 2 * rg ** 2, rg); nD = 8 * np.trapezoid(np.abs(D) ** 2 * rg ** 2, rg)   # <|S12 chi|^2>_angles = 8
    return nD / (nS + nD)
if __name__ == '__main__':
    zetas = list(np.round(0.15 * 1.8 ** np.arange(9), 4))
    bas = DeutBasis(zetas); print('N =', bas.N, 'functions; exponents', zetas, flush=True)
    # checks: FD KEO vs analytic for exp(-z r) (relative motion), and L.S on an S-state is zero
    Xc = points(5000, 50); z = 0.7
    f = lambda Y: np.exp(-z * np.linalg.norm(Y.reshape(-1, 2, 3)[:, 0] - Y.reshape(-1, 2, 3)[:, 1], axis=1))[:, None].astype(complex)
    f0, T, g = derivs(f, Xc); r = np.linalg.norm(Xc[:, 0] - Xc[:, 1], axis=1); mu = MP * MN / (MP + MN)
    ex = -HB2 / (2 * mu) * (z * z - 2 * z / r) * f0[:, 0]
    print('check: FD KEO vs analytic (relative motion): %.1e' % (np.abs(T[:, 0] - ex).max() / np.abs(ex).max()))
    t0 = time.time(); R = K = None; done = 0
    for M in (1000, 2000, 4000):
        R, K = accumulate(bas, points(1, M)[done:], R, K); done = M
        E, C, nk = solve(R, K)
        print(f"AV8' deuteron collocation N={bas.N} M={M}: E0 = {E[0].real:.6f} MeV (Im {E[0].imag:.1e}), P_D = {100*PD(bas, C[:, 0]):.3f}% "
              f"| exact -2.242211 MeV, 5.776% | next eigenvalues {np.round(E[1:].real, 3)} | kept {nk} | {time.time()-t0:.0f}s", flush=True)
