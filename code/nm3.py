
"""Normal-coordinate basis for 3 nucleons: Gaussians in Eckart-projected Cartesian normal modes.
Q_k(X) = e_k . (R_Eckart(X) X_cm - X0), with e_k the 3 internal normal-mode vectors at the
equilateral minimum of the potential. Rotation/translation invariant by construction (the Eckart
rotation removes orientation); permutation symmetry by summing over the 6 permutations.
"""
import numpy as np, itertools, scipy.linalg as sla, rc3
PERMS = np.array(list(itertools.permutations(range(3))))

def eckart_R(Xc, X0):
    """Proper rotation minimising |R Xc - X0| (Kabsch), batched: Xc (n,3,3) -> R (n,3,3)."""
    C = np.einsum('nia,nib->nab', Xc, np.broadcast_to(X0, Xc.shape))      # (n,3,3)
    U, S, Vt = np.linalg.svd(C)
    d = np.sign(np.linalg.det(np.einsum('nab,nbc->nac', U, Vt)))
    D = np.zeros_like(U); D[:, 0, 0] = D[:, 1, 1] = 1.0; D[:, 2, 2] = d
    return np.einsum('nab,nbc,ncd->nad', U, D, Vt).transpose(0, 2, 1)     # R = (U D Vt)^T

class NMBasis:
    """phi_j(X) = sum_P exp(-1/2 sum_k (Q_k(X o P) - Qc_jk)^2 / w_k^2)."""
    def __init__(s, X0, modes, widths, Qc):
        s.X0 = X0; s.E = modes            # modes (9,3) orthonormal internal mode vectors
        s.w = np.asarray(widths, float); s.Qc = np.asarray(Qc, float); s.N = len(Qc)
        s.iw = 1.0 / s.w ** 2
    def Q(s, X):
        X = X.reshape(-1, 3, 3); Xc = X - X.mean(1, keepdims=True)
        R = eckart_R(Xc, s.X0)
        d = (np.einsum('nab,nib->nia', R, Xc) - s.X0[None]).reshape(len(X), 9)
        return d @ s.E                                                    # (n,3)
    def __call__(s, X):
        X = X.reshape(-1, 3, 3); n = len(X); out = np.zeros((n, s.N))
        for p in PERMS:
            q = s.Q(X[:, p])                                              # (n,3)
            z = ((q[:, None, :] - s.Qc[None]) ** 2 * s.iw[None, None, :]).sum(2)
            out += np.exp(-0.5 * z)
        return out

def rows(bas, X, V, row=None):
    row = row or rc3.ROW
    B = bas(X); A = rc3.fd_T(bas, X) + V[:, None] * B
    if row['V0']:
        w = (1 + np.maximum(V, 0) / row['V0'])[:, None] ** (-row['q']); B = B * w; A = A * w
    return B, A

def accumulate_qr(bas, X, V, R=None, K=None, batch=None):
    batch = batch or max(bas.N, 400)
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], V[a:a + batch])
        if R is not None: B = np.vstack([R, B]); A = np.vstack([K, A])
        Q_, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False); K = Q_.T @ A
    return R, K

def residual(bas, X, V, E, C, batch=500):
    num = np.zeros(len(E)); den = np.zeros(len(E))
    for a in range(0, len(X), batch):
        B, A = rows(bas, X[a:a + batch], V[a:a + batch], rc3.VALROW)
        P = B @ C; Rr = A @ C - P * E[None, :]
        num += (np.abs(Rr) ** 2).sum(0); den += (np.abs(P) ** 2).sum(0)
    return np.sqrt(num / den)
