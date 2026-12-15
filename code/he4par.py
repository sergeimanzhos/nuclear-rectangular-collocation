"""Process-parallel row evaluation for the 4He centre-nucleon basis (22 Nov 2026).
The cost of a 4He trial is the basis evaluation (49 FD geometries x 24 permutations per point), which runs on one core.
Points are independent: split them into HE4_PROCS chunks, evaluate + QR-accumulate each chunk in a worker process
(he4.accumulate, same row weights), merge the chunk factors by one QR of the stacked R_i (K = Q^T [K_i]).
Same R, K as the sequential accumulation up to rounding (checked against a cached trial before use).
Workers rebuild the basis from (Z, H) (he4bases.centre_basis attaches bas.ZH). HE4_PROCS <= 1 -> sequential."""
import os, numpy as np, scipy.linalg as sla
_POOL = None

def nprocs():
    try: return max(1, int(os.environ.get('HE4_PROCS', '1')))
    except ValueError: return 1

def _pool():
    global _POOL
    if _POOL is None:
        from concurrent.futures import ProcessPoolExecutor
        _POOL = ProcessPoolExecutor(max_workers=min(nprocs(), 61))
    return _POOL

def _basis(ZH):
    import he4bases as hb
    return hb.centre_basis(ZH[0], ZH[1], lammax=ZH[2] if len(ZH) > 2 else None)

def _acc(args):
    import he4
    ZH, X, r, V = args; bas = _basis(ZH)
    return he4.accumulate(bas, X, r, V, batch=max(bas.N, 600))

def _proj(args):
    import he4
    ZH, X, r, V, c = args; B, A = he4.rows(_basis(ZH), X, r, V)
    return B @ c, A @ c

def _chunks(n, P):
    e = np.linspace(0, n, P + 1).astype(int); return [(e[i], e[i + 1]) for i in range(P) if e[i + 1] > e[i]]

def accumulate(bas, X, r, V, R=None, K=None):
    """R, K of the weighted rows (as he4.accumulate), chunks in parallel; R, K given -> continue that accumulation (23 Nov)."""
    P = nprocs(); ZH = getattr(bas, 'ZH', None)
    if P <= 1 or ZH is None:
        import he4; return he4.accumulate(bas, X, r, V, R, K, batch=max(bas.N, 600))
    parts = list(_pool().map(_acc, [(ZH, X[a:b], r[a:b], V[a:b]) for a, b in _chunks(len(X), P)]))
    if R is not None: parts = [(R, K)] + parts
    B = np.vstack([p[0] for p in parts]); A = np.vstack([p[1] for p in parts])
    Q, R = sla.qr(B, mode='economic', overwrite_a=True, check_finite=False)
    return R, Q.T @ A

def project(bas, X, r, V, c):
    """(B c, A c) for the weighted rows at points X (as he4.rows followed by @ c), chunks in parallel."""
    P = nprocs(); ZH = getattr(bas, 'ZH', None)
    if P <= 1 or ZH is None:
        import he4; B, A = he4.rows(bas, X, r, V); return B @ c, A @ c
    parts = list(_pool().map(_proj, [(ZH, X[a:b], r[a:b], V[a:b], c) for a, b in _chunks(len(X), P)]))
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])
