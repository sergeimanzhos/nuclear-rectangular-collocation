"""Two structured 4He bases, both symmetrized over the 24 permutations, all factors written via the six distances.
Labelled pair order: PAIRS = (01, 02, 03, 12, 13, 23).
 centre : exp(-za r01 - zb r02 - zd r03 - eta (r12 + r13 + r23)) * {1, cos th_12@0, cos th_13@0, cos th_23@0}
 chain  : nucleons p1=0, p2=1, n1=2, n2=3; bonds 01 (p-p), 02 (p1-n1), 13 (p2-n2); non-bonded 03, 12, 23 get eta;
          angular: P_l1(cos th1) P_l2(cos th2) D^k, th1 = n1-p1-p2, th2 = p1-p2-n2, D = cos(dihedral) sin th1 sin th2."""
import numpy as np, itertools, numexpr as ne, he4
I = {p: k for k, p in enumerate(he4.PAIRS)}
def cosang(r, c, i, j):          # angle at nucleon c between directions to i and j
    a, b, d = r[:, I[tuple(sorted((c, i)))]], r[:, I[tuple(sorted((c, j)))]], r[:, I[tuple(sorted((i, j)))]]
    return np.clip((a * a + b * b - d * d) / (2 * a * b), -1, 1)
def ang_centre(r):
    return np.stack([np.ones(len(r)), cosang(r, 0, 1, 2), cosang(r, 0, 1, 3), cosang(r, 0, 2, 3)], 1)
def ang_chain(r):
    r01, r02, r03, r12, r13, r23 = r.T
    c1 = np.clip((r02 ** 2 + r01 ** 2 - r12 ** 2) / (2 * r02 * r01), -1, 1)
    c2 = np.clip((r01 ** 2 + r13 ** 2 - r03 ** 2) / (2 * r01 * r13), -1, 1)
    b12 = -(r02 ** 2 + r01 ** 2 - r12 ** 2) / 2; b23 = -(r01 ** 2 + r13 ** 2 - r03 ** 2) / 2; b13 = (r01 ** 2 + r23 ** 2 - r03 ** 2 - r12 ** 2) / 2
    D = (b12 * b23 - b13 * r01 ** 2) / (r02 * r01 ** 2 * r13)
    cols = {}
    for l1, l2, k in itertools.product((0, 1), (0, 1), (0, 1)):
        cols[(l1, l2, k)] = (c1 if l1 else 1.0) * (c2 if l2 else 1.0) * (D if k else 1.0) * np.ones(len(r))
    return cols
class SymBasis4:
    def __init__(s, A, angid, angfun):
        s.A, s.angid, s.angfun, s.N = np.asarray(A, float), list(angid), angfun, len(A)
    def __call__(s, r):
        # Evaluate in blocks of points whose (points x N) arrays stay in the CPU cache (22 Nov 2026): 2.5-4x faster on the
        # workstation than whole-chunk arrays, bitwise identical results. Block ~ 36000/N points (64 for N = 560, 21 for 1680).
        blk = int(min(128, max(16, 36000 // max(s.N, 1))))
        if len(r) > blk: return np.vstack([s._eval(r[i:i + blk]) for i in range(0, len(r), blk)])
        return s._eval(r)
    def _eval(s, r):
        out = 0
        for q in range(24):
            rl = r[:, he4.PAIRPERM[q]]; G = rl @ s.A.T; E = ne.evaluate('exp(-G)')
            ang = s.angfun(rl); M = np.stack([ang[k] for k in s.angkeys], 1) if isinstance(ang, dict) else ang
            out = out + E * M[:, s.angcol]
        return out
def centre_basis(Z, H, lmax_total=1, lammax=None):
    """lammax: drop combinations whose total decay rate Lambda = za + zb + zd + 3 eta exceeds lammax (fm^-1), because the
    collocation points (and sigma) do not sample such steep functions (22 Nov 2026: Lambda > 10 -> carried by 1-8 points)."""
    A, aid = [], []
    for za, zb, zd in itertools.combinations_with_replacement(Z, 3):
        for eta in H:
            if lammax and za + zb + zd + 3 * eta > lammax + 1e-12: continue
            for a in (range(4) if lmax_total >= 1 else [0]):
                A.append([za, zb, zd, eta, eta, eta]); aid.append(a)
    b = SymBasis4(A, aid, ang_centre); b.angkeys = None; b.angcol = np.array(aid); b.ZH = (list(Z), list(H), lammax); return b
def chain_basis(Z, H, angs=((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1))):
    A, aid = [], []
    for za in Z:
        for zb, zc in itertools.combinations_with_replacement(Z, 2):
            for eta in H:
                for a in angs:
                    A.append([za, zb, eta, eta, zc, eta]); aid.append(a)
    b = SymBasis4(A, aid, ang_chain); b.angkeys = sorted(set(aid)); b.angcol = np.array([b.angkeys.index(a) for a in aid]); return b
