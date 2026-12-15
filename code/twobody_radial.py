# MT-V two-body bound state (threshold for 3-body): -(hb2m) u'' + V u = E u, mu = m/2
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
HB2M = 41.47
def V(r): return (1458.05*np.exp(-3.11*r) - 578.09*np.exp(-1.55*r))/r
def solve(n, R=60.0):
    h = R/(n+1); r = h*np.arange(1, n+1)
    main = 2*HB2M/h**2 + V(r); off = -HB2M/h**2*np.ones(n-1)
    Hm = sp.diags([off, main, off], [-1, 0, 1], format='csc')
    return sla.eigsh(Hm, k=1, sigma=-3, which='LM')[0][0]
es = [solve(n) for n in (20000, 40000, 80000)]
print(es, 'Richardson:', es[2] + (es[2]-es[1])/3)
