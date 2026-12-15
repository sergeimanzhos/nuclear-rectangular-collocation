"""Pair correlation (Jastrow) factor from the MT-V two-body radial equation:
f(r) = 1 - (1 - Rhat(r)) * exp(-(r/rh)^4),  Rhat = R / R(r_peak) (two-body solution at energy EJ).
f(0) = Rhat(0), f'(0)/f(0) = Kato cusp of the pair potential; f -> 1 beyond ~2 rh. Quintic spline (C4) for clean FD."""
import numpy as np, rc3
from scipy.integrate import solve_ivp
from scipy.interpolate import make_interp_spline
HB2M = rc3.HB2M
def V2(r): return (1458.05 * np.exp(-3.11 * r) - 578.09 * np.exp(-1.55 * r)) / r
def radial(EJ=-0.414, rmax=8.0):
    Z = 1458.05 - 578.09; a2 = Z / (2 * HB2M); r0 = 1e-5
    rhs = lambda r, y: [y[1], (V2(r) - EJ) / HB2M * y[0]]
    sol = solve_ivp(rhs, (r0, rmax), [r0 + a2 * r0 ** 2, 1 + 2 * a2 * r0], method='DOP853', rtol=1e-12, atol=1e-14, dense_output=True)
    return sol
def make_f(rh=0.8, EJ=-0.414):
    sol = radial(EJ); rg = np.linspace(1e-5, 6.0, 6001); u = sol.sol(rg)[0]; R = u / rg
    ip = np.argmax(R[rg < 3]); Rh = R / R[ip]
    f = 1 - (1 - Rh) * np.exp(-(rg / rh) ** 4)
    sp = make_interp_spline(rg, f, k=5)
    def fun(r):
        r = np.asarray(r); out = np.ones_like(r); m = r < 6.0; out[m] = sp(r[m]); return out
    fun.cusp = (sp(1e-3, 1) / sp(1e-3)); fun.f0 = float(sp(1e-5)); return fun
class JBasis:
    def __init__(s, base, f): s.base, s.f, s.N = base, f, base.N
    def __call__(s, r): return s.base(r) * np.prod(s.f(r), axis=1)[:, None]
if __name__ == '__main__':
    for rh in (0.6, 0.8, 1.0, 1.3):
        f = make_f(rh); print(f'rh={rh}: f(0)={f.f0:.3f} cusp f\'/f at 0 = {f.cusp:.2f} fm^-1; f(0.3)={f(np.array([0.3]))[0]:.3f} f(1)={f(np.array([1.0]))[0]:.4f} f(2)={f(np.array([2.0]))[0]:.5f}')
    # FD check of the KEO on f(r12) alone: -(hb2m)(f''+2f'/r) via spline derivatives
    f = make_f(0.8); import numpy as np
    rng = np.random.default_rng(0); X = rc3.X_of_shape(rng.uniform(0.05, 2.5, 40), rng.uniform(0.3, 2, 40), rng.uniform(-1, 1, 40))
    sp_r = rc3.dists(X)[:, 0]; eps = 1e-5
    d1 = (f(sp_r + eps) - f(sp_r - eps)) / (2 * eps); d2 = (f(sp_r + eps) - 2 * f(sp_r) + f(sp_r - eps)) / eps ** 2
    ex = -HB2M * (d2 + 2 * d1 / sp_r); fd = rc3.fd_T(lambda Y: f(rc3.dists(Y)[:, :1]), X)[:, 0]
    print('FD-KEO on f(r12) vs radial formula: max rel', np.abs(fd - ex).max() / np.abs(ex).max())

KATO = (1458.05 - 578.09) / (2 * HB2M)        # MT-V pair cusp f'(0)/f(0), fm^-1
def make_cusp(b=0.2):
    """Smooth cusp factor f(r) = 1 - c exp(-r/b), with c fixed by the exact cusp: c/(b(1-c)) = KATO.
    Monotonic, no healing region; b sets the range (small b: pure cusp patch, b~0.9: full correlation hole)."""
    return Cusp(b)
class Cusp:
    """f(r) = 1 - c exp(-r/b) as a picklable object (bases are sent to worker processes)."""
    def __init__(s, b): s.b = b; s.c = KATO * b / (1 + KATO * b); s.f0 = 1 - s.c; s.cusp = KATO
    def __call__(s, r): return 1 - s.c * np.exp(-np.asarray(r) / s.b)
