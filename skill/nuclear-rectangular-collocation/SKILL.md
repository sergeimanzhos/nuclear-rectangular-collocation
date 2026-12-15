---
name: nuclear-rectangular-collocation
description: Solve the nuclear few-body Schroedinger equation (deuteron, triton/3H, 3He, 4He) by rectangular collocation with an exact KEO applied by Cartesian finite differences, correlated-exponential bases in the interparticle distances, spin-isospin (spinor) antisymmetrization, pair S-wave projection of local potentials, and V-dependent collocation-point densities. Use whenever the user wants bound-state energies or wavefunctions of few-nucleon systems with local NN potentials (Malfliet–Tjon V, Malfliet–Tjon I/III, Minnesota, Volkov, Argonne AV4'/AV6'/AV8'/AV18, local chiral), wants to adapt the vibrational rectangular-collocation method (rectangular-collocation-vib) to nucleons, or asks about collocation with spin, triton benchmarks, or the nuclear Schroedinger equation, even if "collocation" is not named.
---

# Rectangular collocation for the nuclear Schroedinger equation

This is the nuclear counterpart of `rectangular-collocation-vib`. Read that skill too if it is available:
the core machinery (rectangular M > N collocation, R2 quasi-random points, accumulated square matrices,
shift-invert eigensolver, validation residual, convergence in M and N) is identical. This file records
what changes for nucleons and the lessons from the triton and 4He work (Oct 2026; v5, 28 Oct 2026; v7, 19 Nov 2026:
triton basis optimization with the variance criterion, Windows process pool, manuscript equations; v8, 20 Nov 2026: reducing N
by pruning + exponent re-optimization; v10, 23 Nov 2026: 4He redo (rho_max, Lambda cap, V_max); **v11, 15 Dec 2026: 4He production
protocol (winsorized sigma, fit V_max 1e5 vs criterion V_max 1e4, sampling tests, final N/M/V_max series), 4He spinor
calculations, Malfliet–Tjon I/III in even waves, all waves and pair S waves (S-wave projection, sections 5 and 5a), two-socket
workstation practice**). Where an older statement conflicts with a v11 one, the v11 one holds.

Units: fm and MeV, hbar^2/m = 41.47 MeV fm^2 (equal nucleon masses). Always spell out potential names
(Malfliet–Tjon V, not "MT-V"). Do not start calculations on a "can you ...?" question; answer it and wait
for an explicit go-ahead.

## 0. Environment and scripts

`scripts/` (numpy, scipy, numexpr; `pip install numexpr --break-system-packages`):

| File | Content |
|---|---|
| `rc3.py` | spinless 3-body core: geometry, distances, FD KEO, point sampler, bases (log, plain Gaussian), QR accumulation, solvers, residual, designer test, Malfliet–Tjon V |
| `spin3.py` | spin-isospin version for central forces: 4-dim S=T=1/2 space, antisymmetrized basis, Malfliet–Tjon V / I-III (all waves, even waves) |
| `run.py`, `spinrun.py` | drivers (spinless / spin); `run.py` defaults = best settings found; `run.VAL` is the fixed validation density |
| `reproduce.py` | re-runs the headline results against recorded values (`--full` for long runs) |
| `jastrow.py` | pair-correlation factors (two-body healed solution; analytic cusp factor) |
| `nred.py`, `nred_run.py` | reducing N (v8): pruning, stochastic selection, exponent re-optimization of a pruned set (`python nred_run.py <tag> reopt 7x4l1 90`) |
| `nred_final.py`, `nred_final_run.py`, `figtriton2.py` | final evaluation of the reduced sets (Tables 2–3, V_max series) and Figure 1 (v3) |
| `checks.py`, `spincheck.py` | mandatory checks (section 6) |
| `potentials/av18pot.f` | official Argonne AV18 / AV8′ / AV6′ / AV4′ routine (section 11) |
| `twobody_radial.py` | two-body radial ODE reference (thresholds, deuteron) |
| `ho1.py`, `ho4.py` | harmonic-trap multi-level test with exact spectrum |
| `slater3.py` | triton correlated exponentials `SlaterL0` (best basis), plus space-fixed Slater x Ylm, Hylleraas and hydrogen-like tests |
| `spincorr.py` | correlated exponentials inside the space+spin+isospin antisymmetrizer |
| `he4.py`, `he4bases.py` | four nucleons: 12-coordinate FD KEO, samplers, shared-list `CorrExp4`, centre-nucleon and chain bases, local-energy deviation, gradient rows |
| `slatercheck.py`, `he4check.py`, `elcheck.py` | checks for the Slater basis, the 4-body code, and the local-energy criterion |
| `nm3.py`, `nmopt.py` | Eckart normal-coordinate basis and its re-tuning driver (tested, rejected; section 2) |
| `triton_scan.py`, `he4_scan.py` | convergence drivers: N, M and V_max series for the triton and 4He |
| `he4_cond.py`, `he4_prod.py` | 4He singular-value spectra vs M; production M-series at tight thresholds, saving R/K per checkpoint |
| `he4_N_thr.py`, `he4_V_thr.py` | 4He N- and V_max-series solved at thresholds 1e-11...1e-14 |
| `triopt.py` | triton basis optimization core: optimization/validation point sets, criterion (`CRIT` = var / median / s0), process-pool TSQR (`TRIOPT_PROCS`), Gaussian families grown in N |
| `trigrow.py` | growth of the correlated-exponential (`ce`) and space-fixed Slater (`slater`) exponent lists; `TRIGROW_CE_START`, `TRIGROW_CE_RESUME`, `TRIGROW_SL_START` |
| `trifinal.py` (+ `trifinal_body.py`) | merges all grow.json under `TRIOPT_DIR` into final.json (Tables 1-3, l_max scan, M and V_max series, spin rows); guarded wrapper for Windows spawn |
| `figtriton.py` | triton-only Figure 1 (a: E0 vs N, b: E0 vs M, c: E0 vs V_max), drawn at print size (9 x 3.9 in, fonts 14-15 pt -> ~10 pt at 6.5 in) |
| `figtriton5.py` | final manuscript Figure 1 (reduced 7 x 4, l <= 1 sets, N = 50-120; `NMAX_PLOT=120`) |
| **v11, 4He (spinless, Malfliet–Tjon V)** | |
| `he4par.py` | process-parallel row evaluation + QR merge for the centre basis (`HE4_PROCS` workers; identical R, K to the sequential code) |
| `he4sig.py` | point sets with a given rho_max (fit R2 start 1, optimization 3e7, validation 1e7), quadrature weights, sigma, R, median |
| `he4vmax.py` | Lambda-capped centre basis (`basis(Z, H)`), `solve`, `sig`, and `robust` = winsorized sigma_w (section 7) |
| `he4_cd_vmax.py` | coordinate-descent exponent optimization (x0.95/1.05, then x0.99/1.01), `--crit win10` = sigma_w, resumable jsonl cache |
| `he4_prod_vmax.py` | production: M series x rho_max {10,12,14}, thr 1e-13/1e-14, `--vmax_fit` (fit points) separate from `--vmax` (sigma_w/validation) |
| `he4_crit_test.py`, `he4_vmax_swap.py`, `he4_symzone_test.py` | criterion test (plain / trimmed / sigma_0.2 / winsorized), fit-V_max diagnostic, symmetry-zone sampling test |
| `fighe4.py` | manuscript Figure 2 (4He: a E0 vs N, b vs M, c vs fit V_max) |
| **v11, spinor and Malfliet–Tjon I/III** | |
| `he4spin.py`, `he4spincheck.py` | 4He spinor basis (S = T = 0: 2 spin x 2 isospin singlets, 4N functions), potentials mtv / mt13e / mt13, checks |
| `he4spin_prod.py` | 4He spinor production (rows in workers with 1 BLAS thread, QR in the main process with many; potentials via `HE4SPIN_POTS`) |
| `tri_spin_mt13.py` | triton spinor correlated exponentials (7 x 4, l <= 1, 224 x 4 functions) with mtv, mt13e, mt13 and the original parameter set |
| `tri_swave.py`, `he4_swave.py` | Malfliet–Tjon I/III restricted to pair S waves by quadrature projection (section 5a) for the triton and 4He |

A 1-core / 4 GB container handles the spinless triton (N <= 2000) and the spin triton up to N ~ 1000
(4000 functions, ~5 min/run). Larger runs belong on a multi-core workstation. Long scans: launch with
`setsid nohup python script.py > log 2>&1 < /dev/null &` and poll; plain `&` jobs die with the shell, and
single tool calls time out at ~300 s. Never `pkill -f name` from a shell whose command line contains `name`.

**Windows workstation (48 cores, 208 GB; Oct 2026).** (i) Run scripts with `PYTHONPATH` (or `NUC_CODE` for the scan
drivers) pointing at the code directory; the script-directory import of `rc3` does not resolve in the sandbox.
(ii) Processes, not threads, for CPU-bound basis evaluation. Threads were GIL-bound (~1.6 of 48 cores busy).
`ProcessPoolExecutor` WORKS when launched from a normal shell (Nov 2026; it failed with WinError 5 only inside the earlier
sandbox): max_workers <= 61 on Windows (larger raises ValueError), the entry script needs an `if __name__ == '__main__'`
guard (spawn re-imports it; see trifinal.py -> trifinal_body.py), and everything sent to workers must be picklable (module-level
classes, no closures: jastrow.Cusp). triopt.tsqr_r splits the M rows into chunks, QR-accumulates each in a worker and merges
the R factors by QR: 25x faster than threads with TRIOPT_PROCS=60. Module globals such as
`rc3.ROW` are shared by threads: pass row weights explicitly (`nm3.accumulate_qr(..., row=)`). (iii) `OMP_NUM_THREADS`
is read when BLAS loads: set it in the environment of a new process, not mid-session. (iv) 4He: the cost is basis evaluation
(49 FD displacements x 24 permutations per point), which threads and numexpr do not parallelize; split the POINTS over worker
processes instead (`he4par.py`, `he4spin_prod.py`: interleaved chunks X[i::P], each worker evaluates rows with 1 BLAS thread,
the main process does the QR with many BLAS threads). (v) Stopping a tracked cell does NOT kill a child started with
`subprocess.run`/`Popen`; it kept running and wrote results the user had declined. Use a stop file checked between checkpoints,
or kill the child PID. (vi) Extracting the handoff zip with `extractall` fails on the 260-character path limit (long PDF names):
extract member by member with shortened names.

**Two-socket Windows workstation (v11; 2 x Xeon 6240R = 96 logical CPUs in two processor groups / NUMA nodes, 208 GB).**
- A process sees only its own processor group (48 logical CPUs). Use one job per node: launch through a .cmd file with
  `start "" /NODE n /AFFINITY 0xFFFFFFFFFFFF /B /WAIT python -u script.py ...`, 36 workers per node (`HE4_PROCS=36`), workers with
  `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`, the main process with ~24 BLAS threads for the QR. Two such jobs used 89-94 % of the machine.
- Launch long jobs detached with WMI (`Invoke-CimMethod Win32_Process -MethodName Create -Arguments @{CommandLine='cmd /c job.cmd'}`):
  they survive the app or shell ending. Chain several runs in one .cmd and write a `*.done` file at the end; wait for that file.
- **Pool shutdown**: after `os._exit(0)` (used because `pool.shutdown()` hung) the pool workers stayed alive as orphans (108 idle
  python processes after three runs). Terminate them explicitly before exiting: `for p in list(ex._processes.values()): p.terminate()`.
  Before starting new jobs, list python processes with their parent PIDs and stop only orphans of your own finished jobs.
- CPU cap requested by the user (e.g. "75 %"): Task Manager shows "% Processor Utility", ~1.2x the busy time (turbo); with affinity
  masks of 28 of 48 CPUs per socket the utility read 60-81 %. A cap costs ~35-40 % run time; a watcher script can apply affinity to
  worker processes started later. User default: keep all cores busy (~75 %), parallel by default.
- Timing example (7 x 5, N = 1348 -> 5392 spinor functions, M = 40 000 -> 160 000 rows, 36 workers per node, both nodes busy):
  S-wave projected rows (6 x 12 and 8 x 16 sphere nodes in one pass) 6700-9600 s, QR 210-250 s, solves a few minutes.

## 1. Kinetic energy: always Cartesian FD

Apply T = -(hbar^2/2m) sum over all 3A Cartesian coordinates by a 5-point stencil (h = 1e-3 fm; plateau
1e-3 to 3e-3 fm, FD error ~5e-10). For each point and coordinate, displace, recompute the internal
coordinates of the displaced geometry, evaluate the basis. This is the defining feature of the method:
any basis in any internal coordinates, no KEO derivation. With translation-invariant bases the CM term
vanishes automatically; with rotation-invariant bases (functions of distances only) no frame is needed and
there are no Eckart-type singularities. The only singular geometries are coincidences r_ij -> 0, kept out by
r_min = 0.02 fm >> h.

## 2. Coordinates and basis

Use the interparticle distances r_ij (complete for A = 3, 4). Permutations of nucleons permute the distances,
so (anti)symmetrization is a sum over A! permuted copies.

Basis ranking (triton and 4He work, Oct 2026):
1. **Correlated exponentials** (default). Triton: phi = sum_P exp(-za r_c1 - zb r_c2 - zc r_12) P_l(cos theta_c), with
   za, zb from an "orbital" list and zc from a separate "correlation" list that includes 0; theta_c is the angle at the
   centre nucleon (from the distances by the law of cosines); l <= 1-3. Optimized 5x5 lists (N=150) give ~1 keV;
   zeta {0.27,0.61,1.20,3.86,6.64}, zc {0,0.31,1.19,3.04,6.56} fm^-1. The correlation exponent is essential; several
   exponents are needed (core ~0.3 fm, attraction ~0.65 fm, size several fm). These are the Slater-type functions
   variational methods avoid (integrals); collocation needs no integrals.
   4He: centre-nucleon form exp(-za r_c1 - zb r_c2 - zd r_c3 - eta(r_12+r_13+r_23)) x {1, cos of the 3 angles at c};
   7 orbital x 5 correlation exponents (N=1680) give -31.356 MeV stable to 3 keV. A chain (Z-matrix-like) form with a
   dihedral factor cos(phi) sin th1 sin th2 (smooth, from distances) has smaller local errors but needs M/N >> 10.
   A single exponent list shared by all six pairs fails for 4He.
2. Plain Gaussians in r_ij: fine for smooth problems (harmonic trap, 1 keV), slow for Yukawa cores (triton +0.036 MeV with N=2000).
3. Do not use: space-fixed exp(-zeta r) Y_lm products (need orientation sampling, not rotation-invariant, singular for l>0),
   Hylleraas / hydrogen-like polynomial x one exponent, fixed Jacobi/cusp factors (all worse; details in RESULTS.md).
   **Eckart normal coordinates** Q_k = e_k . (R_Eckart X_cm - X0) (as in vibrational collocation) also fail, even after
   re-optimizing point density, centres and widths for them (79 runs): the Kabsch/Eckart rotation is non-differentiable at
   collinear geometries, the FD KEO has no plateau in h there (relative change 0.12-0.88 for h = 3e-2...1e-4 fm, vs 2e-9 to 9e-7 for generic geometries), ~4% of
   production points have triangle area < 0.05 fm^2, and E0 is non-monotone in N (-8.42 / -8.04 MeV at N = 1000 / 1500).
   Useful by-product: harmonic lengths sqrt(41.47/hbar*omega) at the equilateral minimum (r* = 0.887 fm; hbar*omega =
   194.9, 194.9, 275.6 MeV) are 0.39-0.46 fm and bracket the empirically tuned Gaussian width b = 0.4 fm.
   General rule: whenever the coordinates change, re-optimize point placement (V_max and density), centre placement and
   widths before comparing bases.

Centres must be physical geometries: sample Cartesian/Jacobi configurations and take their distances (never
R2 directly in distance space, which violates the triangle inequalities). Centre region V <= Ec: Ec ~ 300 MeV
for Malfliet–Tjon; for multi-level problems Ec ~ the top target level (low Ec over-packs and ruins upper levels).

## 3. Collocation points: density is a weight function

As M -> infinity, the point density w(X) is the weight of the least-squares problem: any positive w is exact
when the exact state is in the span; otherwise w decides where the error goes. Recipe:
- Sample R2 in shape space (r12, |xi2|, cos theta) for rotation-invariant bases; add one extra R2 dimension u
  and accept if u <= g(V) h(rho) (stays quasi-random).
- g(V) = ((Vmax - V)/(Vmax - Vmin))^p, h(rho) = exp(-2 kw rho), rho <= rho_max. Working values:
  Vmax = 1e5 MeV (i.e. the whole core), p = 0.25, kw = 0.2 fm^-1, rho_max = 8 fm.
- **The points must cover the whole region where psi is non-negligible, including the core.** With points
  restricted to V <= 300 MeV the validation residual was 0.02 MeV while E0 was off by 0.9 MeV: collocation on a
  truncated region has no boundary condition. The Malfliet–Tjon cores are soft (psi(0) ~ 12% of the peak).
- Balance core rows with row weights (1 + max(V,0)/V0)^-1, V0 ~ 1000 MeV; without them, rows with V ~ 1e4 MeV
  dominate.
- For a smooth trap: uniform density in V <= Vmax with Vmax ~ 1.3 x top level (molecular recipe).
- **When the basis changes substantially (e.g. N is substantially increased), re-check the point ranges, in
  particular rho_max.** Larger sets contain more diffuse functions; beyond the point region they are unconstrained,
  and validation points with the same (become too low) rho_max may not see it. Example: for Malfliet–Tjon V
  triton, with 7 × 4, l ≤ 1 correlated exponentials, a rho_max of about 12 fm is required to get a dE = −0.13 keV
  (reference −8.25273 MeV, Faddeev, Varga & Suzuki 1995, https://doi.org/10.1103/PhysRevC.52.2885) with N = 200
  (M = 3000), while rho_max = 8 fm gives dE = −1.2 keV because the shorter point set does not sample the added
  more diffuse functions.

The validation set uses a FIXED density (`run.VAL`, covering the core) and fixed row weights
(`rc3.VALROW`); never tune it.

**v11 (4He) point rules.**
- Fit-point V_max and criterion-point V_max are separate choices. 4He 7 x 5, M = 40 000, fit V_max 300 / 1e3 / 3e3 / 1e4 / 3e4 / 1e5 MeV:
  spurious root / +51 / +14 / +2.9 / +0.6 / +0.3 keV. The energy converges from above; 4He needs ~10x the triton's V_max (>= 3e4).
  Use fit V_max = 1e5, but evaluate sigma_w and validation at V_max = 1e4 (the 1e5 points closest to the core, pair distances
  ~0.01 fm, dominate sigma without telling anything about the bulk).
- Sample the FULL shape space (all 24 permutation copies). R2 restricted to a symmetry-unique zone (r01 smallest distance, r02
  smallest cross distance) changes the density (zone points crowd at short pair distances: median r_min 0.78 vs 1.24 fm) and biases
  E0 upwards (+2 to +8 keV, sigma_w +45-50 %). With the density matched to the folded full sampler, the bias disappears but there is
  no consistent gain from low discrepancy, and generation is ~1e4x slower. The density, not the discrepancy, matters.
- M/N: 4He needs M/N >= ~7 (M/N 2-4: -20 / -7 keV, large rho_max scatter); the triton is fine from M/N ~ 3-6.

## 4. Linear algebra

- Use square-root (QR) accumulation: keep R (B = QR) and K = Q^T A, both N x N, updated per batch. Forming
  S = B^T B squared cond(B) and the canonical orthogonalization then discarded directions the basis needed.
- Solve: SVD of R, keep singular values > thr * s_max, A = U_k^T K V_k / s_k, shift-invert eigs with sigma
  below the expected ground state. **The threshold matters at small N**: at N = 500 the Malfliet–Tjon V E0
  ranged -8.08 (1e-13) to -8.27 MeV (1e-11). Scan thr (1e-9 ... 1e-12) for every production result.
- Report the kept-function count; when it stops growing with N, the basis family is saturated.
- **Conditioning vs M (4He, centre 7x5, N = 1680).** The untruncated s_max/s_min of R IMPROVES with M (4.2e22 at
  M = 5000 to 2.4e21 at 40 000; s_max ~ sqrt(M), small singular values grow faster). After truncation the condition
  number is pinned at ~1/thr for every M and says nothing about the point set. What matters is the set of directions
  just above the cut: at thr = 1e-11 their selection makes E0(M) non-monotone (a 7 keV uptick at 40k), at 1e-13 E0(M)
  is monotone. Production threshold for 4He: **1e-13** (check against 1e-14; they agree to 1 keV). For the triton
  correlated exponentials 1e-11 is adequate (flat in M to 0.5 keV).
- Save R and K at every M checkpoint (np.savez); a threshold question is then a seconds-long re-solve instead of a
  re-accumulation (~1600 s for 4He centre 7x5 at M = 40 000).

## 5. Spin and isospin (central forces)

Central forces (including spin-dependent ones like Malfliet–Tjon I/III, AV4') conserve S and T. For the triton
(S = T = 1/2, Ms = +1/2, Tz = -1/2, 1p+2n) Psi(X) lies in a 4-dim space W = {spin doublets} x {isospin doublets}
at every X, and spatial functions stay rotation-invariant. Basis:
chi_{jw}(X) = sum_P sgn(P) U_P^{-1} w g_j(X o P), g_j unsymmetrized Gaussians, w in W -> 4N functions,
4 equations per point, one coupled eigenproblem (no self-consistency cycle needed).
- Build spin-isospin vectors, permutation matrices and V(X) as 4x4 matrices numerically (Pauli matrices,
  projectors); no angular-momentum algebra.
- Convention trap: the 8x8 permutation matrices from relabelling X[:, p] compose in reverse order, so the
  antisymmetrizer needs U_P^T (= U_{P^-1}); potential covariance is V(X o P) = U_P V(X) U_P^T. The antisymmetry
  check catches this (it failed at ~50% before the fix).
- Even partial waves only: on antisymmetric pair states, even l <-> (S,T) = (0,1) or (1,0); use projectors
  P0(sigma)P1(tau) and P1(sigma)P0(tau). Restricting to pair S waves (the benchmark Malfliet–Tjon I/III model) needs the
  projection of section 5a.
- **4He (v11, `he4spin.py`)**: S = T = 0 (Ms = Tz = 0); W = {2 spin singlets} x {2 isospin singlets} (4-dim) at every point; same
  construction chi_jw = sum_P sgn(P) U_P w g_j(X o P) with g_j the UNsymmetrized centre basis (same exponent rows and Lambda cap), so the
  spatially symmetric component reproduces the spinless basis exactly. W decomposes under S4 into [1^4] (spatially symmetric),
  [2,2] (mixed) and [4] (spatially antisymmetric) parts; report their fractions of the ground state.
- Checks that must pass before any spin-dependent run (`he4spincheck.py`, done 10 Dec): U_P orthogonal, antisymmetry, potential
  covariance, reduction of the [1^4] part to the spinless basis, and the spinor energy with a spin-independent potential equal to the
  spinless one on the same points (Malfliet–Tjon V 4He: equal within 0.06 keV); also V_I = V_III = V_MTV in the I/III code reproduces
  the Malfliet–Tjon V energy (0.01 keV).
- **Which pair states the potential acts in decides the energy** (Malfliet–Tjon I/III; same bases, points, thr):
  | variant | triton (MeV) | 4He (MeV) | mixed-symmetry fraction (4He) |
  |---|---|---|---|
  | all waves: V_I P(S=0) + V_III P(S=1) (`mt13`) | -8.882 | -32.069 | 1.6 % |
  | even waves: V_I P(S=0,T=1) + V_III P(S=1,T=0) (`mt13e`) | -8.731 | -31.545 | 0.7 % |
  | pair S waves only (benchmark model, section 5a) | -8.537 | -30.332 +- 0.002 | 0.8 % |
  | benchmark: Faddeev / Faddeev–Yakubovsky (Hadizadeh et al. 2011, Table IV) | -8.54 | -30.29 | |
  The literature values are for the S-wave model; do not compare them with even- or all-wave results. The parameter set (Eq. 14 values
  1438.72 / 513.968 / 626.885 MeV fm, mu_A 1.55, vs the original dimensionless 7.39 / 2.64 / 3.22 x hbar c, mu_A 1.555) shifts the
  energies by only 16-22 keV.

## 5a. Pair S-wave projection of a local potential (v11, `tri_swave.py`, `he4_swave.py`)
Benchmark models such as s-wave Malfliet–Tjon I/III act only in the 1S0 and 3S1 pair states, which makes the potential nonlocal.
Collocation handles it without matrix elements: in the potential term of every collocation row, replace the basis function by its
average over the direction of r_ij with all other relative vectors fixed.
- Definition (pair ij, all other relative vectors fixed): (P0_ij psi)(X) = (1/4 pi) int dn psi(X with x_i = m - r n/2,
  x_j = m + r n/2), m = (x_i + x_j)/2, r = |x_j - x_i|. Rows: A(q) = T B(q) + sum_ij [V_I(r_ij) P(S=0,T=1)_ij + V_III(r_ij)
  P(S=1,T=0)_ij] (P0_ij B)(q). T B is unchanged; the spin-isospin projectors act as before.
- Triton (total L = 0): the average reduces to a 1D integral over c = cos of the angle between r_ij and the spectator vector
  y = x_k - (x_i + x_j)/2; Gauss–Legendre in c (12 nodes is enough; 24 vs 12 changes E0 by 0.26 keV).
- 4He: a product rule on the sphere, nt Gauss–Legendre nodes in cos(theta) x 2nt equally spaced azimuths (exact to degree 2nt - 1).
  Test (5 x 4 set, M = 3000): nt = 3 / 4 / 6 give -30.2886 / -30.3032 / -30.3051 MeV; in production (7 x 5, M = 40 000)
  6 x 12 and 8 x 16 nodes differ by < 0.3 keV.
- Cost: nq extra basis evaluations per pair and point (no FD displacements needed for the projected term): with 6 pairs x 128 nodes
  in 4He the projected rows cost about as much as the FD kinetic rows. Evaluate the projected configurations in sub-blocks to bound
  memory (max(1, 1500 // nq) points at a time).
- Result: the S-wave model reproduces the benchmarks (table above), which proves that the 1.25 MeV (4He) and 0.19 MeV (triton)
  gaps of the even-wave results are pair partial waves beyond S, not an error.
- Side effect: in the S-wave 4He runs the second eigenvalue (-8.67 to -8.73 MeV) lies 0.1-0.2 MeV below the S-wave triton threshold
  (-8.537); it moves with rho_max and thr: a poorly converged continuum root, not a bound excited state. Does not affect E0.
- Tensor forces (AV6', AV8'): add S = 3/2 components with L = 2, e.g. scalar Gaussians x Cartesian spin-tensor
  operators S_ij(r_ij) acting on spin states (keeps J = 1/2 exact). The basis is then orientation-dependent:
  sample orientations (full 6D Jacobi space). L.S contains a derivative: apply it by FD like T. Not yet done.

## 6. Mandatory checks before production

Run `scripts/checks.py` and `scripts/spincheck.py`:
1. FD KEO vs analytic Laplacian of a correlated Gaussian (~5e-10 at h = 1e-3 fm; scan h).
2. f(r12) vs -(hbar^2/m)(f'' + 2f'/r) (~2.5e-10).
3. Basis invariance under permutation + rotation + translation (~1e-15).
4. Spin: antisymmetry under every transposition (~1e-16), V chi antisymmetric, permutation covariance of V.
5. Exact tests, analogue of the harmonic sanity test:
   - **Harmonic trap** V = (hw)^2/(6 hbar^2/m) sum r_ij^2: symmetric L = 0 levels E/hw = 3 + 2n + K, K in
     {0,4,6,8,10,12,12,...}; 17 levels to 15 hw with degeneracies 1,1,2,3,4,5,1 (reproduced). Plain Gaussians:
     median error ~1 keV (hw = 18 MeV, b = 1.4 fm, Ec = 250, Vmax = 350 MeV).
   - **Designer problem**: choose psi0 > 0 (core hole, exponential tail), define V = E0 - T psi0/psi0; psi0 is the
     exact ground state. Plain Gaussians reach 0.002 MeV at N = 2000. Limitation: no cusp. Build a cusp-containing
     designer (psi0 ~ prod f(r_ij) x envelope with the Kato cusp) before trusting residual-based tuning on
     Yukawa cores.
   - Spin limit: the spin code with a spin-independent potential must reproduce the spinless result (agrees to
     1 keV at matched truncation).
   - Two-body thresholds from `twobody_radial.py`; any second state below the breakup threshold is spurious.

## 7. Tuning and reporting

**Criterion (triton production, Nov 2026).** The |psi|^2-weighted standard deviation of E_L,
sigma = sqrt(sum_m w_m psi^2 (E_L - Ebar_L)^2 / sum_m w_m psi^2), Ebar_L = sum_m w_m psi^2 E_L / sum_m w_m psi^2, with
w_m = r12^2 |xi2|^2 / ([(V_max - V)/(V_max - V_min)]^nu exp(-2 kappa rho)) the inverse point density (sums approximate integrals over
the distances), on a separate optimization set (10 000 points). This is what the user chose for the manuscript; the median criterion
results are kept as an alternative (triopt_out/). Earlier lesson (4He): the residual ||(H-E)psi||/||psi|| equals the psi^2-weighted
RMS of (E_L - E) over the points; it hides errors where psi is small and in 4He rewarded bases that shrink psi. The alternative is
the unweighted median of |E_L - E0|
(E_L = H psi/psi) over >= 1000-3000 validation points: on the triton it tracks the true error almost monotonically
(< 0.1 MeV good, > 0.5 MeV unreliable). Combine with stability of E0 between M and 2M and the breakup-threshold check
(no second state below it, no complex eigenvalues).

**4He criterion (v11): winsorized sigma, sigma_w.** In 4He the plain sigma is a continuous heavy tail (pair distances 0.07-0.15 fm and
rho 7-10 fm, where |psi| ~ 1e-5 of its maximum): 5 of 10 000 points carried ~65 % of sigma^2, and sigma of the same wave function
varied by 11 % between two 10 000-point streams and 18 % between SVD thresholds (up to x2). sigma_w = |psi|^2-weighted standard deviation of
E_L - m with deviations capped at +-10 weighted MAD, m = |psi|^2-weighted median of E_L (`he4vmax.robust`, `--crit win10`): 4.5 % stream and
2.7 % threshold variation, and it falls monotonically with N. Trimmed sigma (drop points carrying > 2 % of sigma^2) was stream-stable
but threshold-unstable (17 %). Always use >= 10 000 criterion points (3000: ~50 % between streams) and check a second stream.
sigma_w on V_max-1e4 validation points grows with M and with the fit V_max (0.11 -> 0.17 MeV) while E0 improves: more core points move
accuracy from the bulk to the core. Do not use sigma_w to choose the fit V_max or M; use E0 convergence and the references' bounds.

Tune on exact tests (trap, designer) first, then the real potential by validation residual and stability in M
and N, never against literature values. Caveat found here: for the Malfliet–Tjon V core the validation residual
did NOT rank bases correctly (smallest-error runs had residuals from 0.027 to 11.6 MeV), and 72-78% of the residual
came from points with some r_ij < 0.2 fm. Use E stability, kept counts, and exact tests together.

When reporting, always list several levels with reference energy, computed energy and error. For a single bound
state (triton with Malfliet–Tjon), say so explicitly: higher eigenvalues above the breakup threshold are continuum
pseudostates without reference values. Spell out potential names.
Reports use only the latest production data and the user's latest instructions (e.g. the M <= 40 000 cap, threshold
1e-13 for 4He). Never mix series solved at different thresholds in one table or figure: re-solve at the production
setting instead. Superseded series do not appear.

## 8. Gradient (potential-derivative) rows

Implemented (`rc3.rows_grad`): directions a_k = J^+ e_k (J = dr/dX) give D_k = d/dr_k at the point, orthogonal to
translations/rotations; T(D phi) by FD of the FD-KEO rows (checked to 6e-8). Result: they FAILED for Malfliet–Tjon
(residuals 25-240 MeV, complex pairs) because dV ~ 1/r^2 near the core dominates. They also cost ~13x an energy
point while V is cheap. If retried, use them only outside the core (lambda = 0 for min r_ij < 0.4 fm).

## 9. Results (Malfliet–Tjon V triton and 4He; references attributed)

| System | Result (MeV) | Reference (MeV) |
|---|---|---|
| Malfliet–Tjon V two-body bound state (triton breakup threshold) | -0.41396 (radial ODE) | — |
| Malfliet–Tjon V triton, plain Gaussians N = 1600, optimized (sigma) | -8.2450 / -8.2360 (M = 9600 / 19 200) | -8.25273 [R2] |
| Malfliet–Tjon V triton, ln(r+a) Gaussians N = 1600, optimized | -8.2463 / -8.2445 (only ~144 kept) | -8.25273 |
| Malfliet–Tjon V triton, space-fixed Slater x Ylm, 6 exponents, N = 300 | -8.2436 (sigma 2.15 MeV) | -8.25273 |
| Malfliet–Tjon V triton, correlated exp. 7x4 l<=1, N = 224, M = 3000 (optimized, sigma) | -8.25382 | -8.25273 |
| Malfliet–Tjon V triton, correlated exp. 7x5 l<=1, N = 280, M >= 3000 | -8.2535 (M-independent to 0.04 keV) | -8.25273 |
| **Malfliet–Tjon V triton, correlated exp. 7x5 l<=3, N = 560, M = 48 000, thr 1e-11 (optimized, sigma)** | **-8.25290** | -8.25273 |
| same with spin + isospin (N = 1680) | identical | |
| Malfliet–Tjon V triton, reduced set: 90 of the 224 7x4 l<=1 functions, exponents re-optimized, M = 3000 (manuscript) | -8.25265 (+0.08 keV; M = 6000: -0.11) | -8.25273 |
| ~~Malfliet–Tjon V 4He, centre 7x5, N = 1680, hand-picked lists, rho_max 6 fm (Oct 2026)~~ | ~~-31.369~~ superseded | |
| **Malfliet–Tjon V 4He, centre 7x5 (Lambda <= 12: N = 1348), sigma_w-optimized, fit V_max 1e5, M = 40 000, thr 1e-13, mean +- half-range over rho_max 10/12/14 (manuscript)** | **-31.3597 +- 0.0012** (M = 80 000: -31.3602 +- 0.0007) | -31.36 FY, -31.360 SVM [R2] |
| same, spinor (4N = 5392 functions) | -31.3597 +- 0.0011 (= spinless within 0.06 keV) | |
| Malfliet–Tjon I/III deuteron (triplet) | -2.23070; singlet unbound | ~-2.23 |
| Malfliet–Tjon I/III triton, spinor corr. exp. 7x4 l<=1 (224 x 4), M = 6000, thr 1e-11: all / even / S waves | -8.882 / -8.731 / -8.537 | S waves: -8.54 [R5] |
| Malfliet–Tjon I/III 4He, spinor 7x5, M = 40 000, thr 1e-13: all / even / S waves | -32.069 / -31.545 / -30.332 (+-0.002 each) | S waves: -30.29 FY [R5] |

References: [R1] Schellingerhout, Kok, Nucl. Phys. A 508, 299c (1990), Faddeev; [R2] Varga, Suzuki, Phys. Rev. C 52,
2885 (1995), Table V (hbar^2/m = 41.47): triton Faddeev -8.25273, SVM -8.2527; 4He FY -31.36, ATMS -31.36, CRCG -31.357,
SVM -31.360; Table VI (with Coulomb): Minnesota 3H -8.380, 4He -29.937; [R3] Kamada, Glöckle, Nucl. Phys. A 548, 205
(1992), Faddeev–Yakubovsky; [R4] Kamada et al., Phys. Rev. C 64, 044001 (2001): AV8' 4He -25.94(5), seven methods
-25.80(20) to -25.944(10); [R5] Hadizadeh, Tomio, Bayegan, Phys. Rev. C 83, 054004 (2011),
https://doi.org/10.1103/PhysRevC.83.054004, Table IV (s-wave Malfliet–Tjon I/III; FY in partial waves -8.54 / -30.29, 3D -8.54 / -30.3,
other methods -29.6 ... -30.71 for 4He; parameters in Table I); [R6] Friar et al., Phys. Rev. C 42, 1838 (1990),
https://doi.org/10.1103/PhysRevC.42.1838 (the s-wave Malfliet–Tjon I/III benchmark model); [R7] Malfliet, Tjon, Nucl. Phys. A 127,
161 (1969), https://doi.org/10.1016/0375-9474(69)90775-1 (original potentials). CRCG (Kamimura, Phys. Rev. A 38, 621 (1988),
https://doi.org/10.1103/PhysRevA.38.621) and SVM are variational upper bounds: the exact Malfliet–Tjon V 4He energy is <= -31.360 MeV.
Still unattributed (do not quote): AV8' triton ~-7.76 (not in [R4] or Nogga et al. 2000/2002; possibly a conflation with 3He
AV18+UIX -7.760). Do not cite Elster et al. (nucl-th/9805018) for spin-dependent partial-wave effects: it treats only spinless
Malfliet–Tjon IV/V (an earlier wrong attribution, corrected 11 Dec 2026). Verify every literature claim against the paper before
writing it into a manuscript; if unverified, compute it (section 5a was the result of such a check).

Potential parameters (V(r) = (V_R e^{-mu_R r} - V_A e^{-mu_A r})/r, mu_R = 3.11, mu_A = 1.55 fm^-1):
Malfliet–Tjon V: V_R = 1458.05, V_A = 578.09 MeV fm. Malfliet–Tjon I (singlet): V_R = 1438.72, V_A = 513.968;
Malfliet–Tjon III (triplet): V_R = 1438.72, V_A = 626.885 MeV fm.

## 10. Four nucleons (4He)
- 12 Cartesian coordinates, 6 distances, 24 permutations; points: weighted R2 in the 6 shape coordinates (3 Jacobi lengths,
  2 cosines, 1 azimuth), same acceptance as the triton (kw ~ 0.3 fm^-1; rho_max 10-14 fm; fit V_max 1e5, criterion/validation V_max 1e4: see the final protocol below).
- Even (vibrational-style) points fail in 6D: in the 9D Jacobi ball almost all volume is at the surface; sampling in the
  distances changes E0 by 1-3 MeV with M. Excluding the core fails. Gradient rows do not help.
- Bases: a single exponent list shared by all six pairs fails; chain bases have the smallest local errors but need
  M/N ~ 20-30; the centre-nucleon basis is the production choice.
- Convergence at thr = 1e-13 (Oct 2026):
  N (M = 20 000): 560 -> -31.4166 (overbinds 57 keV), 896 -> -31.3670, 1120 -> -31.3747, 1680 -> -31.3676: a 7.7 keV
  band, not monotone in N; N now limits the accuracy.
  M (N = 1680): 5k -31.3539, 10k -31.3613, 20k -31.3676, 40k -31.3691 (monotone; steps 7.4, 6.3, 1.5 keV).
  V_max (centre 5x4): converged by 1e4 MeV (1e4 and 1e5 differ by 3.2 keV); V_max = 300 MeV collapses to -48.4 MeV with
  E1 = -26.9 (below 3H+n) and complex eigenvalues — far worse than the 41 keV the same cut costs in the triton.
- No bound excited state (E1 ~ -7.4 MeV, above the 3H + n threshold -8.253 MeV). Local-energy median 0.53-0.57 MeV.
- Pitfall: the "centre 4x4" list used in the scans is (0.6, 1.7, 5.0, 5.0) — a duplicated exponent; its collapse
  (-22.24 MeV, 112 of 320 kept, spurious E1 = -16.3) is a construction artefact. Check exponent lists for duplicates.
- **Nov 2026 redo (supersedes the Oct settings above; reference -31.36 MeV, Faddeev–Yakubovsky; CRCG -31.357, SVM -31.360;
  Varga & Suzuki 1995, https://doi.org/10.1103/PhysRevC.52.2885):**
  - rho_max: 6 fm is too small (old 5x4 set: -62 / -44 / -1 keV at rho_max 6 / 8 / 10 fm). Use rho_max >= 10 fm for fit,
    optimization AND validation points, and re-check it when the basis changes (section 3).
  - Optimize the exponents (coordinate descent, sigma criterion); hand-picked lists cannot describe the outer region.
  - Cap the total decay rate of the centre-basis combinations: drop za + zb + zd + 3*eta > 12 fm^-1 (such functions are
    carried by only 1-8 collocation points). N then = combinations left under the cap (7x5: 1356 instead of 1680).
  - N ~ 450-500 (5x4) is too small under the cap; N >= ~950 (6x5, 7x4, 7x5) gives keV stability. M >= 20 000 (M/N >= 15).
  - V_max: with 1e5 MeV the points reach pair distances ~0.01 fm (V ~ 9e4 MeV) and a few such points dominate sigma.
    V_max = 1e4 MeV (pairs closer than ~0.065 fm excluded) removes them at a cost of 0.2-3 keV for sets optimized at 1e5;
    V_max = 3000 MeV is too low (-11.5 keV). Use the same V_max for fit, optimization and validation points.
  - Number of optimization/validation points: 3000 is far too few for 4He (sigma of the same wave function differs by ~50 %
    between two 3000-point sets; with 10 000 points by 2-5 %). Use >= 10 000 and check two independent streams.
  - Best result so far (workstation, V_max 1e5, criterion sigma over points with all r_ij >= 0.2 fm, Lambda <= 12):
    7x5, N = 1356, M = 40 000: E0 = -31.3597 +- 0.0008 MeV over rho_max 10-14 fm. E1 of the 7x5 sets lies ~150 keV below
    the 3H + n threshold (-8.2529 MeV): open, check the threshold within the 4-body basis before any statement.
- **Final protocol (24 Nov 2026, in the manuscript; supersedes the bullets above where they differ):**
  1. Centre-nucleon correlated exponentials, Lambda = za + zb + zd + 3 eta <= 12 fm^-1.
  2. Exponents optimized by coordinate descent on sigma_w (section 7), 10 000 optimization points, V_max 1e4, rho_max 10 fm, warm start
     from the previous best set; penalties for complex E0, E0 outside (-40, -8.2529) MeV, E1 below 3H + n.
  3. Production: fit points at V_max 1e5, sigma_w and validation points at V_max 1e4, full-space R2 sampling, thr 1e-13 (check 1e-14),
     rho_max = 10, 12, 14 fm; quote mean +- half-range over rho_max (the ~1-3 keV spread is the point-set noise).
  N series (M = 40 000; dE vs -31.36 MeV, keV): 5x4 N 440 +59.2 +- 9.6; 6x4 756 +4.0 +- 5.2; 6x5 932 +0.8 +- 3.2; 7x4 1060 +1.3 +- 2.0;
  7x5 1348 +0.3 +- 1.2. sigma_w (validation) 1.27 -> 0.15 MeV, monotone. Optimized 7x5 exponents: zeta = 0.3142, 0.5599, 0.9017, 1.3630,
  2.8952, 3.1101, 4.8625; z = 0, 0.4221, 0.8955, 1.2134, 2.0838 fm^-1 (he4_vmax/cdv_c75_V1e4w_final.json).
  M series (7x5): M/N 2.2 / 3.7 / 7.4 / 15 / 30 / 59: -19.8 / -7.2 / +1.4 / +0.8 / +0.3 / -0.2 keV.
  The fit V_max 1e4 instead of 1e5 gives -31.3571 (2.9 keV above the SVM upper bound): too high.
- E1 (spinless 7x5): 170 keV below 3H + n, while 5x4 and 6x4 are well above and 6x5, 7x4 about at the threshold. Still unexplained;
  the manuscript states it as a hypothesis. Possible cause (not tested): the basis lacks 3H + n (3+1) asymptotics.

## 11. Realistic interactions (AV8′ and family)
- `potentials/av18pot.f` (official Argonne routine; see potentials/README.md): `av18op(lpot, r, vnn)` gives the
  operator-form potential; lpot = 1 AV18, 2 AV8′, 3 AV6′, 4 AV4′, 5 AVX′, 6 AV2′, 7 AV1′. AV8′ uses vnn(1..8):
  1, τ·τ, σ·σ, (σ·σ)(τ·τ), S12, S12 τ·τ, L·S, L·S τ·τ. Compile with real*8 constants (`gfortran -fdefault-real-8`).
- References: AV18 — Wiringa, Stoks, Schiavilla, PRC 51, 38 (1995); AV8′ — Pudliner et al., PRC 56, 1720 (1997), Eq. (2.19);
  AV6′/AV4′/…/AV1′ — Wiringa, Pieper, PRL 89, 182501 (2002); ⁴He AV8′ benchmark — Kamada et al., PRC 64, 044001 (2001).
- Benchmark (no EM, ħ²/m = 41.47): ⁴He E = −25.90…−25.94 MeV, ⟨T⟩ ≈ 102.4, ⟨V⟩ ≈ −128.3 MeV, r_rms ≈ 1.485 fm,
  S/P/D = 85.7/0.37/13.9 %, and the eight operator expectation values. AV8′ deuteron 2.24 MeV.
- Needs: full spin-isospin space (32 components for ⁴He in the isospin-conserving basis), S_ij as point matrices, L·S by
  finite differences, orientation-dependent D-state functions with orientation sampling. Tests in order: AV8′ deuteron,
  AV4′ ⁴He (central: S=0, T=0 → same 4-state structure as Malfliet–Tjon I/III), AV6′/AV8′ triton, AV8′ ⁴He.
- Resources: N ~ 10⁴, M ~ 4×10⁴ points × 32 rows → workstation (memory > 4 GB, threaded BLAS), not the 1-core container.

- Done (3 Nov 2026, container): routine compiled (gfortran -fdefault-real-8 -fPIC -shared) and wrapped (`av18.py`); AV8′ = Eq. (2.19)
  to 1e-14; exact deuterons AV18 −2.224574 / 5.760 %, AV8′ −2.242211 / 5.776 % (`deuteron_radial.py`); AV8′ deuteron by
  collocation (`deut_colloc.py`: spinor, S12, L·S by FD, J-exact S/D basis) −2.240957 MeV, P_D 5.774 % with N = 39.
- **Row weights for weakly bound tails:** weight each collocation row by e^(κ r) (κ from the separation energy). Without it the
  tail and the D component are unconstrained (deuteron P_D 10–80 %, E off 51 keV). Apply e^(κρ)-type weights in A > 2 too.


## Basis-parameter optimization (Nov 2026)
- Optimize every basis that is reported; criterion = sigma (section 7) on a separate optimization point set (R2 indices from 3e7,
  10 000 points, validation density), never the reference energy; report numbers on the validation set (indices from 1e7).
  Penalize complex E0, E0 above the breakup threshold (-0.41397 MeV) or below -12 MeV, a second state below the threshold.
  Nelder–Mead in log parameters.
- Correlated exponentials: start from 3 orbital (0.3, 0.8, 2.0 fm^-1) x 3 correlation (0, 1.5, 5.0 fm^-1) exponents; per step add one
  orbital OR one correlation exponent, re-optimize all exponents of both candidates (bounds 0.1-20 fm^-1, M = max(1000, 10N)), keep
  the lower sigma; stop when dE0 < 0.3 keV twice with sigma < 0.05 MeV or both candidates N > 330; then l_max = 0, 2, 3.
  Path (l <= 1): 3x3 -8.4942 (sigma 6.8), 4x3 -8.2146, 5x3 -8.2561, 5x4 -8.2550, 6x4 -8.2549, 7x4 -8.2537, 7x5 -8.2535 (sigma 0.026).
  LESSON: starting from ONE exponent with sigma collapses: exponents run to the 0.1 fm^-1 bound and E0 to spurious -10...-28 MeV
  (sigma is small for a wrong, diffuse function). Start from a small even-tempered set.
- Space-fixed Slater: 3 -> 6 exponents (M = 33N, 7D points). Gaussian families (i)-(iv): N doubled 25 -> 1600, M = 6N (12N log),
  re-optimized at each N from the previous optimum (`triopt.py`). Final tables: `trifinal.py`; figure: `figtriton.py`.
- Gaussian results at N = 1600 (dE at M / 2M, keV): plain +7.7/+16.8, log +6.4/+8.2 (SVD keeps < 150), cusp +23.6/+22.3,
  Eckart -60.2/+23.3 (sigma ~ 30 MeV; frame singularity). V_max (7x5 l<=1): +16.2 keV at 300 MeV, converged for >= 3e3 MeV.
- Reducing N (v8, `nred.py`, `nred_final.py`): prune the optimized product set one function at a time by sigma (compute all columns once,
  solve subsets by QR; parallel trials through memory-mapped .npy files), then re-optimize the distinct exponents with the index pattern
  fixed. Triton Malfliet–Tjon V: 7x4 l<=1 224 -> 90 functions, +0.08 keV (M = 3000), -0.11 keV (6000); N = 100 +0.16; N = 60-80 off by
  2.6-5.7 keV. LESSONS: remove ONE function per step (multi-removal spoiled 7x5 l<=3); SVM-like stochastic selection of single functions
  was worse (3-12 keV at N = 100-150); multiplying by a two-body pair factor was harmful (sigma ~ 25 MeV). Small bases are much more
  sensitive to cutting the core (N = 90: +142 keV at V_max = 300 MeV), so keep V_max >= 1e4 MeV.
- The validation residual in rc3.residual applies the row weights (1 + max(V,0)/V0)^−1, V0 = 1000 MeV; E_L is weight-independent.
- Points: 4D R2 sequence (3 shape coordinates + acceptance variable u4), accept if r_ij > 0.02 fm, ρ ≤ 8 fm, V ≤ 1e5 MeV and
  u4 ≤ [(V_max − V)/(V_max − V_min)]^0.25 e^(−2κρ), κ = 0.2 fm⁻¹ (validation 0.25); space-fixed Slater: 7D (adds orientation).

## 12. Status and open items (15 Dec 2026)
0. Done: triton and 4He with Malfliet–Tjon V (correlated exponentials, Tables/Figures of the accompanying paper), spinor bases,
   Malfliet–Tjon I/III in all, even and pair S waves. When writing up, basis equations should show every index and its range.
1. 4He: E1 below 3H + n for the largest sets (section 10); larger N (8 x n) under the final protocol.
2. Tensor forces: AV8' deuteron done (section 11) -> AV4' 4He (same 4-state structure as Malfliet–Tjon I/III, `he4spin.py`) ->
   AV6'/AV8' triton -> AV8' 4He against [R4].
