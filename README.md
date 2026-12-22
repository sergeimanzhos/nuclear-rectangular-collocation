# Supporting information: rectangular collocation with exact Cartesian kinetic energy operator for nuclear few-body problems

Code and data that support the results reported in

S. Manzhos, X.-H. Wu, *Rectangular collocation with exact Cartesian kinetic energy operator: a promising approach for nuclear
few-body problems* (manuscript in preparation; citation to be added).

The repository contains only what is needed to reproduce the reported tables, figures and numbers. It also includes the Claude Skill
mentioned in the manuscript. Each script starts with a docstring stating what it computes, its inputs and outputs, and its usage.

## Contents

```
code/                  all scripts
triton/                triton data (Malfliet-Tjon V and I/III)
  optimization/          Table 1: optimization of the bases (i)-(vi) on sigma; final.json = Table 1 values
  reduced_basis/         Table 2, Figure 1: pruning of the 7 x 4, l <= 1 set and re-optimization for each N; final_reduced.json
  *.json                 Table 1 spin-isospin row, Figure 1b small-M points, Malfliet-Tjon I/III and S-wave results
he4/                   4He data (Malfliet-Tjon V and I/III)
  preliminary/           preliminary exponent optimizations (starting points) and the rho_max = 6 fm run
  crit_test/             criterion test (plain, trimmed and winsorized sigma)
  cdv_*                  exponent optimization on sigma_w (sets c54 = 5 x 4, c64, c65, c74, c75 = 7 x 5)
  prod_*                 production runs: Table 3, Figure 2
  symzone_*, vmax_*      sampling and V_max tests quoted in the text
  spin_*, swave_*        spinor runs; Malfliet-Tjon I/III in all, even and S pair waves
figures/               Figures 1 and 2 of the manuscript
skill/                 the Claude Skill (SKILL.md: method, protocols, lessons; scripts/: copy of the core code)
```

Core modules in `code/`: `rc3.py` (three-body geometry, finite-difference KEO, R2 point sampler, QR accumulation, solver),
`he4.py` and `he4bases.py` (four-body core and centre-nucleon basis), `spin3.py` and `he4spin.py` (spin–isospin spinor bases).

## Where each result comes from

Run the scripts from `code/`. Data paths below are relative to the repository root.

### Methods
| Result | Script | Data |
|---|---|---|
| Finite-difference KEO vs the analytic Laplacian of a correlated Gaussian (< 10⁻⁹, h = 10⁻³ fm), basis invariance | `checks.py` | printed |
| Spin–isospin construction: antisymmetry, potential covariance (triton and ⁴He) | `spincheck.py`, `he4spincheck.py` | printed |

### Triton (Malfliet–Tjon V)
| Result | Script | Data |
|---|---|---|
| Two-body bound state −0.41397 MeV (breakup threshold) | `twobody_radial.py` | printed |
| Table 1, bases (i)–(v): optimization of each basis on σ, grown in N | `trigrow.py` (via `triopt.py`; `TRIOPT_DIR=../triton/optimization/<basis>`) | `triton/optimization/<basis>/grow.json`, `opt_log.jsonl` |
| Table 1, bases (i)–(v): E0, σ, R and kept functions at M and 2M | `trifinal.py` → `trifinal_body.py` | `triton/optimization/final.json` (`gauss`, `log`, `cusp`, `eckart`, `slater`) |
| Optimized 7 × 4, l ≤ 1 product set (224 functions), starting point of the reduction | `trigrow.py` | `triton/optimization/ce/`, `triton/optimization/final.json` (`table2`) |
| Reduction to N = 50–120 functions: pruning, then re-optimization of the exponents | `nred_run.py` → `nred.py` (`prune`, `reopt`, `reopt2`); `reopt_pool.py` (N = 50, 120) | `triton/reduced_basis/prune_7x4l1/`, `triton/reduced_basis/reopt*_7x4l1_N*/`, `triton/reduced_basis/reopt_7x4l1_N{50,120}_nopt10k_val.json` |
| Table 1 (N = 90) and Table 2 (N = 60–100, M = 3000 and 6000): E0, kept functions, R, σ | `nred_final_run.py` → `nred_final.py` | `triton/reduced_basis/final_reduced.json` (`sets`, `table2`) |
| Table 1, spin–isospin row (360 functions) | `tri_spin_n90.py` | `triton/spin_N90.json` |
| Figure 1a (E0 vs N), 1b (E0 vs M), 1c (E0 vs V_max) | `figtriton5.py` (run with `NMAX_PLOT=120`, see below) | `triton/reduced_basis/final_reduced.json` (`table3`: M = 1500–48 000; `vmax`), `triton/N90_M500_1000.json` (M = 200–1000, from `tri_n90_smallM.py`) |

### ⁴He (Malfliet–Tjon V)
| Result | Script | Data |
|---|---|---|
| Preliminary exponent optimizations (starting points) | `he4_cd2.py` | `he4/preliminary/cd_*_rho10_L12r*` |
| Criterion test: plain σ dominated by a few points, variation between point sets and thresholds, σ_w (Eq. 23) | `he4_crit_test.py` | `he4/crit_test/*.json` |
| Plain σ with V_max = 10⁵ MeV and 3000 points on two point sets | `he4_vmax_test.py` | `he4/vmax_test_results.jsonl` |
| Exponent optimization by coordinate descent on σ_w (five sets of Table 3) | `he4_cd_vmax.py --crit win10` | `he4/cdv_c{54,64,65,74,75}_V1e4w.jsonl`, `_final.json` |
| Table 3 and Figure 2a (N), Figure 2b (M = 3000–80 000): collocation points up to V_max = 10⁵ MeV | `he4_prod_vmax.py --vmax_fit 1e5` | `he4/prod_c*_V1e4w_fit1e5.json` |
| Figure 2c (V_max of the collocation points); σ_w with points up to 10⁴ MeV | `he4_prod_vmax.py --vmax_fit <V>` | `he4/prod_c75_V1e4w_vfit*.json`, `prod_c{65,74,75}_V1e4w.json` |
| Same energy, to 0.01 keV, with a 7 × 5 set optimized on σ over r_ij ≥ 0.2 fm | `he4_vmax_swap.py` | `he4/vmax_swap.json` |
| Symmetry-unique zone vs full sampling, plain and with matched density | `he4_symzone_test.py` | `he4/symzone_c{65,75}_V1e4w.json` |
| ρ_max = 6 fm with an earlier basis (62 keV below the reference) | `he4sig.py` | `he4/preliminary/results.jsonl` (first line) |
| Figure 2 | `fighe4.py` | the `prod_*` files above |

### Spin–isospin calculations and Malfliet–Tjon I/III
| Result | Script | Data |
|---|---|---|
| ⁴He spinor, Malfliet–Tjon V (−31.3597 ± 0.0011 MeV) and Malfliet–Tjon I/III in even and in all pair waves (−31.545, −32.069 MeV; mixed-symmetry fractions) | `he4spin_prod.py` | `he4/spin_c75_V1e4w_rho{10,12,14}_M40000.json` |
| ⁴He: V_I = V_III = V reproduces Malfliet–Tjon V; original parameter set | `he4spin_prod.py` (`HE4SPIN_POTS`) | `he4/spin_c65_V1e4w_rho10_M20000_diag.json` |
| Triton spinor, Malfliet–Tjon I/III even and all waves (−8.731, −8.882 MeV), original parameter set | `tri_spin_mt13.py` | `he4/tri_spin_mt13.json` |
| Pair S-wave restriction: ⁴He −30.332 ± 0.002 MeV (8 × 16 and 6 × 12 nodes) | `he4_swave.py` | `he4/swave_c75_V1e4w_rho{10,12,14}_M40000.json` |
| Pair S-wave restriction: triton −8.537 MeV (12, 24 and 40 nodes) | `tri_swave.py` | `he4/tri_swave.json` |

## Requirements and use

Python ≥ 3.9 with numpy, scipy, numexpr and matplotlib (tested with Python 3.9, numpy 2.0.2, scipy 1.13.1, numexpr 2.10.2,
matplotlib 3.9.4).

```bash
cd code
python checks.py
python spincheck.py
python tri_spin_n90.py                       # seconds
NMAX_PLOT=120 python figtriton5.py fig1.png ../triton/N90_M500_1000.json
python fighe4.py fig2.png
```

The ⁴He runs need a multi-core machine. Rows are evaluated by `HE4_PROCS` worker processes, which should run with one BLAS thread
each; the QR runs in the main process. One spinor or S-wave production point (7 × 5, M = 40 000) takes 2–3 h with 36 workers. For example:

```bash
HE4_PROCS=36 python he4_prod_vmax.py --set ../he4/cdv_c75_V1e4w_final.json --tag c75_V1e4w --Ms 40000 --rhos 10,12,14 --vmax_fit 1e5
HE4_PROCS=36 python he4_swave.py --set ../he4/cdv_c75_V1e4w_final.json --tag c75_V1e4w --rho 10 --M 40000 --nt 6,8
```

Large intermediate arrays (R and K factors, collocation-point files) are not stored; the scripts regenerate them.

## License and citation

- **Code** (all Python scripts, in `code/` and `skill/`): MIT License, see [LICENSE](LICENSE).
- **Data, figures and text** (`triton/`, `he4/`, `figures/`, this README and the `.md` files in `skill/`): Creative Commons
  Attribution 4.0 International (CC BY 4.0), see [LICENSE-CC-BY-4.0.txt](LICENSE-CC-BY-4.0.txt).

The Argonne routine `av18pot.f` (R. B. Wiringa), used by `av18.py`, is not included and is not covered by these licenses.

If you use this code or data, please cite the paper given at the top of this page.
