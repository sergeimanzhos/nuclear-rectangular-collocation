"""Figure 2 (4He, Malfliet-Tjon V), centre-nucleon correlated exponentials, sets optimized on sigma_w (24 Nov 2026).
Style as Figure 1 (figtriton5.py). Fit points at V_max 1e5 MeV unless stated; E0 = mean over rho_max 10/12/14 fm, error bars = half-range.
(a) E0 vs N (5x4, 6x4, 6x5, 7x4, 7x5) at M = 20 000 and 40 000, broken y axis (5x4 is far above);
(b) E0 vs M for 7x5 (N = 1348), M = 3000 ... 80 000;
(c) E0 vs V_max of the fit points for 7x5, M = 40 000, broken y axis; at 300 MeV the rho_max = 10 fm solution has a spurious
    eigenvalue, so the mean of rho_max = 12 and 14 fm is shown (open symbol).
Usage: python fighe4.py out.png"""
import os, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.gridspec import GridSpec
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'he4_vmax'); EREF = -31.36; C = '#9467bd'
ld = lambda f: json.load(open(os.path.join(D, f)))
plt.rcParams.update({'font.size': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'lines.markersize': 5.5, 'axes.spines.top': False, 'axes.spines.right': False})
def stat(rows, key='E0_1e-13'):
    e = np.array([d[key] for d in rows]); return e.mean(), (e.max() - e.min()) / 2
# (a)
A = {}
for t in ('c54', 'c64', 'c65', 'c74', 'c75'):
    P = ld(f'prod_{t}_V1e4w_fit1e5.json'); N = P[0]['N']
    for M in (20000, 40000): A[(N, M)] = stat([d for d in P if d['M'] == M])
# (b)
P = ld('prod_c75_V1e4w_fit1e5.json'); Ms = sorted({d['M'] for d in P}); B = [(M,) + stat([d for d in P if d['M'] == M]) for M in Ms]
# (c)
src = [(1000, 'prod_c75_V1e4w_vfit1000.json'), (3000, 'prod_c75_V1e4w_vfit3000.json'), (1e4, 'prod_c75_V1e4w.json'),
       (3e4, 'prod_c75_V1e4w_vfit30000.json'), (1e5, 'prod_c75_V1e4w_fit1e5.json')]
Cv = [(v,) + stat([d for d in ld(f) if d['M'] == 40000]) for v, f in src]
c300 = stat([d for d in ld('prod_c75_V1e4w_vfit300.json') if d['M'] == 40000 and d['rho'] > 10])

fig = plt.figure(figsize=(9.0, 4.0)); gs = GridSpec(4, 3, figure=fig, hspace=0.12, wspace=0.62)
at = fig.add_subplot(gs[0, 0]); ab = fig.add_subplot(gs[1:, 0], sharex=at); a1 = fig.add_subplot(gs[:, 1])
ct = fig.add_subplot(gs[0, 2]); cb = fig.add_subplot(gs[1:, 2], sharex=ct)
for M, mk, mfc, dx in ((20000, 'o--', 'white', -12), (40000, 's-', C, 12)):
    xs = sorted(k[0] for k in A if k[1] == M); ys = [A[(n, M)][0] for n in xs]; es = [A[(n, M)][1] for n in xs]
    for ax in (at, ab):
        ax.errorbar([x + dx for x in xs], ys, yerr=es, fmt=mk, color=C, mfc=mfc, capsize=2.5, lw=1.2, label=f'$M$ = {M // 1000} 000')
at.set_ylim(-31.312, -31.288); at.set_yticks([-31.30]); ab.set_ylim(-31.367, -31.349); ab.set_yticks([-31.365, -31.36, -31.355, -31.35])
ab.set_xticks([400, 800, 1200]); ab.set_xlim(330, 1450); ab.set_xlabel('$N$'); ab.set_ylabel('$E_0$ (MeV)')
h, l = ab.get_legend_handles_labels()
ab.legend(h, l, loc='upper center', bbox_to_anchor=(0.5, -0.25), ncol=2, frameon=False, fontsize=10.5, handlelength=1.5, columnspacing=0.8, handletextpad=0.4)
a1.errorbar([b[0] for b in B], [b[1] for b in B], yerr=[b[2] for b in B], fmt='s-', color=C, capsize=2.5, lw=1.2)
a1.set_xscale('log'); a1.minorticks_off(); a1.set_xticks([3000, 30000]); a1.set_xticklabels(['3000', '30 000']); a1.set_xlabel('$M$')
a1.set_ylim(-31.41, -31.345)
for ax in (ct, cb):
    ax.errorbar([c[0] for c in Cv], [c[1] for c in Cv], yerr=[c[2] for c in Cv], fmt='s-', color=C, capsize=2.5, lw=1.2)
    ax.errorbar([300], [c300[0]], yerr=[c300[1]], fmt='s', color=C, mfc='white', capsize=2.5, lw=1.2)
    ax.plot([300, 1000], [c300[0], Cv[0][1]], ':', color=C, lw=1.2)
ct.set_ylim(-31.33, -31.18); ct.set_yticks([-31.3, -31.2]); cb.set_ylim(-31.364, -31.341); cb.set_yticks([-31.36, -31.35])
cb.set_xscale('log'); cb.minorticks_off(); cb.set_xticks([1e3, 1e5]); cb.set_xlabel('$V_{\\max}$ (MeV)')
d = 0.045; kw = dict(color='k', clip_on=False, lw=1)
for top, bot in ((at, ab), (ct, cb)):
    top.spines['bottom'].set_visible(False); top.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
    top.plot((-d, d), (-3 * d, 3 * d), transform=top.transAxes, **kw); bot.plot((-d, d), (1 - d, 1 + d), transform=bot.transAxes, **kw)
for ax in (ab, a1, cb): ax.axhline(EREF, ls='--', color='#c0392b', lw=1)
for ax in (at, ab, a1, ct, cb): ax.ticklabel_format(axis='y', useOffset=False, style='plain')
fig.canvas.draw(); ytop = at.get_position().y1 + 0.03
for ax, l in ((at, 'a'), (a1, 'b'), (ct, 'c')): fig.text(ax.get_position().x0 - 0.075, ytop, l, fontsize=15, fontweight='bold')
fig.savefig(sys.argv[1], dpi=300, bbox_inches='tight', pad_inches=0.15)
print('saved', sys.argv[1]); print('A', {k: (round(v[0], 5), round(1000 * v[1], 2)) for k, v in A.items()}); print('B', [(b[0], round(b[1], 5), round(1000 * b[2], 2)) for b in B])
print('C', [(c[0], round(c[1], 5), round(1000 * c[2], 2)) for c in Cv], '300:', round(c300[0], 5), round(1000 * c300[1], 2))
