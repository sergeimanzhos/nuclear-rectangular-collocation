"""Figure 1 (triton only, Malfliet–Tjon V), 20 Nov 2026 version with the reduced correlated-exponential sets.
Data: triopt_var/final.json (full product sets: growth path, l_max scan, M and V_max series) and nred_out/final_reduced.json
(reduced 7 x 4, l <= 1 sets, N = 60-100, at M = 3000; M and V_max series of the N = 90 set).
(a) E0 vs N (log N axis; y axis cut; the off-scale 3 x 3 point is labelled), (b) E0 vs M, (c) E0 vs V_max (M = 12 000). Dashed line: reference -8.25273 MeV (Varga & Suzuki 1995).
Same colour for the same basis in (b) and (c). Drawn at print size (fonts ~10 pt after scaling). Usage: python figtriton2.py out.png"""
import os, re, sys, json, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
F = json.load(open(os.path.join(H, 'triopt_var', 'final.json'))); G = json.load(open(os.path.join(H, 'nred_out', 'final_reduced.json')))
EREF = -8.25273
plt.rcParams.update({'font.size': 15, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'lines.markersize': 6, 'axes.spines.top': False, 'axes.spines.right': False})
COL = {'7x4 l<=1': '#1f77b4', '7x5 l<=1': '#ff7f0e', '7x5 l<=3': '#2ca02c', 'red': '#9467bd'}
lab = lambda s: re.sub(r'(\d+)x(\d+) l<=(\d+)', lambda m: f'{m[1]} × {m[2]}, $l \leq {m[3]}$', s)
fig, ax = plt.subplots(1, 3, figsize=(9.0, 4.3))
pa = sorted((d for d in F['table2'] + [d for d in F['lscan'] if d['lmax'] != 1] if -9.0 < d['E0'] < -7.5), key=lambda d: d['N'])
ax[0].plot([d['N'] for d in pa], [d['E0'] for d in pa], 'o-', color='#1f4e79', label='full sets')
ra = [d for d in G['table2'] if d['M'] == 3000]
ax[0].plot([d['N'] for d in ra], [d['E0'] for d in ra], 's-', color=COL['red'], label='reduced sets')
lo, hi = -8.264, -8.208; ax[0].set_ylim(lo, hi)
for d in pa:
    if d['E0'] < lo:
        ax[0].annotate(f"{d['E0']:.3f}".replace('-', '−'), xy=(d['N'], lo), xytext=(130, lo + 0.0012), fontsize=12, color='#1f4e79',
                       arrowprops=dict(arrowstyle='->', color='#1f4e79', lw=1), va='bottom')
ax[0].set_xscale('log'); ax[0].set_xticks([50, 100, 500]); ax[0].set_xticklabels(['50', '100', '500']); ax[0].minorticks_off()
ax[0].legend(loc='center right', bbox_to_anchor=(1.08, 0.62), frameon=False, fontsize=12, handlelength=1.2)
ax[0].set_xlabel('$N$'); ax[0].set_ylabel('$E_0$ (MeV)')
labs = []
for d in F['table3']:
    if d['label'] not in labs: labs.append(d['label'])
for l in labs:
    xs = [d for d in F['table3'] if d['label'] == l and d['M'] >= 1500]
    ax[1].plot([d['M'] for d in xs], [d['E0'] for d in xs], 'o-', color=COL[l], label=lab(l) + f" ($N$ = {xs[0]['N']})")
xs = G['table3']
ax[1].plot([d['M'] for d in xs], [d['E0'] for d in xs], 's-', color=COL['red'], label=lab('7x4 l<=1') + f", reduced ($N$ = {xs[0]['N']})")
ax[1].set_xscale('log'); ax[1].set_xlabel('$M$'); ax[1].minorticks_off(); ax[1].set_xticks([2000, 40000]); ax[1].set_xticklabels(['2000', '40 000'])
for vm, c, mk in ((F['vmax'], COL['7x5 l<=1'], 'o-'), (G['vmax'], COL['red'], 's-')):
    ax[2].plot([d['vmax'] for d in vm], [d['E0'] for d in vm], mk, color=c)
ax[2].set_xscale('log'); ax[2].set_xlabel('$V_{\max}$ (MeV)')
for a, l in zip(ax, 'abc'):
    a.axhline(EREF, ls='--', color='#c0392b', lw=1); a.text(-0.30, 1.0, l, transform=a.transAxes, fontsize=17, fontweight='bold')
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=2, frameon=False, fontsize=13, handlelength=1.5, columnspacing=1.5)
fig.tight_layout(rect=(0, 0.17, 1, 1)); fig.savefig(sys.argv[1], dpi=300)
