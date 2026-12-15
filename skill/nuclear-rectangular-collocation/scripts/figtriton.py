"""Figure 1 (triton only, Malfliet–Tjon V) from TRIOPT_DIR/final.json: (a) E0 vs N (all optimized
correlated-exponential sets, one series), (b) E0 vs M for the Table 3 sets, (c) E0 vs V_max. Dashed line: reference -8.25273 MeV (Faddeev,
Varga & Suzuki 1995, Table III). No panel titles. Drawn at print size (6.5 in wide in the manuscript after 0.72 scaling) so that fonts are ~10 pt. Usage: python figtriton.py [out.png]"""
import os, re, sys, json, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
OUT = os.environ.get('TRIOPT_DIR', '.'); F = json.load(open(os.path.join(OUT, 'final.json'))); EREF = -8.25273
plt.rcParams.update({'font.size': 15, 'xtick.labelsize': 14, 'ytick.labelsize': 14, 'lines.markersize': 6, 'axes.spines.top': False, 'axes.spines.right': False})
fig, ax = plt.subplots(1, 3, figsize=(9.0, 3.9))
pa = sorted((d for d in F.get('table2', []) + [d for d in F.get('lscan', []) if d['lmax'] != 1] if -9.0 < d['E0'] < -7.5), key=lambda d: d['N'])
ax[0].plot([d['N'] for d in pa], [d['E0'] for d in pa], 'o-', color='#1f4e79')
ax[0].set_xlabel('$N$'); ax[0].set_ylabel('$E_0$ (MeV)')
t3 = F.get('table3', []); labs = []
for d in t3:
    if d['label'] not in labs: labs.append(d['label'])
for k, lab in enumerate(labs):
    xs = [d for d in t3 if d['label'] == lab]
    ax[1].plot([d['M'] for d in xs], [d['E0'] for d in xs], 'o-', label=re.sub(r'(\d+)x(\d+) l<=(\d+)', lambda m: f'{m[1]} × {m[2]}, $l \leq {m[3]}$', lab) + f" ($N$ = {xs[0]['N']})")
ax[1].set_xscale('log'); ax[1].set_xlabel('$M$'); 
vm = F.get('vmax', [])
ax[2].plot([d['vmax'] for d in vm], [d['E0'] for d in vm], 'o-', color='#1f4e79'); ax[2].set_xscale('log'); ax[2].set_xlabel('$V_{\\max}$ (MeV)')
for a, l in zip(ax, 'abc'):
    a.axhline(EREF, ls='--', color='#c0392b', lw=1); a.text(-0.30, 1.0, l, transform=a.transAxes, fontsize=17, fontweight='bold')
fig.legend(*ax[1].get_legend_handles_labels(), loc='lower center', ncol=3, frameon=False, fontsize=13, handlelength=1.5, columnspacing=1.5)
fig.tight_layout(rect=(0, 0.1, 1, 1)); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else os.path.join(OUT, 'fig1_triton.png'), dpi=300)
