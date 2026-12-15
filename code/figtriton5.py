"""Figure 1 (triton, Malfliet–Tjon V), correlated exponentials 7 x 4, l <= 1 (21 Nov 2026).
(a) E0 vs N at M = 3000 and 6000: N = 60-100 from triton/reduced_basis/final_reduced.json plus every additional N found in
    triton/reduced_basis/reopt_7x4l1_N*/summary.json ('reoptimized' stage; the 'continued' stage of reopt2 is used if its validation sigma is lower);
(b) E0 vs M for N = 90 (M = 300 ... 24 000; M = 300-1000 from N90_M500_1000.json);
(c) E0 vs V_max for N = 90 (M = 12 000), broken y axis.
Smaller fonts; saved with padding (bbox_inches='tight', pad_inches=0.15). Usage: python figtriton5.py out.png [extra.json]"""
import os, sys, json, glob, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt; from matplotlib.gridspec import GridSpec
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
G = json.load(open(os.path.join(H, 'triton', 'reduced_basis', 'final_reduced.json'))); EREF = -8.25273; C = '#9467bd'
EXTRA_M = json.load(open(sys.argv[2])) if len(sys.argv) > 2 else {}
plt.rcParams.update({'font.size': 13, 'xtick.labelsize': 12, 'ytick.labelsize': 12, 'lines.markersize': 5.5, 'axes.spines.top': False, 'axes.spines.right': False})
# (a) data: one entry per N and M
pts = {(d['N'], d['M']): d['E0'] for d in G['table2'] if d['M'] in (3000, 6000)}
for f in glob.glob(os.path.join(H, 'triton', 'reduced_basis', 'reopt*_7x4l1_N*', 'summary.json')):
    for c in json.load(open(f)):
        if c.get('stage') not in ('reoptimized', 'continued'): continue
        N = c['N']
        if any(n == N for n, _ in pts) and N in (60, 70, 80, 90, 100): continue           # those come from final_reduced.json
        v = c['val']; sig = v.get('3000', {}).get('sigma_val', 9e9); key = ('sig', N)
        if key in pts and pts[key] <= sig: continue
        pts[key] = sig
        for m in ('3000', '6000'):
            if m in v: pts[(N, int(m))] = v[m]['E0']
for f in glob.glob(os.path.join(H, 'triton', 'reduced_basis', 'reopt_7x4l1_N*_chunked.json')):          # resumable re-optimizations
    c = json.load(open(f)); N = c['N']; sig = c['val']['3000']['sigma_val']
    if ('sig', N) in pts and pts[('sig', N)] <= sig: continue
    pts[('sig', N)] = sig
    for m in ('3000', '6000'): pts[(N, int(m))] = c['val'][m]['E0']
for f in glob.glob(os.path.join(H, 'triton', 'reduced_basis', 'reopt_7x4l1_N*_nopt10k_val.json')):     # 10 000-point re-optimizations override
    c = json.load(open(f)); N = c['N']
    for m in ('3000', '6000'): pts[(N, int(m))] = c['val'][m]['E0']
NMAX_PLOT = int(os.environ.get('NMAX_PLOT', '100000')); pts = {k: v for k, v in pts.items() if k[0] == 'sig' or k[0] <= NMAX_PLOT}
fig = plt.figure(figsize=(9.0, 4.0)); gs = GridSpec(4, 3, figure=fig, hspace=0.12, wspace=0.55)
a0 = fig.add_subplot(gs[:, 0]); a1 = fig.add_subplot(gs[:, 1]); ct = fig.add_subplot(gs[0, 2]); cb = fig.add_subplot(gs[1:, 2], sharex=ct)
for M, mk, mfc in ((3000, 's-', C), (6000, 'o--', 'white')):
    xs = sorted((k[0], e) for k, e in pts.items() if k[0] != 'sig' and k[1] == M)
    a0.plot([x for x, _ in xs], [e for _, e in xs], mk, color=C, mfc=mfc, label=f'$M$ = {M}')
a0.set_xticks([40, 60, 80, 100, 120] if NMAX_PLOT <= 120 else [50, 100, 150, 200]); a0.set_xlim(35, 125); a0.set_xlabel('$N$'); a0.set_ylabel('$E_0$ (MeV)'); a0.legend(loc='upper center', bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=10.5, handlelength=1.5, columnspacing=0.8, handletextpad=0.4, borderaxespad=0.0)
MMIN = 300
ms = sorted((int(m), d['E0']) for m, d in EXTRA_M.items() if int(m) >= MMIN) + [(d['M'], d['E0']) for d in G['table3'] if d['M'] <= 24000]
ms.sort(); a1.plot([m for m, _ in ms], [e for _, e in ms], 's-', color=C)
a1.set_xscale('log'); a1.minorticks_off(); a1.set_xticks([300, 1000, 10000]); a1.set_xticklabels(['300', '1000', '10 000']); a1.set_xlabel('$M$')
vm = G['vmax']; x = [d['vmax'] for d in vm]; y = [d['E0'] for d in vm]
for ax in (ct, cb): ax.plot(x, y, 's-', color=C)
ct.set_ylim(-8.1135, -8.1085); ct.set_yticks([-8.111]); cb.set_ylim(-8.2545, -8.2285); cb.set_yticks([-8.25, -8.24, -8.23])
ct.spines['bottom'].set_visible(False); ct.tick_params(axis='x', which='both', bottom=False, labelbottom=False)
cb.set_xscale('log'); cb.minorticks_off(); cb.set_xticks([1e3, 1e5]); cb.set_xlabel('$V_{\\max}$ (MeV)')
d = 0.045; kw = dict(color='k', clip_on=False, lw=1)
ct.plot((-d, d), (-3 * d, 3 * d), transform=ct.transAxes, **kw); cb.plot((-d, d), (1 - d, 1 + d), transform=cb.transAxes, **kw)
for ax in (a0, a1, cb): ax.axhline(EREF, ls='--', color='#c0392b', lw=1)
for ax in (a0, a1, ct, cb): ax.ticklabel_format(axis='y', useOffset=False, style='plain')
for ax, l in ((a0, 'a'), (a1, 'b'), (ct, 'c')): ax.text(-0.30, 1.0 if ax is not ct else 1.12, l, transform=ax.transAxes, fontsize=15, fontweight='bold')
fig.savefig(sys.argv[1], dpi=300, bbox_inches='tight', pad_inches=0.15)
