import run, numpy as np, json
from ho1 import ex
run.VAL = dict(vmax=350.0, p=0.0, kw=0.0, rhomax=10.0, rmin=0.02)
out = {}
for N, M in ((1000, 6000), (2000, 12000)):
    r = run.run(pes='ho', gauss=dict(frame='sym', bs=1.4, bt=1.4, g=0.0), N=N, Ms=[M], Ec=250.0, pc=0.0, kwc=0.0, rhoc=10.0,
                vmax=350.0, p=0.0, kw=0.0, rhomax=10.0, rmin=0.02, V0=None, nev=17, sigma=50.0, verbose=False)[-1]
    out[f'{N}_{M}'] = r['E']
json.dump(dict(ref=[e * run.HW for e in ex], **out), open('ho_levels.json', 'w'))
ref = np.array(ex) * run.HW; a = np.array(out['1000_6000']); b = np.array(out['2000_12000'])
print('lvl n_hw  ref(MeV)   E(N1000,M6000)   err     E(N2000,M12000)   err')
for i in range(17):
    print(f'{i:3d} {ex[i]:4d} {ref[i]:9.3f} {a[i]:14.5f} {a[i]-ref[i]:+9.5f} {b[i]:14.5f} {b[i]-ref[i]:+9.5f}')
