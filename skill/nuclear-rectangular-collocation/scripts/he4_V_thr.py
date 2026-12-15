"""4He V_max-series (centre 5x4, M = 20000) solved at thresholds 1e-11..1e-14."""
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.environ["NUC_CODE"])
import he4, rc3, he4bases as hb
THR_NP=-8.2530
Xv,rv,Vv = he4.sample(10_000_000,3000,vmax=1e5,p=0.25,kw=0.35,rhomax=6.0,rmin=0.02)
def solve_all(bas,R,K,label,extra):
    rec=dict(label=label,N=int(bas.N),**extra)
    for thr in (1e-11,1e-12,1e-13,1e-14):
        E,C,nk,_=rc3.solve_qr(R,K,4,-35.0,thr)
        dev=he4.eloc_dev(bas,Xv,rv,Vv,E[0].real,C[:,0].real)
        rec[f"E0_{thr:g}"]=float(E[0].real); rec[f"E1_{thr:g}"]=float(E[1].real); rec[f"kept_{thr:g}"]=int(nk)
        rec[f"medEL_{thr:g}"]=float(np.median(dev)); rec[f"maxIm_{thr:g}"]=float(np.abs(E.imag).max())
        rec[f"below_{thr:g}"]=bool(E[1].real<THR_NP)
    return rec

Z5=[0.6,1.0,1.7,2.9,5.0]; H4=[0,0.3,1.0,3.0]
out=[]
for vmax in (300.,3e3,1e4,1e5):
    t0=time.time(); bas=hb.centre_basis(Z5,H4)
    X,r,V = he4.sample(1,20000,vmax=vmax,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
    R,K=he4.accumulate(bas,X,r,V,batch=max(bas.N,600))
    rec=solve_all(bas,R,K,f"Vmax={vmax:g}",dict(M=20000,vmax=vmax)); rec["t"]=round(time.time()-t0)
    out.append(rec); print(rec,flush=True); json.dump(out,open("he4_V_thr.json","w"),indent=1)
print("DONE")
