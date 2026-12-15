"""4He N-series at M = 20000 solved at thresholds 1e-11..1e-14. NOTE: centre 4x4 list has a duplicated exponent (5.0, 5.0)."""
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

Z7=[0.5,0.8,1.3,2.1,3.4,5.5,9.0]; H5=[0,0.3,1.0,3.0,6.0]; Z5=[0.6,1.0,1.7,2.9,5.0]; H4=[0,0.3,1.0,3.0]
SETS=[('centre 4x4',Z5[::2]+[5.0],H4),('centre 5x4',Z5,H4),('centre 6x4',Z7[:6],H4),('centre 6x5',Z7[:6],H5)]
X,r,V = he4.sample(1,20000,vmax=1e5,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
out=[]
for lab,zz,hh in SETS:
    t0=time.time(); bas=hb.centre_basis(zz,hh)
    R,K=he4.accumulate(bas,X,r,V,batch=max(bas.N,600))
    rec=solve_all(bas,R,K,lab,dict(M=20000)); rec["t"]=round(time.time()-t0)
    out.append(rec); print(rec,flush=True); json.dump(out,open("he4_N_thr.json","w"),indent=1)
print("DONE")
