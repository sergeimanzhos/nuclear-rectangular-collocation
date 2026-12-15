
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.environ["NUC_CODE"])
import he4, rc3, he4bases as hb
THR_NP=-8.2530                      # 3H + n breakup threshold
Z7=[0.5,0.8,1.3,2.1,3.4,5.5,9.0]; H5=[0,0.3,1.0,3.0,6.0]
bas=hb.centre_basis(Z7,H5)
Xv,rv,Vv = he4.sample(10_000_000,3000,vmax=1e5,p=0.25,kw=0.35,rhomax=6.0,rmin=0.02)
X,r,V = he4.sample(1,40000,vmax=1e5,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
out=[]; R=K=None; done=0
for M in (10000,20000,40000):          # capped at 40k (user instruction)
    t0=time.time()
    R,K=he4.accumulate(bas,X[done:M],r[done:M],V[done:M],R,K,batch=max(bas.N,600)); done=M
    np.savez(f"he4_RK_{M}.npz",R=R,K=K)
    rec=dict(M=M,t_acc=round(time.time()-t0,1))
    for thr in (1e-12,1e-13,1e-14):
        E,C,nk,cond=rc3.solve_qr(R,K,4,-35.0,thr)
        dev=he4.eloc_dev(bas,Xv,rv,Vv,E[0].real,C[:,0].real)
        rec[f"E0_{thr:g}"]=float(E[0].real); rec[f"E1_{thr:g}"]=float(E[1].real)
        rec[f"kept_{thr:g}"]=int(nk); rec[f"medEL_{thr:g}"]=float(np.median(dev))
        rec[f"maxIm_{thr:g}"]=float(np.abs(E.imag).max()); rec[f"below_{thr:g}"]=bool(E[1].real<THR_NP)
    out.append(rec); print(rec,flush=True); json.dump(out,open("he4_prod.json","w"),indent=1)
print("DONE")
