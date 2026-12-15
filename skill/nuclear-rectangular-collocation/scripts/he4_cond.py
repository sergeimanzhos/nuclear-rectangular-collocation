
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.environ["NUC_CODE"])
import he4, rc3, he4bases as hb
import scipy.linalg as sla
Z7=[0.5,0.8,1.3,2.1,3.4,5.5,9.0]; H5=[0,0.3,1.0,3.0,6.0]
bas=hb.centre_basis(Z7,H5)
X,r,V = he4.sample(1,40000,vmax=1e5,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
out=[]; sv={}
R=K=None; done=0
for M in (5000,10000,20000,40000):
    t0=time.time()
    R,K=he4.accumulate(bas,X[done:M],r[done:M],V[done:M],R,K,batch=max(bas.N,600)); done=M
    s_=np.linalg.svd(R,compute_uv=False); sv[str(M)]=s_
    rec=dict(M=M,smax=float(s_[0]),smin=float(s_[-1]),cond_full=float(s_[0]/s_[-1]),t_acc=round(time.time()-t0,1))
    for thr in (1e-9,1e-10,1e-11,1e-12,1e-13):
        E,C,nk,cond=rc3.solve_qr(R,K,4,-35.0,thr)
        rec[f"E0_{thr:g}"]=float(E[0].real); rec[f"kept_{thr:g}"]=int(nk); rec[f"cond_{thr:g}"]=float(cond)
        rec[f"maxIm_{thr:g}"]=float(np.abs(E.imag).max())
    out.append(rec); print(rec,flush=True)
    json.dump(out,open("he4_cond.json","w"),indent=1); np.savez("he4_sv.npz",**sv)
print("DONE")
