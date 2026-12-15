
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.environ["NUC_CODE"])
import he4, rc3, he4bases as hb
THR=-8.2530
Z7=[0.5,0.8,1.3,2.1,3.4,5.5,9.0]; H5=[0,0.3,1.0,3.0,6.0]
Z5=[0.6,1.0,1.7,2.9,5.0];         H4=[0,0.3,1.0,3.0]
SETS={'centre 4x4':(Z5[::2]+[5.0],H4),'centre 5x4':(Z5,H4),'centre 6x4':(Z7[:6],H4),
      'centre 6x5':(Z7[:6],H5),'centre 7x5':(Z7,H5)}
Xv,rv,Vv = he4.sample(10_000_000,3000,vmax=1e5,p=0.25,kw=0.35,rhomax=6.0,rmin=0.02)
def one(bas,X,r,V,Ms,label,thr=1e-11):
    R=K=None; done=0; out=[]
    for M in Ms:
        t0=time.time()
        R,K=he4.accumulate(bas,X[done:M],r[done:M],V[done:M],R,K,batch=max(bas.N,600)); done=M
        E,C,nk,_=rc3.solve_qr(R,K,4,-35.0,thr)
        dev=he4.eloc_dev(bas,Xv,rv,Vv,E[0].real,C[:,0].real)
        rec=dict(label=label,N=int(bas.N),M=M,E0=float(E[0].real),E1=float(E[1].real),kept=int(nk),
                 medEL=float(np.median(dev)),maxIm=float(np.abs(E.imag).max()),
                 below_thr=bool(E[1].real<THR),t=round(time.time()-t0,1))
        out.append(rec); print(rec,flush=True)
    return out
res=[]
X,r,V = he4.sample(1,40000,vmax=1e5,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
for lab,(zz,hh) in SETS.items():
    bas=hb.centre_basis(zz,hh)
    Ms=(5000,10000,20000,40000) if lab=='centre 7x5' else (20000,)
    res+=one(bas,X,r,V,Ms,lab); json.dump(res,open("he4_NM.json","w"),indent=1)
vres=[]
for vmax in (300.,3e3,1e4,1e5):
    Xp,rp,Vp = he4.sample(1,20000,vmax=vmax,p=0.25,kw=0.3,rhomax=6.0,rmin=0.02)
    vres+=one(hb.centre_basis(Z5,H4),Xp,rp,Vp,(20000,),f"Vmax={vmax:g}")
    json.dump(vres,open("he4_Vmax.json","w"),indent=1)
print("DONE")
