
import os, sys, json, time
import numpy as np
sys.path.insert(0, os.environ["NUC_CODE"])
import rc3, run as runmod, slater3 as s3
rc3.ROW.update(V0=1000.0, q=1.0)
Z6=[0.2,0.4,0.8,1.6,3.2,6.4]; ZC5=[0.0,0.3,0.9,2.7,8.1]
OPTZ=[0.27,0.61,1.20,3.86,6.64]; OPTZC=[0.0,0.31,1.19,3.04,6.56]
SETS={'3x3 l<=1':(Z6[1::2],ZC5[::2],1),'4x4 l<=1':(Z6[::2]+[6.4],ZC5[:4],1),'5x4 l<=1':(Z6[:5],ZC5[:4],1),
      'opt 5x5 l<=1':(OPTZ,OPTZC,1),'6x5 l<=1':(Z6,ZC5,1),'6x5 l<=2':(Z6,ZC5,2),'6x5 l<=3':(Z6,ZC5,3)}
Xv,rv,Vv = runmod.pts('mtv',10_000_000,3000,**runmod.VAL)
def eloc(bas,X,r,V,E,c,batch=3000):
    d=[]
    for a in range(0,len(X),batch):
        B,A=rc3.rows(bas,X[a:a+batch],r[a:a+batch],V[a:a+batch]); psi=B@c
        d.append(np.abs(A@c/psi-E))
    return np.concatenate(d).real
def one(bas,X,r,V,Ms,thr=1e-11,label=""):
    R=K=None; done=0; out=[]
    for M in Ms:
        t0=time.time()
        R,K=rc3.accumulate_qr(bas,X[done:M],r[done:M],V[done:M],R,K); done=M
        E,C,nk,cond=rc3.solve_qr(R,K,4,-9.0,thr)
        res,_=rc3.residual(bas,Xv,rv,Vv,E[:1],C[:,:1])
        med=float(np.median(eloc(bas,Xv,rv,Vv,E[0].real,C[:,0].real)))
        rec=dict(label=label,N=bas.N,M=M,thr=thr,E0=float(E[0].real),E1=float(E[1].real),kept=int(nk),
                 res=float(res[0]),medEL=med,maxIm=float(np.abs(E.imag).max()),t=round(time.time()-t0,1))
        out.append(rec); print(rec,flush=True)
    return out
res=[]
# --- N series (fixed M = 12000, Vmax = 1e5) and M series for the two largest bases
X,r,V = runmod.pts('mtv',1,48000,vmax=1e5,p=0.25,kw=0.2,rhomax=8.0,rmin=0.02)
for lab,(zz,zc,lm) in SETS.items():
    bas=s3.SlaterL0(zz,lm,zc)
    Ms=(3000,6000,12000,24000,36000,48000) if lab in ('6x5 l<=1','6x5 l<=3','opt 5x5 l<=1') else (12000,)
    res+=one(bas,X,r,V,Ms,label=lab)
json.dump(res,open("triton_NM.json","w"),indent=1)
# --- Vmax series (point region), N = 210, M = 12000
vres=[]
for vmax in (300.,1e3,3e3,1e4,1e5,1e6):
    Xp,rp,Vp = runmod.pts('mtv',1,12000,vmax=vmax,p=0.25,kw=0.2,rhomax=8.0,rmin=0.02)
    bas=s3.SlaterL0(Z6,1,ZC5)
    vres+=one(bas,Xp,rp,Vp,(12000,),label=f"Vmax={vmax:g}")
json.dump(vres,open("triton_Vmax.json","w"),indent=1)
print("DONE")
