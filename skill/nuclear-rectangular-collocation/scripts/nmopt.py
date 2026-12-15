
import os, sys, json, time, itertools
os.environ.setdefault("OMP_NUM_THREADS","2"); os.environ.setdefault("MKL_NUM_THREADS","2")
import numpy as np
CODE = os.environ["NUC_CODE"]; sys.path.insert(0, CODE); sys.path.insert(0, os.environ.get("NUC_WS", os.path.abspath(".")))
import rc3, nm3, run as runmod
from scipy.optimize import minimize_scalar

def build_ref():
    Vp = lambda r: (1458.05*np.exp(-3.11*r)-578.09*np.exp(-1.55*r))/r
    r0 = minimize_scalar(lambda r: 3*Vp(r), bounds=(0.3,6.0), method='bounded',
                         options=dict(xatol=1e-12)).x
    a = np.array([0,2*np.pi/3,4*np.pi/3]); R = r0/np.sqrt(3)
    X0 = np.stack([R*np.cos(a), R*np.sin(a), np.zeros(3)],1); X0 -= X0.mean(0)
    VX = lambda x: rc3.V_mtv(rc3.dists(x.reshape(1,3,3)))[0]
    h = 2e-3; H = np.zeros((9,9)); x0 = X0.ravel(); I = np.eye(9)
    for i in range(9):
        for j in range(i,9):
            H[i,j] = H[j,i] = (VX(x0+h*I[i]+h*I[j]) - VX(x0+h*I[i]-h*I[j])
                               - VX(x0-h*I[i]+h*I[j]) + VX(x0-h*I[i]-h*I[j]))/(4*h*h)
    w, Vec = np.linalg.eigh(H)
    hw = np.sqrt(np.abs(w[[6,7,8]])*rc3.HB2M)
    return X0, Vec[:,[6,7,8]], hw, np.sqrt(rc3.HB2M/hw)

REF = {}
def ini():
    REF['ref'] = build_ref()

def run_one(cfg):
    X0, modes, hw, wh = REF['ref']
    t0 = time.time()
    N, M = cfg.get('N',500), cfg.get('M',3000)
    Ec, pc, kwc, rhoc = cfg.get('Ec',300.0), cfg.get('pc',1.0), cfg.get('kwc',0.3), cfg.get('rhoc',6.0)
    pt = dict(vmax=cfg.get('vmax',1e5), p=cfg.get('p',0.25), kw=cfg.get('kw',0.2),
              rhomax=cfg.get('rhomax',8.0), rmin=cfg.get('rmin',0.02))
    ROW = dict(V0=cfg.get('V0',1000.0), q=1.0)
    try:
        Xc,_,_ = runmod.pts('mtv', 20_000_000, N, vmax=Ec, p=pc, kw=kwc, rhomax=rhoc)
        Xf,_,Vf = runmod.pts('mtv', 1, M, **pt)
        Xv,rv,Vv = runmod.pts('mtv', 10_000_000, 1000, **runmod.VAL)   # validation density never tuned
        probe = nm3.NMBasis(X0, modes, wh, np.zeros((1,3)))
        Qc = probe.Q(Xc)
        s = np.array([cfg.get('sE',1.0), cfg.get('sE',1.0), cfg.get('sA',1.0)])
        wk = wh*s
        if cfg.get('g',0.0):                      # width growth with the centre's hyperradius
            rhoc_j = np.sqrt((rc3.dists(Xc)**2).sum(1)/3)
            W = wk[None,:]*(1+cfg['g']*rhoc_j)[:,None]
            bas = nm3.NMBasisV(X0, modes, W, Qc)
        else:
            bas = nm3.NMBasis(X0, modes, wk, Qc)
        R,K = nm3.accumulate_qr(bas, Xf, Vf, row=ROW)
        E,C,nk,cond = rc3.solve_qr(R, K, cfg.get('nev',4), cfg.get('sigma',-9.0), cfg.get('thr',1e-11))
        res = nm3.residual(bas, Xv, Vv, E, C)
        out = dict(cfg, E0=float(E[0].real), E=np.round(E.real,3).tolist(), kept=int(nk),
                   res0=float(res[0]), maxIm=float(np.abs(E.imag).max()), t=round(time.time()-t0,1))
    except Exception as e:
        out = dict(cfg, error=f"{type(e).__name__}: {e}", t=round(time.time()-t0,1))
    return out

if __name__ == '__main__':
    from concurrent.futures import ThreadPoolExecutor
    cfgs = json.load(open(sys.argv[1])); nproc = int(sys.argv[3]) if len(sys.argv)>3 else 12
    ini()
    with ThreadPoolExecutor(nproc) as ex:
        res = list(ex.map(run_one, cfgs))
    json.dump(res, open(sys.argv[2],'w'), indent=1)
    for r in sorted(res, key=lambda d: d.get('E0', 0)):
        print({k:v for k,v in r.items() if k in ('sE','sA','g','Ec','vmax','p','kw','V0','N','M','E0','res0','kept','maxIm','error')}, flush=True)
