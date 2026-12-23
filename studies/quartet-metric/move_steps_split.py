import json, numpy as np
from runs import MOVE_STEPS
o=json.load(open(MOVE_STEPS))
MIX={'nni':.25,'spr':.10,'slide':.60,'scale':.05}
rng=np.random.default_rng(0)
H=[1/8,1/16,1/32,1/64,1/128,1/256]
def classes(dl,h,reps=20):
    off=rng.random((reps,len(dl),2))
    cell=np.floor(off+dl[None]/h)
    cheb=np.abs(cell).max(-1)
    return [(cheb==0).mean(),((cheb>=1)&(cheb<=3)).mean(),(cheb>3).mean()]
for ch in o['charts']:
    mv=ch['moves']; print('\n##',ch['label'],'m',ch['m'],'N',ch['N'])
    for k in MIX:
        s=np.array([r['step'] for r in mv if r['kind']==k])
        if len(s)==0: continue
        print(f"  {k:6s} n={len(s):4d} zero={np.mean(s<1e-12):.2f} q10/50/90 = {np.percentile(s,10):.1e} {np.percentile(s,50):.1e} {np.percentile(s,90):.1e}  max {s.max():.1e}")
    sl=[r for r in mv if r['kind']=='slide']
    si=np.array([r['step'] for r in sl if r['internal']]); sp=np.array([r['step'] for r in sl if not r['internal']])
    print(f"  slide internal median {np.median(si):.1e} pendant median {np.median(sp):.1e} pendant zero frac {np.mean(sp<1e-12):.2f}")
    nn=[r for r in mv if r['kind']=='nni' and r['step']>0]
    y=np.log([r['step'] for r in nn]); X=np.c_[np.ones(len(nn)),np.log([max(r['x_edge'],1e-9) for r in nn]),np.log([r['share'] for r in nn])]
    b,res,*_=np.linalg.lstsq(X,y,rcond=None); r2=1-np.sum((y-X@b)**2)/np.sum((y-y.mean())**2)
    print(f"  NNI log step ~ {b[1]:.2f} log(x_edge) + {b[2]:.2f} log(share), R2={r2:.2f}")
    si_=[r for r in sl if r['internal'] and r['step']>0 and r['dx']>0]
    y=np.log([r['step'] for r in si_]); X=np.c_[np.ones(len(si_)),np.log([r['dx'] for r in si_]),np.log([r['share'] for r in si_])]
    b,*_=np.linalg.lstsq(X,y,rcond=None); r2=1-np.sum((y-X@b)**2)/np.sum((y-y.mean())**2)
    print(f"  slide log step ~ {b[1]:.2f} log(dx/cbar) + {b[2]:.2f} log(share), R2={r2:.2f}")
    print("  h       refine   mix(1-3)  explore(>3)   [move mix weighted]")
    for h in H:
        tot=np.zeros(3)
        for k,w in MIX.items():
            dl=np.array([[r['dl1'],r['dl2']] for r in mv if r['kind']==k])
            if len(dl): tot+=w*np.array(classes(dl,h))
        print(f"  1/{int(1/h):<4d}  {tot[0]:.3f}    {tot[1]:.3f}     {tot[2]:.3f}")
