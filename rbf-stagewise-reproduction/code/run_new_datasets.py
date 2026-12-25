
import os, sys, numpy as np, pandas as pd
os.chdir('/home/claude/results'); sys.path.insert(0, os.path.abspath('.cache')); C='.cache/'
from joblib import Parallel, delayed
def job(nm, rep):
    import rbfsw, rbfsw_y, rbfsw_mo
    X=np.load(C+nm+'_X.npy'); y=np.load(C+nm+'_y.npy'); seed=1000+rep
    conds=[('MCAR',.3),('MAR',.3)]; out=[]; err=None
    for f in (lambda: rbfsw.run_split(X,y,seed,conds,tag=nm)[0],
              lambda: rbfsw_y.run_split_y(X,y,seed,conds,tag=nm,gammas=(1.0,)),
              lambda: rbfsw_mo.run_split_mo(X,y,seed,conds,tag=nm)):
        try:
            r=f(); r=r[0] if isinstance(r,tuple) else r
            out+=list(r)
        except Exception as e: err=repr(e)
    return nm,rep,out,err
dss=['yacht','flare','ur3','wecSydney','wecTasmania']
res=Parallel(n_jobs=2)(delayed(job)(n,r) for n in dss[::-1] for r in range(12))
rows=[]; errs=[]
for nm,rep,out,err in res:
    rows+=out
    if err: errs.append((nm,rep,err))
pd.DataFrame(rows).to_csv('raw_newds.csv',index=False); print(len(rows),errs)
