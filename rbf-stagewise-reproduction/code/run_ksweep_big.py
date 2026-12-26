"""K sweep (K=1,3,5; K=2 is in the main results) for UR3, WEC-Sydney, WEC-Tasmania.
Free path, RBF-Mean, MCAR and MAR at 30%, 12 splits, seeds 1000+rep. Needs rbfsw.py and run_review.py."""
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import rbfsw as R, run_review as RR
C = '.cache/'
def job(nm, tag, rep):
    X = np.load(C+nm+'_X.npy'); y = np.load(C+nm+'_y.npy'); seed = 1000+rep
    idx = R.make_split(len(y), seed); rows = []; err = None
    try:
        for kind, rate in [('MCAR', .3), ('MAR', .3)]:
            m = RR.make_mask2(kind, rate, X, idx, seed)
            for K in (1, 3, 5):
                PK = R.prepare(X, y, idx, m, K=K, seed=seed)
                for r in R.run_methods(PK, ['mean'], caps=(None,))['rows']:
                    rows.append(dict(tag=tag, seed=seed, mech=kind, rate=rate, K=K, **r))
    except Exception as e:
        err = repr(e)
    return rows, err
if __name__ == '__main__':
    for nm, tag in [('ur3', 'UR3'), ('wecSydney', 'WEC-Sydney'), ('wecTasmania', 'WEC-Tasmania')]:
        out = Parallel(n_jobs=2)(delayed(job)(nm, tag, r) for r in range(12))
        pd.DataFrame([r for rows, _ in out for r in rows]).to_csv(f'raw_ksweep_big_{tag}.csv', index=False)
