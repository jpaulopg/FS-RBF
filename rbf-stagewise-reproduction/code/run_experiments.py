"""Driver used to run the experiments (12 paired splits per dataset, joblib with 2 workers).
Place the data files as described in data_notes/README.md, then run from this folder.
Datasets: Concrete, Airfoil, Auto MPG, Automobile, Red Wine (UCI). Synthetic designs: tasks.syn_task."""
import numpy as np, pandas as pd, rbfsw, tasks
from joblib import Parallel, delayed

def run_real(tag, X, y, extra_conds=()):
    conds = list(rbfsw.CONDS) + list(extra_conds)
    out = Parallel(n_jobs=2)(delayed(rbfsw.run_split)(X, y, s, conds=conds, tag=tag) for s in range(12))
    rows = pd.DataFrame([r for o in out for r in o[0]]); fixed = pd.DataFrame([r for o in out for r in o[1]])
    rows.to_csv(f'raw_real_{tag}.csv', index=False); fixed.to_csv(f'raw_fixed_{tag}.csv', index=False)

if __name__ == '__main__':
    w = pd.read_csv('winequality-red.csv', sep=';')
    run_real('RedWine', w.iloc[:, :-1].values.astype(float), w.quality.values.astype(float))
    # Automobile: numeric columns of imports-85 (15), target price, rows without price dropped, plus the natural-missingness condition:
    # run_real('Automobile', X, y, extra_conds=[('Natural', 0.0)])
    # Synthetic: Parallel(n_jobs=2)(delayed(tasks.syn_task)(d, r) for d in ('linear','nonlinear','unequal') for r in range(20))
