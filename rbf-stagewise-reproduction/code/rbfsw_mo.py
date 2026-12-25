
import numpy as np, warnings
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from sklearn.linear_model import BayesianRidge
from sklearn.ensemble import ExtraTreesRegressor
import rbfsw as R
warnings.filterwarnings('ignore')

def phi(X, h):
    return np.exp(-(X[..., None] - R.CENTERS)**2/(2*h*h)).reshape(len(X), -1)

def imputed_sets(P):
    tr, va, te = P['idx']; Xs = P['Xs']; out = {}
    def imp_all(imputer):
        imputer.fit(Xs[tr]); return [imputer.transform(Xs[i]) for i in (tr, va, te)]
    out['mice_pm'] = [imp_all(IterativeImputer(BayesianRidge(), sample_posterior=False, max_iter=10, random_state=0))]
    out['mice_avg'] = [imp_all(IterativeImputer(BayesianRidge(), sample_posterior=True, max_iter=10, random_state=j)) for j in range(10)]
    out['missforest'] = [imp_all(IterativeImputer(ExtraTreesRegressor(n_estimators=30, min_samples_leaf=3, n_jobs=1, random_state=0), max_iter=5, random_state=0, initial_strategy='mean'))]
    return out

def run_imputers(P, caps=(1, 2, 3, 4, None), hs=(0.6, 1.2)):
    tr, va, te = P['idx']; yc = P['yc']; ys = P['ys']; p = P['p']
    ytr, yva, yte = yc[tr], yc[va], yc[te]; ntr = len(tr); rows = []
    for name, sets in imputed_sets(P).items():
        best = {}
        for h in hs:
            F = [np.mean([phi(s[k], h) for s in sets], 0) for k in range(3)]
            Mtr, Mva, Mte, _ = R._std(*F)
            starts = R._blocks(p, 5); G = Mtr.T @ Mtr/ntr; s_ = Mtr.T @ ytr/ntr
            for cap in caps:
                path = R.stagewise_path(G, s_, starts, cap=cap)
                r = R.select_path(path, Mva, yva, Mte, yte, starts)
                if cap not in best or r[0] < best[cap][0]: best[cap] = (r[0], r[1], r[2], h)
        for cap, (e, t, ng, h) in best.items():
            rows.append(dict(method=name, cap='free' if cap is None else cap, h=h, rmse=t*ys, val=e*ys, ngroups=ng, note=''))
    return rows

def run_oracle(P, Xraw, mask, K=2, seed=0, caps=(1, 2, 3, 4, None)):
    tr, va, te = P['idx']; Xm = Xraw.astype(float).copy(); Xm[mask] = np.nan
    mu = np.nanmean(Xm[tr], 0); sd = np.nanstd(Xm[tr], 0); sd[sd < 1e-8] = 1
    Xfull = (Xraw.astype(float) - mu)/sd
    orc = R.GMM(K=K, seed=seed).fit(Xfull[tr])
    P2 = dict(P); P2['gmm'] = orc
    P2['cond'] = {nm: orc.cond(P['Xs'][i]) for nm, i in (('tr', tr), ('va', va), ('te', te))}
    res = R.run_methods(P2, ['fsig', 'imp', 'mean', 'cov'], caps=caps)
    return [dict(r, method='orc_' + r['method']) for r in res['rows']]

def run_split_mo(Xraw, y, seed, conds, K=2, tag=''):
    n = len(y); idx = R.make_split(n, seed); rows = []
    for kind, rate in conds:
        mask = R.make_mask(kind, rate, Xraw, idx, seed)
        P = R.prepare(Xraw, y, idx, mask, K=K, seed=seed)
        rs = run_imputers(P) + run_oracle(P, Xraw, mask, K=K, seed=seed)
        for r in rs: rows.append(dict(tag=tag, seed=seed, mech=kind, rate=rate, **r))
    return rows
