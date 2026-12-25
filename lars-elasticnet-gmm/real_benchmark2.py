"""Datasets reais do usuário (CSV) com seleção do nº de gaussianas por AIC/BIC."""
import sys, time, warnings
import numpy as np, pandas as pd
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from fsig_lars import GMMElasticNetLARS, fit_gmm_path, select_gmm
warnings.filterwarnings('ignore')

SPEC = {'glass': ('data/glass.csv', 'RI'),                       # alvo: índice de refração
        'concrete': ('data/concrete.csv', 'strength'),           # alvo: resistência à compressão
        'vehicle': ('data/vehicle.csv', 'SCALED_RADIUS_GYRATION')}
KMAX = 3

def get(name):
    f, tgt = SPEC[name]; d = pd.read_csv(f)
    return d.drop(columns=tgt).values.astype(float), d[tgt].values.astype(float)

def run(name, p, seed):
    X, y = get(name); N, P = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N); ntr = int(2 * N / 3); tr, te = perm[:ntr], perm[ntr:]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    mu, sd = Xtr.mean(0), Xtr.std(0); Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ym, ys = ytr.mean(), ytr.std(); ytr = (ytr - ym) / ys; yte = (yte - ym) / ys
    Xm = Xtr.copy(); Xm[rng.random(Xm.shape) < p] = np.nan
    for j in range(P):
        if np.isnan(Xm[:, j]).all(): Xm[0, j] = Xtr[0, j]
    kw = dict(l2_grid=(0.0, 0.05, 0.2), random_state=seed)
    ref = GMMElasticNetLARS('listwise', **kw).fit(Xtr, ytr)
    res, ks = {}, {}
    def sc(k, e): res[k] = (np.mean((e.predict(Xte) - yte) ** 2) / np.var(yte), np.linalg.norm(e.coef_ - ref.coef_))
    sc('oracle (completo)', ref)
    if (~np.isnan(Xm).any(1)).sum() >= max(20, 2 * P): sc('LWD', GMMElasticNetLARS('listwise', **kw).fit(Xm, ytr))
    Xi = IterativeImputer(max_iter=15, random_state=seed).fit_transform(Xm)
    sc('MICE + EN', GMMElasticNetLARS('listwise', **kw).fit(Xi, ytr))
    fx = fit_gmm_path(Xm, KMAX, seed, max_iter=40, tol=1e-4, reg=1e-2)
    fz = fit_gmm_path(np.column_stack([Xm, ytr]), KMAX, seed, max_iter=40, tol=1e-4, reg=1e-2)
    gx, gb, ga = select_gmm(fx, 'bic'), select_gmm(fz, 'bic'), select_gmm(fz, 'aic')
    ks['K_BIC'], ks['K_AIC'] = gb.C, ga.C
    sc('GMM-CMI (X, BIC)', GMMElasticNetLARS('plugin', gmm=gx, **kw).fit(Xm, ytr))
    sc('esperado só X (artigo)', GMMElasticNetLARS('expected', gmm=gx, **kw).fit(Xm, ytr))
    sc('plugin + y (BIC)', GMMElasticNetLARS('plugin', use_y=True, gmm=gb, **kw).fit(Xm, ytr))
    sc('esperado + y (BIC)', GMMElasticNetLARS('expected', use_y=True, gmm=gb, **kw).fit(Xm, ytr))
    sc('esperado + y (AIC)', GMMElasticNetLARS('expected', use_y=True, gmm=ga, **kw).fit(Xm, ytr))
    return res, ks

if __name__ == '__main__':
    name, n_rep = sys.argv[1], int(sys.argv[2])
    rates = [float(a) for a in sys.argv[3:]] or [0.1, 0.3, 0.5]
    X, y = get(name)
    print(f"\n##### {name}: N={X.shape[0]}, P={X.shape[1]} ({n_rep} repetições, K∈1..{KMAX})", flush=True)
    for p in rates:
        t = time.time(); acc, kk = {}, {}
        for s in range(n_rep):
            r, ks = run(name, p, s)
            for k, v in r.items(): acc.setdefault(k, []).append(v)
            for k, v in ks.items(): kk.setdefault(k, []).append(v)
        print(f"--- MCAR {int(p*100)}%  ({time.time()-t:.0f}s)  K escolhido médio: BIC={np.mean(kk['K_BIC']):.2f} AIC={np.mean(kk['K_AIC']):.2f}")
        print(f"{'método':26s} {'NMSE teste':>20s} {'EDBM':>8s}  n")
        for k, v in acc.items():
            v = np.array(v)
            print(f"{k:26s} {v[:,0].mean():8.3f} ± {v[:,0].std()/np.sqrt(len(v)):5.3f}   {v[:,1].mean():7.3f}  {len(v)}", flush=True)
