"""Benchmark em dados reais (scikit-learn embutidos) com falta MCAR injetada no treino."""
import sys, time, warnings
import numpy as np
from sklearn.datasets import load_diabetes, load_wine, load_iris, load_breast_cancer
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from fsig_lars import GMMElasticNetLARS, MissingGMM
warnings.filterwarnings('ignore')

def get(name):
    if name == 'diabetes':
        d = load_diabetes(); return d.data, d.target
    if name == 'wine':      # alvo: teor alcoólico
        d = load_wine(); X = d.data; j = list(d.feature_names).index('alcohol')
        return np.delete(X, j, 1), X[:, j]
    if name == 'iris':      # alvo: largura da pétala
        d = load_iris(); return d.data[:, :3], d.data[:, 3]
    if name == 'breast_cancer':   # alvo: concavidade média
        d = load_breast_cancer(); X = d.data; j = list(d.feature_names).index('mean concavity')
        return np.delete(X, j, 1), X[:, j]

def fit_gmm(Z, seed):
    kw = dict(max_iter=40, tol=1e-4, reg=1e-2)
    fits = [MissingGMM(c, random_state=seed, **kw).fit(Z) for c in (1, 2)]
    return min(fits, key=lambda g: g.bic_)

def run(name, p, seed):
    X, y = get(name); N, P = X.shape
    rng = np.random.default_rng(seed)
    perm = rng.permutation(N); ntr = int(2 * N / 3)
    tr, te = perm[:ntr], perm[ntr:]
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    mu, sd = Xtr.mean(0), Xtr.std(0); Xtr = (Xtr - mu) / sd; Xte = (Xte - mu) / sd
    ym, ys = ytr.mean(), ytr.std(); ytr = (ytr - ym) / ys; yte = (yte - ym) / ys
    Xm = Xtr.copy(); Xm[rng.random(Xm.shape) < p] = np.nan
    for j in range(P):                       # garante ao menos 1 observado por coluna
        if np.isnan(Xm[:, j]).all(): Xm[0, j] = Xtr[0, j]
    kw = dict(l2_grid=(0.0, 0.05, 0.2), random_state=seed)
    ref = GMMElasticNetLARS('listwise', **kw).fit(Xtr, ytr)
    res = {}
    def sc(k, e): res[k] = (np.mean((e.predict(Xte) - yte) ** 2) / np.var(yte), np.linalg.norm(e.coef_ - ref.coef_))
    sc('oracle (completo)', ref)
    if (~np.isnan(Xm).any(1)).sum() >= max(20, 2 * P):
        sc('LWD', GMMElasticNetLARS('listwise', **kw).fit(Xm, ytr))
    Xi = IterativeImputer(max_iter=15, random_state=seed).fit_transform(Xm)
    sc('MICE + EN', GMMElasticNetLARS('listwise', **kw).fit(Xi, ytr))
    gx = fit_gmm(Xm, seed); gz = fit_gmm(np.column_stack([Xm, ytr]), seed)
    sc('GMM-CMI (plugin, X)', GMMElasticNetLARS('plugin', gmm=gx, **kw).fit(Xm, ytr))
    sc('esperado, só X (artigo)', GMMElasticNetLARS('expected', gmm=gx, **kw).fit(Xm, ytr))
    sc('plugin + y', GMMElasticNetLARS('plugin', use_y=True, gmm=gz, **kw).fit(Xm, ytr))
    sc('esperado + y (nosso)', GMMElasticNetLARS('expected', use_y=True, gmm=gz, **kw).fit(Xm, ytr))
    return res

if __name__ == '__main__':
    name, n_rep = sys.argv[1], int(sys.argv[2])
    rates = [float(a) for a in sys.argv[3:]] or [0.1, 0.3, 0.5]
    X, y = get(name)
    print(f"\n##### {name}: N={X.shape[0]}, P={X.shape[1]} (treino 2/3, teste 1/3, {n_rep} repetições)", flush=True)
    for p in rates:
        t = time.time(); acc = {}
        for s in range(n_rep):
            for k, v in run(name, p, s).items(): acc.setdefault(k, []).append(v)
        print(f"--- MCAR {int(p*100)}%  ({time.time()-t:.0f}s)")
        print(f"{'método':26s} {'NMSE teste':>20s} {'EDBM':>8s}  n")
        for k, v in acc.items():
            v = np.array(v)
            print(f"{k:26s} {v[:,0].mean():8.3f} ± {v[:,0].std()/np.sqrt(len(v)):5.3f}   {v[:,1].mean():7.3f}  {len(v)}", flush=True)
