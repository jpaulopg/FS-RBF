"""Benchmark: LARS / Elastic Net com dados faltantes (MCAR) em dados não gaussianos."""
import sys, time
import numpy as np
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from fsig_lars import GMMElasticNetLARS

P, N_TR, N_TE, SIGMA = 15, 200, 4000, 1.0
L2 = (0.0, 0.05, 0.2, 0.5)


def make_data(rng, n, theta):
    # mistura de 2 gaussianas correlacionadas (não gaussiano)
    idx = np.arange(P)
    S = 0.6 ** np.abs(idx[:, None] - idx[None, :])
    comp = rng.random(n) < 0.5
    X = np.where(comp[:, None],
                 rng.multivariate_normal(np.full(P, 1.5), S, n),
                 rng.multivariate_normal(np.full(P, -1.5), 0.6 * S, n))
    f = X @ theta
    return X, f, f + SIGMA * rng.normal(size=n)


def run(p_miss, seed):
    rng = np.random.default_rng(seed)
    theta = np.zeros(P); theta[[0, 2, 5, 8, 11]] = [2, -1.5, 1.2, 1.0, -0.8]
    X, f, y = make_data(rng, N_TR, theta)
    Xte, fte, _ = make_data(rng, N_TE, theta)
    Xm = X.copy(); Xm[rng.random(X.shape) < p_miss] = np.nan
    out = {}

    def score(name, est):
        out[name] = (np.mean((est.predict(Xte) - fte) ** 2), np.linalg.norm(est.coef_ - theta))

    kw = dict(l2_grid=L2, random_state=seed, gmm_kwargs=dict(max_iter=60, tol=1e-4))
    score('oracle (dados completos)', GMMElasticNetLARS('listwise', **kw).fit(X, y))
    if (~np.isnan(Xm).any(1)).sum() >= 30:
        score('LWD', GMMElasticNetLARS('listwise', **kw).fit(Xm, y))
    Xi = IterativeImputer(max_iter=15, random_state=seed).fit_transform(Xm)
    score('MICE + EN', GMMElasticNetLARS('listwise', **kw).fit(Xi, y))
    Xiy = IterativeImputer(max_iter=15, random_state=seed).fit_transform(np.column_stack([Xm, y]))[:, :P]
    score('MICE(X,y) + EN', GMMElasticNetLARS('listwise', **kw).fit(Xiy, y))
    score('GMM-CMI (plugin)', GMMElasticNetLARS('plugin', **kw).fit(Xm, y))
    score('GMM-esperado [artigo: só X]', GMMElasticNetLARS('expected', **kw).fit(Xm, y))
    score('GMM(X,y)-CMI (plugin+y)', GMMElasticNetLARS('plugin', use_y=True, **kw).fit(Xm, y))
    score('GMM(X,y)-esperado (nosso)', GMMElasticNetLARS('expected', use_y=True, **kw).fit(Xm, y))
    return out


if __name__ == '__main__':
    n_rep = int(sys.argv[1]) if len(sys.argv) > 1 else 15
    for p in (0.1, 0.3, 0.5):
        t = time.time()
        acc = {}
        for s in range(n_rep):
            for k, v in run(p, s).items():
                acc.setdefault(k, []).append(v)
        print(f"\n=== MCAR {int(p*100)}% | N={N_TR}, P={P}, {n_rep} repetições ({time.time()-t:.0f}s) ===")
        print(f"{'método':32s} {'MSE excesso (média±ep)':>24s} {'‖θ̂−θ‖₂':>10s}  n")
        for k, v in acc.items():
            v = np.array(v)
            print(f"{k:32s} {v[:,0].mean():10.3f} ± {v[:,0].std()/np.sqrt(len(v)):6.3f}   {v[:,1].mean():8.3f}  {len(v)}")
