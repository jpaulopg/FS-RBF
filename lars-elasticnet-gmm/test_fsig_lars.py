"""Validação: LARS/EN em forma de Gram vs scikit-learn (dados completos) + GMM com NaN."""
import numpy as np
from sklearn.linear_model import lars_path_gram, ElasticNet
from fsig_lars import lars_gram_path, theta_at, MissingGMM

rng = np.random.default_rng(0)
N, P = 300, 12
A = rng.normal(size=(P, P))
X = rng.normal(size=(N, P)) @ A / 3
X = (X - X.mean(0)) / X.std(0)
th = np.zeros(P); th[[0, 3, 5, 8]] = [2, -1.5, 1, 0.7]
y = X @ th + rng.normal(size=N); y -= y.mean()

G, c = X.T @ X / N, X.T @ y / N

# 1) caminho LARS-lasso: nós e coeficientes vs sklearn
lp, tp = lars_gram_path(G, c)
al, _, co = lars_path_gram(Xy=X.T @ y, Gram=X.T @ X, n_samples=N, method='lasso')
err = max(np.abs(co[:, i] - theta_at(lp, tp, a)).max() for i, a in enumerate(al))
print(f"LARS-lasso vs sklearn.lars_path   max|Δθ| nos nós = {err:.2e}  (nós: {len(lp)} vs {len(al)})")

# 2) elastic net: ponto do caminho vs sklearn.ElasticNet (alpha, l1_ratio)
alpha, rho = 0.08, 0.6
en = ElasticNet(alpha=alpha, l1_ratio=rho, fit_intercept=False, tol=1e-12, max_iter=100000).fit(X, y)
lp, tp = lars_gram_path(G, c, l2=alpha * (1 - rho))
mine = theta_at(lp, tp, alpha * rho)
print(f"Elastic net vs sklearn.ElasticNet max|Δθ| = {np.abs(mine - en.coef_).max():.2e}")

# 3) GMM com NaN: recupera média/covariância sob MCAR 30%
Z = rng.multivariate_normal([1, -1, 0], [[1, .7, .3], [.7, 1, .2], [.3, .2, 1]], size=3000)
Zm = Z.copy(); Zm[rng.random(Z.shape) < .3] = np.nan
g = MissingGMM(1, max_iter=200).fit(Zm)
print("GMM(1) média :", np.round(g.mu_[0], 2), " cov err:", np.round(np.abs(g.Sigma_[0] - np.cov(Z.T)).max(), 3))
xb, Gx = g.moments(Zm)
print("E[XᵀX]/N vs empírico completo, max|Δ| =", np.round(np.abs(Gx / len(Z) - Z.T @ Z / len(Z)).max(), 3))
