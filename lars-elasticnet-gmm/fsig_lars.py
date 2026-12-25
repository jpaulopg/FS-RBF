"""
LARS / Elastic Net para dados incompletos via estatísticas suficientes esperadas.

Ideia (generaliza o FSIG de Veras et al. 2019):
    LARS, lasso e elastic net só usam os dados por G = XᵀX e c = Xᵀy.
    Com X incompleto e um modelo p(x) (GMM), minimizamos a perda quadrática ESPERADA
        E[ ||y - Xθ||² | X_obs ] = θᵀ E[XᵀX] θ - 2 E[X]ᵀy · θ + yᵀy
    e rodamos LARS em (E[XᵀX], E[Xᵀy]).  E[XᵀX] = E[X]ᵀE[X] + Σ_i Cov_i é PSD,
    logo o problema continua convexo.

Modos:
    'expected'  -> G = Σ_i E[x_i x_iᵀ | x_obs]   (proposta; termo de covariância incluído)
    'plugin'    -> G = E[X]ᵀE[X]                  (imputação pela média condicional, CMI)
    'listwise'  -> linhas completas / dados já imputados (baseline, LARS/EN clássico)
"""
import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import logsumexp


# ----------------------------------------------------------------------------
# 1. GMM com dados faltantes (EM)
# ----------------------------------------------------------------------------
class MissingGMM:
    """Mistura de gaussianas de covariância cheia ajustada por EM com entradas NaN."""

    def __init__(self, n_components=2, max_iter=100, tol=1e-5, reg=1e-3, random_state=0):
        self.C, self.max_iter, self.tol, self.reg = n_components, max_iter, tol, reg
        self.random_state = random_state

    # -- utilidades ---------------------------------------------------------
    @staticmethod
    def _groups(X):
        mask = np.isnan(X)
        groups = {}
        for i, row in enumerate(mask):
            groups.setdefault(row.tobytes(), []).append(i)
        out = []
        for key, idx in groups.items():
            miss = np.frombuffer(key, dtype=bool)
            out.append((np.where(~miss)[0], np.where(miss)[0], np.array(idx)))
        return out

    def _init(self, X):
        N, P = X.shape
        Xf = np.where(np.isnan(X), np.nanmean(X, 0), X)
        rng = np.random.default_rng(self.random_state)
        if self.C == 1:
            resp = np.ones((N, 1))
        else:
            try:
                from sklearn.mixture import GaussianMixture
                gm = GaussianMixture(self.C, reg_covar=self.reg, random_state=self.random_state)
                resp = gm.fit(Xf).predict_proba(Xf)
            except Exception:
                resp = rng.dirichlet(np.ones(self.C), N)
        Nk = resp.sum(0) + 1e-10
        self.w_ = Nk / N
        self.mu_ = (resp.T @ Xf) / Nk[:, None]
        self.Sigma_ = np.empty((self.C, P, P))
        for c in range(self.C):
            d = Xf - self.mu_[c]
            self.Sigma_[c] = (resp[:, c, None] * d).T @ d / Nk[c] + self.reg * np.eye(P)

    # -- E-step: retorna responsabilidades, E[x|c,x_obs] e covariância condicional ---
    def _estep(self, X, groups):
        N, P = X.shape
        C = self.C
        logp = np.empty((N, C))
        xhat = np.empty((N, C, P))
        Ct = []
        for O, M, idx in groups:
            n = len(idx)
            Xo = X[np.ix_(idx, O)]
            cts = np.zeros((C, len(M), len(M)))
            for c in range(C):
                mu, S = self.mu_[c], self.Sigma_[c]
                tmp = np.empty((n, P))
                tmp[:, O] = Xo
                if len(O) == 0:
                    logp[idx, c] = 0.0
                    tmp[:, M] = mu[M]
                    cts[c] = S[np.ix_(M, M)]
                else:
                    L = cholesky(S[np.ix_(O, O)], lower=True)
                    diff = (Xo - mu[O]).T
                    Z = solve_triangular(L, diff, lower=True)
                    logp[idx, c] = -0.5 * (len(O) * np.log(2 * np.pi)
                                           + 2 * np.log(np.diag(L)).sum() + (Z ** 2).sum(0))
                    if len(M):
                        SMO = S[np.ix_(M, O)]
                        tmp[:, M] = mu[M] + (SMO @ cho_solve((L, True), diff)).T       # Eq. 11
                        cts[c] = S[np.ix_(M, M)] - SMO @ cho_solve((L, True), SMO.T)   # Eq. 12
                xhat[idx, c, :] = tmp
            Ct.append(cts)
        lp = logp + np.log(self.w_)
        ll = logsumexp(lp, axis=1)
        resp = np.exp(lp - ll[:, None])
        return resp, xhat, Ct, ll.sum()

    def fit(self, X):
        X = np.asarray(X, float)
        N, P = X.shape
        groups = self._groups(X)
        self._init(X)
        prev = -np.inf
        for _ in range(self.max_iter):
            resp, xhat, Ct, ll = self._estep(X, groups)
            Nk = resp.sum(0) + 1e-10
            self.w_ = Nk / N
            self.mu_ = np.einsum('ic,icp->cp', resp, xhat) / Nk[:, None]
            S = np.empty((self.C, P, P))
            for c in range(self.C):
                A = xhat[:, c, :]
                S[c] = (resp[:, c, None] * A).T @ A
            for (O, M, idx), cts in zip(groups, Ct):
                for c in range(self.C):
                    S[c][np.ix_(M, M)] += resp[idx, c].sum() * cts[c]
            for c in range(self.C):
                S[c] = S[c] / Nk[c] - np.outer(self.mu_[c], self.mu_[c]) + self.reg * np.eye(P)
            self.Sigma_ = S
            if abs(ll - prev) < self.tol * abs(ll):
                break
            prev = ll
        self.loglik_ = ll
        self.n_params_ = self.C * P + self.C * P * (P + 1) / 2 + self.C - 1
        self.bic_ = -2 * ll + self.n_params_ * np.log(N)
        self.aic_ = -2 * ll + 2 * self.n_params_
        return self

    def moments(self, X, per_row=False):
        """E[x_i | x_obs], Σ_i E[x_i x_iᵀ | x_obs] (e, opcionalmente, cada E[x_i x_iᵀ])."""
        X = np.asarray(X, float)
        N, P = X.shape
        groups = self._groups(X)
        resp, xhat, Ct, _ = self._estep(X, groups)       # resp = posterior p(c | x_obs)
        xbar = np.einsum('ic,icp->ip', resp, xhat)
        Gi = np.zeros((N, P, P)) if per_row else None
        G = np.zeros((P, P))
        for c in range(self.C):
            A = xhat[:, c, :]
            if per_row:
                Gi += resp[:, c, None, None] * A[:, :, None] * A[:, None, :]
            else:
                G += (resp[:, c, None] * A).T @ A
        for (O, M, idx), cts in zip(groups, Ct):
            for c in range(self.C):
                add = resp[idx, c][:, None, None] * cts[c][None]
                if per_row:
                    Gi[np.ix_(idx, M, M)] += add
                else:
                    G[np.ix_(M, M)] += add.sum(0)
        return xbar, (Gi if per_row else G)


def fit_gmm_path(Z, max_components=4, seed=0, **kw):
    """Ajusta GMMs com K=1..max_components (uma vez) para seleção por AIC/BIC."""
    return [MissingGMM(k, random_state=seed, **kw).fit(Z) for k in range(1, max_components + 1)]


def select_gmm(fits, criterion='bic'):
    """Escolhe o GMM com menor AIC ou BIC."""
    return min(fits, key=lambda g: g.bic_ if criterion == 'bic' else g.aic_)


# ----------------------------------------------------------------------------
# 2. LARS-lasso / elastic net na forma de Gram
# ----------------------------------------------------------------------------
def lars_gram_path(G, c, l2=0.0, max_steps=None, eps=1e-10):
    """
    Caminho LARS-lasso para   min_θ ½ θᵀ(G + l2·I)θ − cᵀθ + λ‖θ‖₁
    (com l2>0 é o 'naive elastic net' de Zou & Hastie).  Usa só G e c.
    Retorna (lambdas decrescentes, thetas) nos nós; o caminho é linear por partes em λ.
    """
    P = len(c)
    G = G + l2 * np.eye(P)
    theta = np.zeros(P)
    C = c.astype(float).copy()                    # correlação  c − Gθ
    active, lam_path, th_path = [], [], []
    lam = np.abs(C).max()
    lam_path.append(lam); th_path.append(theta.copy())
    max_steps = max_steps or 8 * P
    for _ in range(max_steps):
        if lam <= eps:
            break
        if not active:
            active.append(int(np.argmax(np.abs(C))))
        A = np.array(active)
        s = np.sign(C[A])
        w = np.linalg.solve(G[np.ix_(A, A)], s)
        a = G[:, A] @ w
        # entrada de uma nova variável
        inact = np.setdiff1d(np.arange(P), A)
        g_enter, j_enter = lam, None                # lam = ir até λ=0
        if len(inact):
            with np.errstate(divide='ignore', invalid='ignore'):
                g1 = np.where(1 - a[inact] > eps, (lam - C[inact]) / (1 - a[inact]), np.inf)
                g2 = np.where(1 + a[inact] > eps, (lam + C[inact]) / (1 + a[inact]), np.inf)
            g = np.minimum(g1, g2)
            k = int(np.argmin(g))
            if g[k] < g_enter:
                g_enter, j_enter = g[k], int(inact[k])
        # saída (cruzamento de zero, lasso)
        g_drop, j_drop = np.inf, None
        with np.errstate(divide='ignore', invalid='ignore'):
            r = -theta[A] / w
        ok = r > eps
        if ok.any():
            k = int(np.argmin(np.where(ok, r, np.inf)))
            g_drop, j_drop = r[k], int(A[k])
        gamma = min(g_enter, g_drop)
        theta[A] += gamma * w
        C -= gamma * a
        lam -= gamma
        if g_drop < g_enter:
            theta[j_drop] = 0.0
            active.remove(j_drop)
        elif j_enter is not None:
            active.append(j_enter)
        lam_path.append(max(lam, 0.0)); th_path.append(theta.copy())
        if j_enter is None and g_drop >= g_enter:
            break
    return np.array(lam_path), np.array(th_path)


def theta_at(lam_path, th_path, lam):
    """Interpola o caminho (linear por partes) em λ."""
    if lam >= lam_path[0]:
        return th_path[0].copy()
    if lam <= lam_path[-1]:
        return th_path[-1].copy()
    k = np.searchsorted(-lam_path, -lam) - 1
    l0, l1 = lam_path[k], lam_path[k + 1]
    t = (l0 - lam) / (l0 - l1) if l0 > l1 else 0.0
    return th_path[k] + t * (th_path[k + 1] - th_path[k])


# ----------------------------------------------------------------------------
# 3. Estimador: GMM + LARS/Elastic Net sobre estatísticas esperadas
# ----------------------------------------------------------------------------
class GMMElasticNetLARS:
    """
    mode: 'expected' | 'plugin' | 'listwise'
    l2_grid: valores de ridge (escala padronizada, diag(G/N)≈1); (0,) = lasso/LARS puro.
    n_components: int ou 'bic' (testa 1..max_components).
    """

    def __init__(self, mode='expected', use_y=False, n_components=2, max_components=3,
                 l2_grid=(0.0,), n_folds=5, n_ratios=40, random_state=0, gmm_kwargs=None, gmm=None,
                 criterion='bic'):
        self.criterion = criterion   # 'bic' | 'aic' quando n_components='auto'
        self.gmm = gmm              # GMM pré-ajustado (reuso); deve ter sido ajustado em [X,y] se use_y
        self.mode, self.use_y = mode, use_y
        self.n_components, self.max_components = n_components, max_components
        self.l2_grid, self.n_folds, self.n_ratios = tuple(l2_grid), n_folds, n_ratios
        self.random_state, self.gmm_kwargs = random_state, (gmm_kwargs or {})

    # -- estatísticas por linha, já centradas e padronizadas ----------------
    def _row_stats(self, X, y):
        if self.mode == 'listwise':
            keep = ~np.isnan(X).any(1)
            X, y = X[keep], y[keep]
            xbar, Gi = X, X[:, :, None] * X[:, None, :]
        else:
            P = X.shape[1]
            Z = np.column_stack([X, y]) if self.use_y else X     # use_y: condiciona também em y
            if self.gmm is not None:
                self.gmm_ = self.gmm
            elif self.n_components in ('auto', 'bic', 'aic'):
                crit = self.n_components if self.n_components in ('bic', 'aic') else self.criterion
                fits = fit_gmm_path(Z, self.max_components, self.random_state, **self.gmm_kwargs)
                self.gmm_ = select_gmm(fits, crit)
            else:
                self.gmm_ = MissingGMM(self.n_components, **self.gmm_kwargs).fit(Z)
            xbar, Gi = self.gmm_.moments(Z, per_row=True)
            xbar, Gi = xbar[:, :P], Gi[:, :P, :P]
            if self.mode == 'plugin':
                Gi = xbar[:, :, None] * xbar[:, None, :]
        N = len(y)
        m = xbar.mean(0)
        var = Gi[:, np.arange(Gi.shape[1]), np.arange(Gi.shape[1])].mean(0) - m ** 2
        D = np.sqrt(np.maximum(var, 1e-12))
        ybar = y.mean()
        yc = y - ybar
        xc = xbar - m
        Gc = Gi - xbar[:, :, None] * m[None, None, :] - m[None, :, None] * xbar[:, None, :] \
             + m[:, None] * m[None, :]
        Gs = Gc / (D[:, None] * D[None, :])
        cs = xc * yc[:, None] / D
        self.m_, self.D_, self.ybar_ = m, D, ybar
        return Gs, cs, yc ** 2, N

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y, float)
        Gi, ci, yyi, N = self._row_stats(X, y)
        G, c = Gi.sum(0) / N, ci.sum(0) / N
        lam_max = np.abs(c).max()
        ratios = np.logspace(0, -3, self.n_ratios)
        rng = np.random.default_rng(self.random_state)
        perm = rng.permutation(N)
        folds = np.array_split(perm, self.n_folds)
        best = (np.inf, None, None)
        self.cv_ = {}
        for l2 in self.l2_grid:
            loss = np.zeros(len(ratios))
            for k in range(self.n_folds):
                va = folds[k]
                tr = np.concatenate([folds[j] for j in range(self.n_folds) if j != k])
                Gt, ct = Gi[tr].sum(0) / len(tr), ci[tr].sum(0) / len(tr)
                Gv, cv, yv = Gi[va].sum(0) / len(va), ci[va].sum(0) / len(va), yyi[va].mean()
                lp, tp = lars_gram_path(Gt, ct, l2)
                lmx = np.abs(ct).max()
                for r, ratio in enumerate(ratios):
                    th = theta_at(lp, tp, ratio * lmx)
                    loss[r] += (th @ Gv @ th - 2 * cv @ th + yv) / self.n_folds
            self.cv_[l2] = loss
            r = int(np.argmin(loss))
            if loss[r] < best[0]:
                best = (loss[r], l2, ratios[r])
        _, self.l2_, self.ratio_ = best
        self.lam_path_, self.th_path_ = lars_gram_path(G, c, self.l2_)
        th_std = theta_at(self.lam_path_, self.th_path_, self.ratio_ * lam_max)
        self.coef_ = th_std / self.D_
        self.intercept_ = self.ybar_ - self.m_ @ self.coef_
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        if np.isnan(X).any():                       # em predição, usa média condicional (marginal em x)
            g, P = self.gmm_, X.shape[1]
            gx = MissingGMM(g.C)
            gx.w_, gx.mu_, gx.Sigma_ = g.w_, g.mu_[:, :P], g.Sigma_[:, :P, :P]
            X, _ = gx.moments(X)
        return X @ self.coef_ + self.intercept_
