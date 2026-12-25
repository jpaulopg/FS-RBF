"""
Experimentos sintéticos: particularidades do modelo (GMM + LARS/Elastic Net com estatísticas esperadas).
  A  papel do termo de covariância  × correlação entre features
  B  atenuação dos coeficientes     × taxa de falta (condicionar ou não em y)
  C  nº de gaussianas (AIC/BIC)     × estrutura de clusters
  D  mecanismo de falta             MCAR / MAR / MNAR
  E  alta dimensão (p/n)            recuperação do suporte
Uso: python synth_experiments.py <A|B|C|D|E> <repetições>
"""
import sys, json, time, warnings
import numpy as np
from scipy.special import expit
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
from fsig_lars import GMMElasticNetLARS, fit_gmm_path, select_gmm
warnings.filterwarnings('ignore')
GK = dict(max_iter=40, tol=1e-4, reg=1e-2)
L2 = (0.0, 0.05, 0.2)

def ar_cov(P, rho): i = np.arange(P); return rho ** np.abs(i[:, None] - i[None, :])

def make(rng, n, theta, K=1, rho=0.5, sep=0.0, sigma=1.0, centers=None):
    P = len(theta)
    if centers is None:
        centers = np.zeros((K, P)) if K == 1 else sep * rng.normal(size=(K, P))
    z = rng.integers(0, K, n)
    L = np.linalg.cholesky(ar_cov(P, rho))
    X = centers[z] + rng.normal(size=(n, P)) @ L.T
    f = X @ theta
    return X, f, f + sigma * rng.normal(size=n), centers

def mask_mcar(rng, X, p): return rng.random(X.shape) < p

def mask_logistic(rng, X, rate, cols, driver, b=1.5):
    """MAR (driver = outras colunas, sempre observadas) ou MNAR (driver=None: depende do próprio valor)."""
    Z = (X - X.mean(0)) / X.std(0); M = np.zeros(X.shape, bool)
    for j in cols:
        d = Z[:, driver(j)] if driver is not None else Z[:, j]
        lo, hi = -15, 15
        for _ in range(40):
            a = (lo + hi) / 2
            if expit(a + b * d).mean() > rate: hi = a
            else: lo = a
        M[:, j] = rng.random(len(X)) < expit(a + b * d)
    return M

def fit_all(Xm, y, seed, methods, Kmax=1, fixedK=None):
    """Treina os métodos pedidos; retorna dict nome->estimador (y já padronizado)."""
    kw = dict(l2_grid=L2, random_state=seed); out, info = {}, {}
    need_x = any(m in methods for m in ('cmi', 'literal'))
    need_z = any(m.startswith(('plugin_y', 'exp_y')) for m in methods)
    if need_x:
        fx = fit_gmm_path(Xm, Kmax, seed, **GK); gx = fx[fixedK - 1] if fixedK else select_gmm(fx, 'bic')
    if need_z:
        fz = fit_gmm_path(np.column_stack([Xm, y]), Kmax, seed, **GK)
        gz = {'bic': select_gmm(fz, 'bic'), 'aic': select_gmm(fz, 'aic')}
        for k in range(1, Kmax + 1): gz[f'K{k}'] = fz[k - 1]
        if fixedK: gz['bic'] = gz['aic'] = fz[fixedK - 1]
        info['K_bic'], info['K_aic'] = gz['bic'].C, gz['aic'].C
    for m in methods:
        if m == 'lwd':
            if (~np.isnan(Xm).any(1)).sum() >= 3 * Xm.shape[1]: out[m] = GMMElasticNetLARS('listwise', **kw).fit(Xm, y)
        elif m == 'mice':
            Xi = IterativeImputer(max_iter=10, random_state=seed).fit_transform(Xm)
            out[m] = GMMElasticNetLARS('listwise', **kw).fit(Xi, y)
        elif m == 'cmi': out[m] = GMMElasticNetLARS('plugin', gmm=gx, **kw).fit(Xm, y)
        elif m == 'literal': out[m] = GMMElasticNetLARS('expected', gmm=gx, **kw).fit(Xm, y)
        elif m.startswith('plugin_y'): out[m] = GMMElasticNetLARS('plugin', use_y=True, gmm=gz[m.split(':')[1]], **kw).fit(Xm, y)
        elif m.startswith('exp_y'): out[m] = GMMElasticNetLARS('expected', use_y=True, gmm=gz[m.split(':')[1]], **kw).fit(Xm, y)
    return out, info

def split_std(rng, theta, ntr, nte, **gen):
    X, f, y, cen = make(rng, ntr, theta, **gen)
    Xte, fte, _, _ = make(rng, nte, theta, centers=cen, **{k: v for k, v in gen.items() if k not in ('sep',)})
    ym, ys = y.mean(), y.std()
    return X, (y - ym) / ys, Xte, (fte - ym) / ys, ys

def nmse(est, Xte, fte): return float(np.mean((est.predict(Xte) - fte) ** 2) / np.var(fte))
def shrink(est, theta, ys):
    t = est.coef_ * ys; return float(t @ theta / (theta @ theta))
def f1(est, theta):
    s, h = theta != 0, np.abs(est.coef_) > 1e-8
    tp = (s & h).sum(); return float(2 * tp / (s.sum() + h.sum()))

THETA10 = np.array([2, 0, -1.5, 0, 1.2, 0, 0, 1.0, 0, -0.8])

def exp_A(n_rep):
    res = {}
    for rho in (0.0, 0.3, 0.6, 0.9):
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, y, Xte, fte, ys = split_std(rng, THETA10, 200, 3000, K=1, rho=rho)
            Xm = X.copy(); Xm[mask_mcar(rng, X, 0.4)] = np.nan
            ests, _ = fit_all(Xm, y, s, ['cmi', 'literal', 'plugin_y:K1', 'exp_y:K1'], Kmax=1, fixedK=1)
            ref = GMMElasticNetLARS('listwise', l2_grid=L2, random_state=s).fit(X, y)
            res.setdefault(f'{rho}', {}).setdefault('oracle', []).append(nmse(ref, Xte, fte))
            for k, e in ests.items(): res[f'{rho}'].setdefault(k, []).append(nmse(e, Xte, fte))
    return res

def exp_B(n_rep):
    res = {}
    for p in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, y, Xte, fte, ys = split_std(rng, THETA10, 300, 3000, K=1, rho=0.5)
            Xm = X.copy(); Xm[mask_mcar(rng, X, p)] = np.nan
            ests, _ = fit_all(Xm, y, s, ['cmi', 'literal', 'plugin_y:K1', 'exp_y:K1'], Kmax=1, fixedK=1)
            for k, e in ests.items(): res.setdefault(f'{p}', {}).setdefault(k, []).append(shrink(e, THETA10, ys))
    return res

def exp_C(n_rep):
    res = {}
    for Ktrue in (1, 2, 3, 4):
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, y, Xte, fte, ys = split_std(rng, THETA10, 300, 3000, K=Ktrue, rho=0.3, sep=1.8)
            Xm = X.copy(); Xm[mask_mcar(rng, X, 0.4)] = np.nan
            meths = ['mice', 'plugin_y:K1', 'exp_y:K1', 'exp_y:bic', 'exp_y:aic'] + ([f'exp_y:K{Ktrue}'] if Ktrue > 1 else [])
            ests, info = fit_all(Xm, y, s, meths, Kmax=5)
            d = res.setdefault(f'{Ktrue}', {'K_bic': [], 'K_aic': []})
            d['K_bic'].append(info['K_bic']); d['K_aic'].append(info['K_aic'])
            names = {'exp_y:K1': 'exp_y K=1', 'exp_y:bic': 'exp_y BIC', 'exp_y:aic': 'exp_y AIC', 'plugin_y:K1': 'plugin_y K=1', 'mice': 'MICE'}
            for k, e in ests.items(): d.setdefault(names.get(k, 'exp_y K=verdadeiro'), []).append(nmse(e, Xte, fte))
            if Ktrue == 1: d.setdefault('exp_y K=verdadeiro', []).append(d['exp_y K=1'][-1])
    return res

def exp_D(n_rep):
    res = {}
    for mech in ('MCAR', 'MAR', 'MNAR'):
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, y, Xte, fte, ys = split_std(rng, THETA10, 300, 3000, K=2, rho=0.5, sep=1.2)
            if mech == 'MCAR': M = mask_mcar(rng, X, 0.4)
            elif mech == 'MAR': M = mask_logistic(rng, X, 0.4, range(5, 10), lambda j: j - 5)
            else: M = mask_logistic(rng, X, 0.4, range(10), None)
            Xm = X.copy(); Xm[M] = np.nan
            ests, _ = fit_all(Xm, y, s, ['lwd', 'mice', 'cmi', 'plugin_y:bic', 'exp_y:bic'], Kmax=3)
            for k, e in ests.items(): res.setdefault(mech, {}).setdefault(k, []).append(nmse(e, Xte, fte))
    return res

def exp_E(n_rep):
    res = {}
    for P in (10, 30, 60):
        theta = np.zeros(P); theta[:5] = [2, -1.5, 1.2, 1.0, -0.8]
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, y, Xte, fte, ys = split_std(rng, theta, 100, 3000, K=1, rho=0.5)
            Xm = X.copy(); Xm[mask_mcar(rng, X, 0.3)] = np.nan
            ests, _ = fit_all(Xm, y, s, ['mice', 'cmi', 'exp_y:bic'], Kmax=1, fixedK=1)
            ref = GMMElasticNetLARS('listwise', l2_grid=L2, random_state=s).fit(X, y)
            d = res.setdefault(f'{P}', {})
            d.setdefault('oracle', []).append((nmse(ref, Xte, fte), f1(ref, theta)))
            for k, e in ests.items(): d.setdefault(k, []).append((nmse(e, Xte, fte), f1(e, theta)))
    return res


def make_signflip(rng, n, theta, rho=0.8, sigma=1.0):
    """2 clusters de mesma média e mesmas variâncias; correlações de sinal oposto entre vizinhos."""
    P = len(theta); S = ar_cov(P, rho); Dg = np.diag((-1.0) ** np.arange(P)); S2 = Dg @ S @ Dg
    z = rng.random(n) < 0.5
    X = np.where(z[:, None], rng.multivariate_normal(np.zeros(P), S, n), rng.multivariate_normal(np.zeros(P), S2, n))
    f = X @ theta
    return X, f, f + sigma * rng.normal(size=n)

def exp_F(n_rep):
    res = {}
    for p in (0.2, 0.4, 0.6):
        for s in range(n_rep):
            rng = np.random.default_rng(s)
            X, f, y = make_signflip(rng, 300, THETA10); Xte, fte, _ = make_signflip(rng, 3000, THETA10)
            ym, ys = y.mean(), y.std(); y = (y - ym) / ys; fte = (fte - ym) / ys
            Xm = X.copy(); Xm[mask_mcar(rng, X, p)] = np.nan
            ests, info = fit_all(Xm, y, s, ['mice', 'plugin_y:K1', 'exp_y:K1', 'exp_y:K2', 'exp_y:bic', 'exp_y:aic'], Kmax=3)
            d = res.setdefault(f'{p}', {'K_bic': [], 'K_aic': []})
            d['K_bic'].append(info['K_bic']); d['K_aic'].append(info['K_aic'])
            names = {'exp_y:K1': 'exp_y K=1', 'exp_y:K2': 'exp_y K=2', 'exp_y:bic': 'exp_y BIC', 'exp_y:aic': 'exp_y AIC', 'plugin_y:K1': 'plugin_y K=1', 'mice': 'MICE'}
            for k, e in ests.items(): d.setdefault(names[k], []).append(nmse(e, Xte, fte))
    return res

if __name__ == '__main__':
    name, n_rep = sys.argv[1], int(sys.argv[2])
    t = time.time(); r = globals()[f'exp_{name}'](n_rep)
    json.dump(r, open(f'synth_{name}.json', 'w'))
    print(f'exp {name}: {n_rep} reps, {time.time()-t:.0f}s')
