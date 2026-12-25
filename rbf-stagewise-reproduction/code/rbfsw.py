
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.special import logsumexp
from scipy.optimize import brentq
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor

LOG2PI = np.log(2*np.pi)
CENTERS = np.array([-2., -1., 0., 1., 2.])

# ---------------------------------------------------------------- GMM with missing data
def _patterns(X):
    M = np.isnan(X)
    pats, inv = np.unique(M, axis=0, return_inverse=True)
    inv = np.asarray(inv).ravel()
    return [(pats[g], np.where(inv == g)[0]) for g in range(len(pats))]

def e_step(X, w, mu, S, groups):
    n, p = X.shape; K = len(w)
    logp = np.zeros((n, K)); cm = np.empty((n, K, p)); cc = np.zeros((n, K, p, p))
    base = np.where(np.isnan(X), 0.0, X)
    for k in range(K): cm[:, k, :] = base
    for mask, R in groups:
        o = np.where(~mask)[0]; m = np.where(mask)[0]
        for k in range(K):
            if len(o) == 0:
                cm[R[:, None], k, m[None, :]] = mu[k][m]
                cc[R[:, None, None], k, m[None, :, None], m[None, None, :]] = S[k][np.ix_(m, m)]
                continue
            Soo = S[k][np.ix_(o, o)]
            c = cho_factor(Soo, lower=True)
            diff = (X[np.ix_(R, o)] - mu[k][o]).T
            A = cho_solve(c, diff)
            maha = (diff * A).sum(0)
            logdet = 2*np.log(np.diag(c[0])).sum()
            logp[R, k] = -0.5*(maha + logdet + len(o)*LOG2PI)
            if len(m):
                Smo = S[k][np.ix_(m, o)]
                Kt = cho_solve(c, Smo.T)                 # |o| x |m|
                cm[R[:, None], k, m[None, :]] = mu[k][m] + (Kt.T @ diff).T
                cc[R[:, None, None], k, m[None, :, None], m[None, None, :]] = S[k][np.ix_(m, m)] - Smo @ Kt
    lw = np.log(np.maximum(w, 1e-300)) + logp
    ll = logsumexp(lw, axis=1)
    resp = np.exp(lw - ll[:, None])
    return resp, cm, cc, ll

def m_step(resp, cm, cc, reg):
    n, K, p = cm.shape
    Nk = np.maximum(resp.sum(0), 1e-8); w = Nk/n
    mu = np.einsum('nk,nkp->kp', resp, cm)/Nk[:, None]
    S = np.empty((K, p, p))
    for k in range(K):
        d = cm[:, k, :] - mu[k]
        S[k] = (np.einsum('n,np,nq->pq', resp[:, k], d, d) + np.einsum('n,npq->pq', resp[:, k], cc[:, k]))/Nk[k] + reg*np.eye(p)
    return w, mu, S

class GMM:
    def __init__(s, K=2, reg=2e-3, max_iter=60, tol=1e-5, seed=0):
        s.K, s.reg, s.max_iter, s.tol, s.seed = K, reg, max_iter, tol, seed
    def fit(s, X):
        n, p = X.shape
        Xi = np.where(np.isnan(X), np.nanmean(X, 0), X)
        groups = _patterns(X)
        if s.K == 1: resp = np.ones((n, 1))
        else:
            lab = KMeans(s.K, n_init=3, random_state=s.seed).fit_predict(Xi)
            resp = np.eye(s.K)[lab]
        cm = np.repeat(Xi[:, None, :], s.K, 1); cc = np.zeros((n, s.K, p, p))
        s.w, s.mu, s.S = m_step(resp, cm, cc, s.reg)
        prev = -np.inf
        for it in range(s.max_iter):
            resp, cm, cc, ll = e_step(X, s.w, s.mu, s.S, groups)
            s.w, s.mu, s.S = m_step(resp, cm, cc, s.reg)
            cur = ll.mean()
            if abs(cur - prev) < s.tol: break
            prev = cur
        s.n_iter = it + 1
        return s
    def cond(s, X):
        groups = _patterns(X)
        resp, cm, cc, ll = e_step(X, s.w, s.mu, s.S, groups)
        return dict(pi=resp, cm=cm, cc=cc, X=X, groups=groups)

# ---------------------------------------------------------------- features
def feat_mean(c, h, centers=CENTERS):          # Eq. (1)
    pi, cm, cc = c['pi'], c['cm'], c['cc']
    v = np.einsum('nkjj->nkj', cc)
    hv = h*h + v
    a = h/np.sqrt(hv)
    val = a[..., None]*np.exp(-(cm[..., None] - centers)**2/(2*hv[..., None]))
    return np.einsum('nk,nkpl->npl', pi, val).reshape(len(pi), -1)

def cmean_mix(c): return np.einsum('nk,nkp->np', c['pi'], c['cm'])

def feat_imp(c, h, centers=CENTERS):
    xh = cmean_mix(c)
    return np.exp(-(xh[..., None] - centers)**2/(2*h*h)).reshape(len(xh), -1)

def sum_cov_x(c):
    pi, cm, cc = c['pi'], c['cm'], c['cc']
    m = np.einsum('nk,nkp->np', pi, cm); d = cm - m[:, None, :]
    return np.einsum('nk,nkpq->pq', pi, cc) + np.einsum('nk,nkp,nkq->pq', pi, d, d)

def sum_cov_phi(c, h, D=128, seed=0, centers=CENTERS):
    pi, cm, cc, X, groups = c['pi'], c['cm'], c['cc'], c['X'], c['groups']
    n, K, p = cm.shape; Lc = len(centers); d = p*Lc
    rng = np.random.default_rng(seed); tot = np.zeros((d, d))
    for mask, R in groups:
        m = np.where(mask)[0]
        if len(m) == 0: continue
        r = len(R); Z = rng.standard_normal((D, len(m)))
        base = np.where(np.isnan(X[R]), 0.0, X[R]); means = []
        for k in range(K):
            sub = cc[R, k][:, m][:, :, m] + 1e-9*np.eye(len(m))
            Lk = np.linalg.cholesky(sub)
            draws = cm[R, k][:, m][:, None, :] + np.einsum('rij,dj->rdi', Lk, Z)
            Xd = np.broadcast_to(base[:, None, :], (r, D, p)).copy(); Xd[:, :, m] = draws
            phi = np.exp(-(Xd[..., None] - centers)**2/(2*h*h)).reshape(r, D, d)
            mk = phi.mean(1); Pc = (phi - mk[:, None, :])*np.sqrt(pi[R, k])[:, None, None]
            Wf = Pc.reshape(r*D, d); tot += (Wf.T @ Wf)/D
            means.append(mk)
        Mk = np.stack(means, 1); mb = np.einsum('rk,rkd->rd', pi[R], Mk); dm = Mk - mb[:, None, :]
        tot += np.einsum('rk,rka,rkb->ab', pi[R], dm, dm)
    return tot

# ---------------------------------------------------------------- stagewise / group lasso
def stagewise_path(G, s, starts, eta=0.02, steps=400, rec=5, cap=None):
    d = len(s); nb = len(starts); ends = np.r_[starts[1:], d]
    beta = np.zeros(d); active = np.zeros(nb, bool); path = [beta.copy()]
    for t in range(steps):
        r = s - G @ beta
        nr2 = np.add.reduceat(r*r, starts)
        if cap is not None and active.sum() >= cap: nr2 = np.where(active, nr2, -1.0)
        j = int(np.argmax(nr2)); nr = np.sqrt(max(nr2[j], 0.0))
        if nr > 1e-12:
            sl = slice(starts[j], ends[j]); beta[sl] += eta*r[sl]/nr; active[j] = True
        if (t + 1) % rec == 0: path.append(beta.copy())
    return np.array(path)

def group_lasso_path(G, s, starts, lams, iters=3000, tol=1e-8):
    d = len(s); sizes = np.diff(np.r_[starts, d]); t = 1.0/np.linalg.eigvalsh(G)[-1]
    beta = np.zeros(d); out = []
    for lam in lams:
        z = beta.copy(); tk = 1.0
        for it in range(iters):
            u = z - t*(G @ z - s)
            nb = np.sqrt(np.add.reduceat(u*u, starts))
            bn = u*np.repeat(np.maximum(0.0, 1 - t*lam/np.maximum(nb, 1e-12)), sizes)
            tk1 = (1 + np.sqrt(1 + 4*tk*tk))/2
            conv = np.max(np.abs(bn - beta)) < tol
            z = bn + ((tk - 1)/tk1)*(bn - beta); beta = bn; tk = tk1
            if conv: break
        out.append(beta.copy())
    return np.array(out)

def select_path(path, Mva, yva, Mte, yte, starts):
    pv = Mva @ path.T
    e = np.sqrt(((pv - yva[:, None])**2).mean(0)); b = int(np.argmin(e))
    beta = path[b]; te = np.sqrt(((Mte @ beta - yte)**2).mean())
    ng = int((np.add.reduceat(beta**2, starts) > 1e-20).sum())
    return e[b], te, ng, b

def select_path_cap(path, Mva, yva, Mte, yte, starts, cap):
    ng_all = (np.add.reduceat(path**2, starts, axis=1) > 1e-20).sum(1)
    ok = np.where(ng_all <= cap)[0]
    pv = Mva @ path[ok].T
    e = np.sqrt(((pv - yva[:, None])**2).mean(0)); b = int(np.argmin(e)); beta = path[ok[b]]
    return e[b], np.sqrt(((Mte @ beta - yte)**2).mean()), int(ng_all[ok[b]]), int(ok[b])

def histgb(Xtr, ytr, Xva, yva, Xte, yte):
    best = None
    for dep in (2, 4, 6):
        m = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.06, max_depth=dep,
                                          early_stopping=False, random_state=0).fit(Xtr, ytr)
        ev = np.array([np.sqrt(((p - yva)**2).mean()) for p in m.staged_predict(Xva)])
        b = int(np.argmin(ev))
        if best is None or ev[b] < best[0]:
            for i, p in enumerate(m.staged_predict(Xte)):
                if i == b: te = np.sqrt(((p - yte)**2).mean()); break
            best = (ev[b], te, dep, b + 1)
    return best

# ---------------------------------------------------------------- masks, splits, preparation
def mask_mcar(rng, shape, rate): return rng.random(shape) < rate

def mask_mar(rng, X, rate, tr, slope=1.3):
    z = (X[:, 0] - X[tr, 0].mean())/X[tr, 0].std(); z = np.clip(z, -4, 4)
    f = lambda a: (1/(1 + np.exp(-(a + slope*z[tr])))).mean() - rate
    a = brentq(f, -40, 40); pr = 1/(1 + np.exp(-(a + slope*z)))
    M = rng.random(X.shape) < pr[:, None]; M[:, 0] = False
    return M

def mask_block(rng, n, p, rate=0.3, ngroups=3):
    M = np.zeros((n, p), bool)
    for g in np.array_split(np.arange(p), ngroups): M[np.ix_(rng.random(n) < rate, g)] = True
    return M

def make_split(n, seed):
    rng = np.random.default_rng(1000 + seed); perm = rng.permutation(n)
    ntr, nva = int(round(0.6*n)), int(round(0.2*n))
    return perm[:ntr], perm[ntr:ntr + nva], perm[ntr + nva:]

def prepare(Xraw, y, idx, mask, K=2, seed=0):
    tr, va, te = idx
    Xm = Xraw.astype(float).copy(); Xm[mask] = np.nan
    mu = np.nanmean(Xm[tr], 0); sd = np.nanstd(Xm[tr], 0); sd[sd < 1e-8] = 1
    Xs = (Xm - mu)/sd; ym = y[tr].mean(); ys = y[tr].std(); yc = (y - ym)/ys
    gmm = GMM(K=K, seed=seed).fit(Xs[tr])
    cond = {nm: gmm.cond(Xs[i]) for nm, i in (('tr', tr), ('va', va), ('te', te))}
    return dict(Xs=Xs, yc=yc, ys=ys, idx=idx, gmm=gmm, cond=cond, p=Xs.shape[1])

# ---------------------------------------------------------------- methods
def _std(Mtr, Mva, Mte, SC=None):
    cmn = Mtr.mean(0); csd = Mtr.std(0); csd[csd < 1e-8] = 1.0
    out = [(M - cmn)/csd for M in (Mtr, Mva, Mte)]
    if SC is not None: SC = SC/np.outer(csd, csd)
    return out[0], out[1], out[2], SC

def _blocks(p, per): return np.arange(p)*per

def _feats(P, kind, h):
    cs = [P['cond'][k] for k in ('tr', 'va', 'te')]; p = P['p']
    if kind == 'fsig':  return [cmean_mix(c) for c in cs], 1
    if kind in ('mean', 'cov', 'gam'):  return [feat_mean(c, h) for c in cs], 5
    if kind == 'imp':   return [feat_imp(c, h) for c in cs], 5
    if kind in ('mask', 'int'):
        out = []
        for c in cs:
            F = feat_imp(c, h).reshape(len(c['X']), p, 5); mk = np.isnan(c['X']).astype(float)[..., None]
            parts = [F, mk]
            if kind == 'int':   # relevant input = column 1; interact its mask with all RBFs of the proxy (column 0)
                parts[0] = np.concatenate([F, mk], 2)
                inter = mk[:, 1, :][:, None, :]*F[:, 0, :][:, None, :]*1.0   # (n,1,5)
                pad = np.zeros((len(F), p, 5)); pad[:, 0, :] = inter[:, 0, :]
                parts = [F, mk, pad]
            out.append(np.concatenate(parts, 2).reshape(len(F), -1))
        return out, (6 if kind == 'mask' else 11)
    raise ValueError(kind)

def run_methods(P, methods, caps=(None,), hs=(0.6, 1.2), want_fixed=False):
    tr, va, te = P['idx']; yc = P['yc']; ys = P['ys']; p = P['p']
    ytr, yva, yte = yc[tr], yc[va], yc[te]; ntr = len(tr)
    rows = []; cache_SC = {}
    def SCphi(h):
        if h not in cache_SC: cache_SC[h] = sum_cov_phi(P['cond']['tr'], h)
        return cache_SC[h]
    fixed = None
    for kind in methods:
        if kind == 'histgb':
            Xs = P['Xs']; e, t, dep, nt = histgb(Xs[tr], ytr, Xs[va], yva, Xs[te], yte)
            rows.append(dict(method='histgb', cap='free', h=np.nan, rmse=t*ys, val=e*ys, ngroups=np.nan, note=f'depth{dep},trees{nt}')); continue
        best = {}   # cap -> (val, test, ng, h)
        hlist = (None,) if kind == 'fsig' else hs
        for h in hlist:
            F, per = _feats(P, kind, h)
            if kind == 'fsig': SC = sum_cov_x(P['cond']['tr']); gam = 1.0
            elif kind == 'cov': SC = SCphi(h); gam = 1.0
            else: SC = None; gam = 0.0
            if kind == 'cov': pass
            Mtr, Mva, Mte, SCs = _std(*F, SC=SC)
            d = Mtr.shape[1]; starts = _blocks(p, per)
            if per == 1: starts = np.arange(p)
            if kind in ('int',): starts = _blocks(p, per)
            G0 = Mtr.T @ Mtr/ntr; s = Mtr.T @ ytr/ntr
            G = G0 + (gam*SCs/ntr if SCs is not None else 0.0)
            if kind == 'gam':
                lmax = np.max(np.sqrt(np.add.reduceat(s*s, starts)))
                lams = lmax*np.geomspace(0.95, 0.007, 22)
                path = np.vstack([np.zeros((1, d)), group_lasso_path(G0, s, starts, lams)])   # first row = null model (lambda >= lambda_max)
                for cap in caps:
                    r = select_path(path, Mva, yva, Mte, yte, starts) if cap is None else select_path_cap(path, Mva, yva, Mte, yte, starts, cap)
                    if cap not in best or r[0] < best[cap][0]: best[cap] = (r[0], r[1], r[2], h)
            else:
                for cap in caps:
                    path = stagewise_path(G, s, starts, cap=cap)
                    r = select_path(path, Mva, yva, Mte, yte, starts)
                    if cap not in best or r[0] < best[cap][0]: best[cap] = (r[0], r[1], r[2], h)
                    if want_fixed and kind == 'mean' and cap == 3:
                        # fixed-support ablation inputs
                        b = r[3]; beta = path[b]; act = np.where(np.add.reduceat(beta**2, starts) > 1e-20)[0]
                        if fixed is None or r[0] < fixed['val']:
                            fixed = dict(val=r[0], h=h, act=act, Mtr=Mtr, Mte=Mte, SC=SCphi(h)/np.outer(Mtr.std(0)*0+1, Mtr.std(0)*0+1))
                            # keep raw SC rescaled by the same column sds used in _std
                            fixed['SC'] = _std(*F, SC=SCphi(h))[3]
        for cap, (e, t, ng, h) in best.items():
            rows.append(dict(method=kind, cap='free' if cap is None else cap, h=h, rmse=t*ys, val=e*ys, ngroups=ng, note=''))
    out = dict(rows=rows)
    if want_fixed and fixed is not None:
        act = fixed['act']; per = 5; cols = np.concatenate([np.arange(a*per, (a + 1)*per) for a in act])
        Mtr = fixed['Mtr'][:, cols]; Mte = fixed['Mte'][:, cols]; SC = fixed['SC'][np.ix_(cols, cols)]
        fr = []
        for gam in (0.0, 0.25, 0.5, 1.0):
            G = (Mtr.T @ Mtr + gam*SC)/ntr + 1e-3*np.eye(len(cols)); s = Mtr.T @ ytr/ntr
            beta = np.linalg.solve(G, s)
            fr.append(dict(gamma=gam, rmse=np.sqrt(((Mte @ beta - yte)**2).mean())*ys, condvar=float(beta @ SC @ beta/ntr)*ys**2, h=fixed['h'], support=list(map(int, act))))
        out['fixed'] = fr
    return out

# ---------------------------------------------------------------- conditions
CONDS = [('MCAR', .1), ('MCAR', .3), ('MCAR', .5), ('MAR', .1), ('MAR', .3), ('MAR', .5), ('Block', .3)]

def make_mask(kind, rate, Xraw, idx, seed):
    rng = np.random.default_rng([seed, int(rate*100), {'MCAR': 1, 'MAR': 2, 'Block': 3}[kind], 77])
    n, p = Xraw.shape
    if kind == 'MCAR': return mask_mcar(rng, (n, p), rate)
    if kind == 'MAR': return mask_mar(rng, Xraw, rate, idx[0])
    return mask_block(rng, n, p, rate)

ALL = ['fsig', 'imp', 'mean', 'cov', 'mask', 'gam', 'histgb']
CORE = ['fsig', 'imp', 'mean', 'cov']

def run_split(Xraw, y, seed, conds=CONDS, extra=(), K=2, tag=''):
    n = len(y); idx = make_split(n, seed); rows = []; fixed_rows = []
    for kind, rate in conds:
        mask = make_mask(kind, rate, Xraw, idx, seed) if kind != 'Natural' else np.zeros(Xraw.shape, bool)
        P = prepare(Xraw, y, idx, mask, K=K, seed=seed)
        full = (kind in ('Block', 'Natural')) or abs(rate - 0.3) < 1e-9
        methods = (ALL + list(extra)) if full else CORE
        caps = (1, 2, 3, 4, None) if (kind in ('MCAR', 'MAR') and abs(rate - 0.3) < 1e-9) else (None,)
        res = run_methods(P, methods, caps=caps, want_fixed=(kind in ('MCAR', 'MAR') and abs(rate - 0.3) < 1e-9))
        for r in res['rows']: rows.append(dict(tag=tag, seed=seed, mech=kind, rate=rate, miss_frac=float(mask.mean()), **r))
        for r in res.get('fixed', []): fixed_rows.append(dict(tag=tag, seed=seed, mech=kind, rate=rate, **r))
    return rows, fixed_rows

# ---------------------------------------------------------------- synthetic designs
def gen_design(kind, rng):
    p = 8
    if kind in ('linear', 'nonlinear'):
        n = 750; comp = rng.integers(0, 2, n); m1 = np.linspace(0.8, -0.8, p); mus = np.stack([m1, -m1])
        Sg = 0.65**np.abs(np.subtract.outer(np.arange(p), np.arange(p))); Lc = np.linalg.cholesky(Sg)
        X = mus[comp] + rng.standard_normal((n, p)) @ Lc.T; a, b, c = X[:, 0], X[:, 1], X[:, 2]
        f = 1.5*a - 1.2*b + 0.8*c if kind == 'linear' else 2*np.sin(1.8*a) + 1.3*np.cos(2*b) + 1.2*np.tanh(c)
        y = f + 0.6*rng.standard_normal(n)
    else:
        n = 1000; S = rng.integers(0, 2, n)
        Z = rng.normal(np.where(S == 0, -1.6, 1.6), 0.45); V = rng.normal(0, np.where(S == 0, 0.45, 1.9))
        X = np.column_stack([Z, V, rng.standard_normal((n, 6))])
        y = 4*np.exp(-V**2/(2*0.55**2)) + 0.3*rng.standard_normal(n)
    return X, y
