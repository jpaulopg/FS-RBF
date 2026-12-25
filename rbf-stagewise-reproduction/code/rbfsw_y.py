"""RBF-Cov with the covariance penalty conditioned on y (EM-consistent expected loss).

Training features: m_i = E[phi(x_i) | x_obs, y_i], penalty Sigma_i = Cov[phi(x_i) | x_obs, y_i]
under a joint K-component GMM on (X, y). Validation/test features use x_obs only
(y unknown), exactly as in the other methods. gamma = 1 is the exact expected squared loss.
"""
import numpy as np
import rbfsw as R


def _xpart(c, p):
    X = c['X'][:, :p]
    return dict(pi=c['pi'], cm=c['cm'][:, :, :p], cc=c['cc'][:, :, :p, :p], X=X, groups=R._patterns(X))


def prepare_y(Xraw, y, idx, mask, K=2, seed=0):
    tr, va, te = idx
    P = R.prepare(Xraw, y, idx, mask, K=K, seed=seed)           # x-only GMM, same standardization as other methods
    Xs, yc, p = P['Xs'], P['yc'], P['p']
    J = np.column_stack([Xs, yc])                                # joint (X, y); y observed in train only
    gj = R.GMM(K=K, seed=seed).fit(J[tr])
    Jtr = J[tr]
    Jva = J[va].copy(); Jva[:, -1] = np.nan
    Jte = J[te].copy(); Jte[:, -1] = np.nan
    P['condy'] = {'tr': _xpart(gj.cond(Jtr), p), 'va': _xpart(gj.cond(Jva), p), 'te': _xpart(gj.cond(Jte), p)}
    return P


def run_covy(P, caps=(None,), hs=(0.6, 1.2), gammas=(1.0,), tag='covy'):
    tr, va, te = P['idx']; yc = P['yc']; ys = P['ys']; p = P['p']
    ytr, yva, yte = yc[tr], yc[va], yc[te]; ntr = len(tr); rows = []
    for gam in gammas:
        best = {}
        for h in hs:
            F = [R.feat_mean(P['condy'][k], h) for k in ('tr', 'va', 'te')]
            SC = R.sum_cov_phi(P['condy']['tr'], h)
            Mtr, Mva, Mte, SCs = R._std(*F, SC=SC)
            starts = R._blocks(p, 5)
            G = Mtr.T @ Mtr/ntr + gam*SCs/ntr; s = Mtr.T @ ytr/ntr
            for cap in caps:
                path = R.stagewise_path(G, s, starts, cap=cap)
                r = R.select_path(path, Mva, yva, Mte, yte, starts)
                if cap not in best or r[0] < best[cap][0]: best[cap] = (r[0], r[1], r[2], h)
        name = tag if len(gammas) == 1 else f'{tag}_g{gam}'
        for cap, (e, t, ng, h) in best.items():
            rows.append(dict(method=name, cap='free' if cap is None else cap, h=h, rmse=t*ys, val=e*ys, ngroups=ng, note=''))
    return rows


def run_split_y(Xraw, y, seed, conds, K=2, tag='', gammas=(1.0,)):
    n = len(y); idx = R.make_split(n, seed); rows = []
    for kind, rate in conds:
        mask = R.make_mask(kind, rate, Xraw, idx, seed) if kind != 'Natural' else np.zeros(Xraw.shape, bool)
        P = prepare_y(Xraw, y, idx, mask, K=K, seed=seed)
        caps = (1, 2, 3, 4, None) if (kind in ('MCAR', 'MAR') and abs(rate - 0.3) < 1e-9) else (None,)
        for r in run_covy(P, caps=caps, gammas=gammas):
            rows.append(dict(tag=tag, seed=seed, mech=kind, rate=rate, miss_frac=float(mask.mean()), **r))
    return rows
