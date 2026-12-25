
import numpy as np
import rbfsw
SYN_CONDS = [c for c in rbfsw.CONDS if c[0] != 'Block']
def real_task(name, seed, X, y):
    return rbfsw.run_split(X, y, seed, conds=rbfsw.CONDS, tag=name)
def syn_task(design, rep):
    rng = np.random.default_rng([abs(hash(design)) % 10000, rep, 5]) if False else np.random.default_rng({'linear':1,'nonlinear':2,'unequal':3}[design]*1000 + rep)
    X, y = rbfsw.gen_design(design, rng)
    extra = ('int',) if design == 'unequal' else ()
    return rbfsw.run_split(X, y, rep, conds=SYN_CONDS, extra=extra, tag=design)
