"""HY1: field prediction for the warm-started Gibbs belief (shared by the 3x3 chain check and dw2run).

Belief: pi(h + D, J) with fixed J; D is the field difference from the prior field.
m: the chain's Rao-Blackwellised marginals of the posterior (after the day's evidence).

predict_hy(kind, D, m, ...) returns the next day's D:
  'LR'   : anchored factored target t = sigma(logit f(m) - (logit f(q) - logit q)), f = one-day factored
           prediction (exact 2^deg closure); field step by the mean-field linear-response inverse of the
           covariance (Kappen and Rodriguez 1998): D += (logit t - logit m) - J A (t - m).
  'LRmf' : same with the mean-field closure for f.
  'SAa'  : anchored diagonal shift D += [logit f(m) - logit m] - [logit f(q) - logit q].
Anchoring makes the prediction leave the prior unchanged when there is no evidence (f's own
fixed point is not the Ising prior marginal q).
"""
import numpy as np


def _logit(p):
    p = np.clip(p, 1e-12, 1 - 1e-12)
    return np.log(p / (1 - p))


def _sig(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -700, 700)))


class HyPredictor:
    def __init__(self, ff_factory, q, J, A, rho):
        """ff_factory(m, meanfield) -> object with .predict(rho), .p and .ops (a factored filter)."""
        self.ff_factory, self.q, self.J, self.A, self.rho = ff_factory, q, J, A, rho
        self.lq = _logit(q)
        self.anchor = {}
        self.ops = np.zeros(5, np.int64)
        for mf in (False, True):
            f = ff_factory(q.copy(), mf); f.predict(rho)
            self.anchor[mf] = _logit(f.p) - self.lq

    def f(self, m, mf):
        ff = self.ff_factory(np.clip(m, 1e-12, 1 - 1e-12), mf)
        ff.predict(self.rho)
        self.ops += ff.ops
        return ff.p

    def predict(self, kind, D, m):
        if self.rho == 0.0:
            return D.copy()
        mf = kind.endswith('mf')
        p = self.f(m, mf)
        E = len(D)
        if kind == 'SAa':
            self.ops[3] += 3 * E; self.ops[0] += 3 * E
            return D + (_logit(p) - _logit(m)) - self.anchor[False]
        t = _sig(_logit(p) - self.anchor[mf])
        self.ops[3] += 4 * E; self.ops[0] += 4 * E + int(self.A.sum())
        return D + (_logit(t) - _logit(m)) - self.J * (self.A @ (t - m))
