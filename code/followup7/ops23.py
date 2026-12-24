# s23 (2026-12-24): operation counts for every planner, by category, from the sizes the code actually touches.
# Counts are derived per call from the code's structure (sparse: only transition entries with p > 0 are counted, for every method).
# Categories: mul, add, cmp, nl (exp, log, sqrt, erf, division), rng (uniform draws), rd / wr (bytes), heap (priority-queue sift steps).
import numpy as np

CATS = ('mul', 'add', 'cmp', 'nl', 'rng', 'rd', 'wr', 'heap')
# weights fixed before the runs (plans PLAN_S23.md): W1 every operation 1; W2 rough CPU effort. Bytes are reported separately.
W1 = dict(mul=1, add=1, cmp=1, nl=1, rng=1, heap=1)
W2 = dict(mul=1, add=1, cmp=1, nl=20, rng=10, heap=1)
B_IDX, B_P, B_V = 4, 8, 8   # bytes per successor index, probability, value


def new(): return {k: 0.0 for k in CATS + ('pb_mac', 'pb_flip', 'iadd', 'imul')}   # tags (subsets of the categories): native p-bit part, integer arithmetic (s24)

def add(acc, **kw):
    for k, v in kw.items(): acc[k] += float(v)

def total(acc, W): return sum(acc[k] * W[k] for k in W)


class Nnz:
    """Number of p > 0 entries per (state, action) of the current table."""
    def __init__(self, pr):
        self.sa = (pr > 0).sum(-1)                 # (NS, A)
        self.s = self.sa.sum(-1)                   # (NS,)
        self.all = int(self.s.sum())


def backup(acc, nz, s_rows):
    """Full Bellman backup max_a gamma sum_j P v_j on the rows s_rows (all actions)."""
    k = int(nz.s[s_rows].sum()) if np.ndim(s_rows) else int(nz.s[s_rows]); A = nz.sa.shape[1]; r = np.size(s_rows)
    add(acc, mul=k + A * r, add=k, cmp=A * r, rd=k * (B_IDX + B_P + B_V), wr=B_V * r)


def pbit_tick(acc, net, nz, S, K):
    """One tick of the follow-up 5 network (s12.Net.step / s18._net_step) on the updated states S (array of indices).
    Action probabilities on the rows R = S plus the states the K rollouts stand on; K replica fields on S; averages and tracking on S."""
    NS, A = nz.sa.shape; R = np.union1d(S, net.walk); nR = len(R); nS = len(S)
    kR = int(nz.s[R].sum())
    add(acc, mul=kR + 4 * nR * A, add=kR + 3 * nR * A, nl=3 * nR * A, cmp=2 * nR * A, rd=kR * (B_IDX + B_P + B_V))      # Q, se, softmax
    add(acc, rng=NS, cmp=nR * A)                                                                                          # action draw
    a = getattr(net, '_last_a', None)
    kf = int(nz.s[S].sum() / A) if a is None else int(nz.sa[S, a[S]].sum())
    add(acc, mul=K * kf + K * nS, add=K * kf, rd=kf * (B_IDX + 4) + K * kf / 8)                                           # replica fields
    add(acc, rng=K * NS, cmp=K * nS, add=K * nS, wr=K * nS / 8)                                                           # new bits, mean
    # the part a p-bit device does natively (replica fields and the stochastic bit decisions), kept apart for the hardware view
    acc['pb_mac'] = acc.get('pb_mac', 0.0) + K * kf; acc['pb_flip'] = acc.get('pb_flip', 0.0) + K * nS
    add(acc, mul=10 * nS, add=12 * nS, nl=4 * nS, cmp=4 * nS, wr=5 * B_V * nS)                                            # averages, jump test, counts
    if net.cfg.get('track'): add(acc, mul=24 * nS, add=14 * nS, nl=nS, wr=10 * B_V * nS)                                  # s17 variance tracking
    kw = int(np.mean(nz.sa[net.walk].max(-1)))
    add(acc, rng=2 * K, cmp=K * kw + 2 * K, add=NS + K, mul=NS)                                                           # rollouts, occupancy
    add(acc, cmp=NS * A)                                                                                                  # read-out action


def eled_stop(acc, nz, NS, A, diag):
    """One tick of the ELed stopping rule (s20rule.think, ei_stop with signed_var/bread/dread), all states, all actions."""
    k = nz.all; kd = int(nz.s.sum() / A)
    add(acc, mul=k + NS, add=k + NS, cmp=A * NS, rd=k * (B_IDX + B_P + B_V))          # residual read through the model
    add(acc, mul=kd + NS, add=kd + NS, rd=kd * (B_IDX + B_P + B_V))                   # Delta propagated along the read action
    add(acc, mul=2 * k + NS, add=2 * k, cmp=2 * A * NS, rd=k * (B_IDX + B_P + B_V))   # Q and Q2 (and argmax, gain)
    add(acc, mul=k + kd + 6 * NS, add=kd + 4 * NS, nl=NS)                             # P^2, noise of the read residual (with infl)
    add(acc, mul=2 * kd, add=kd)                                                      # Vd propagated
    add(acc, mul=2 * k, add=k, rd=k * (B_IDX + B_P + B_V))                            # VQ
    add(acc, cmp=A * NS)                                                              # second action c2
    if diag: add(acc, mul=4 * kd, add=4 * kd)                                         # E2-b: merged successor lists of the pair
    else: add(acc, add=NS)
    add(acc, mul=8 * NS, add=6 * NS, nl=4 * NS)                                       # expected improvement (erf, exp, sqrt, div)
    add(acc, mul=2 * NS, add=2 * NS, nl=1, cmp=2)                                     # occupancy weights, window test


def s17_stop(acc, nz, NS, A):
    """One tick of the follow-up 5 stopping rule (s16.think, stop='resid', read='q', wave on), all states."""
    kd = int(nz.s.sum() / A)
    add(acc, mul=nz.all + 12 * NS, add=nz.all + 10 * NS, nl=4 * NS, cmp=A * NS + kd + 4 * NS, rd=nz.all * (B_IDX + B_P + B_V))
