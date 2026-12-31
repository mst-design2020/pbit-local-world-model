"""Censored generator of the chip on states with at most K active bits (plan 13.2, 14.1):
single-bit heat-bath flips at rate r*sigmoid(-dE); flips that would create K+1 active bits are
rejected.  Reversible w.r.t. exp(-E) restricted to the subspace.  Returns lambda_2.., stationary
masses.  K = M gives the full chain (small M only)."""
import itertools, numpy as np
import scipy.sparse as sp, scipy.sparse.linalg as sla


def energy(state, h, A, B):
    n = len(state)
    e = A * (n - 1) ** 2 - sum(h[i] for i in state)
    st = set(state)
    e -= B * sum(1 for i in state if i + 1 in st)
    return e


def censored(h, A, B, K, r=1.0, k_eig=5):
    M = len(h)
    states = [()]
    for n in range(1, K + 1):
        states += list(itertools.combinations(range(M), n))
    index = {s: i for i, s in enumerate(states)}
    E = np.array([energy(s, h, A, B) for s in states])
    rows, cols, vals = [], [], []
    for a, s in enumerate(states):
        st = set(s)
        for i in range(M):
            t = tuple(sorted(st ^ {i}))
            if len(t) > K: continue
            b = index[t]
            rate = r / (1.0 + np.exp(E[b] - E[a]))
            rows.append(a); cols.append(b); vals.append(rate)
    N = len(states)
    Q = sp.csr_matrix((vals, (rows, cols)), shape=(N, N))
    Q = Q - sp.diags(np.asarray(Q.sum(1)).ravel())
    w = np.exp(-(E - E.min())); w /= w.sum()
    d = np.sqrt(w)
    S = sp.diags(d) @ Q @ sp.diags(1 / d)
    S = (S + S.T) / 2
    if N <= 1200:
        lam = np.sort(np.linalg.eigvalsh(S.toarray()))[::-1]
    else:
        lam = np.sort(sla.eigsh(S.tocsc(), k=k_eig + 1, sigma=1e-9, which='LM', return_eigenvectors=False))[::-1]
    nact = np.array([len(s) for s in states])
    one = np.zeros(M)
    for a, s in enumerate(states):
        if len(s) == 1: one[s[0]] = w[a]
    return dict(lam=-lam[1:k_eig + 1], lam1=lam[0], mass_by_n=np.bincount(nact, w), one_hot=one)
