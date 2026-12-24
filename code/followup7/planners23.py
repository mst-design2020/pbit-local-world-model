# s23 (2026-12-24): standard planners for the comparison (plans/PLAN_S23.md, stage 3), on the agent's own learned table.
# Values are the discounted reach probability (goal = 1), the same quantity the p-bit network estimates; Q(s,a) = gamma sum_j P v_j.
# Every planner keeps its values between agent steps (warm start), is told which rows of the table changed, runs until its own
# stopping parameter is met or the per-step operation cap is used, and acts greedily on its values. Operation counts: ops23.
import heapq, math, numpy as np
import ops23
from ops23 import add, backup, B_IDX, B_P


class Base:
    def __init__(self, idx, pr, g, gamma, v0):
        self.g, self.gamma, self.v = g, gamma, v0.copy(); self.NS = len(g); self.ops = ops23.new(); self.backups = 0
        self.set_table(idx, pr, None)

    def set_table(self, idx, pr, changed):
        self.idx, self.pr = idx, pr; self.nz = ops23.Nnz(pr)

    def q(self, s): return self.gamma * (self.pr[s] * self.v[self.idx[s]]).sum(-1)

    qbits = None   # s24: values kept as unsigned fixed point with this many bits (None: float); arithmetic then counted as integer

    def _q(self, v):
        return v if self.qbits is None else np.round(v * (2 ** self.qbits - 1)) / (2 ** self.qbits - 1)

    def bk(self, s):
        """One full Bellman backup of state s; returns |change|."""
        if self.g[s]: return 0.0
        nv = self._q(self.q(s).max()); d = abs(nv - self.v[s]); self.v[s] = nv; backup(self.ops, self.nz, s); self.backups += 1; return d

    def policy(self): return (self.gamma * (self.pr * self.v[self.idx]).sum(-1)).argmax(-1)

    def cost(self, W): return ops23.total(self.ops, W)


class VI(Base):
    """Value iteration from the previous values. jacobi: every state from the last sweep; gs: in place (Gauss-Seidel, index order).
    Stops when the largest relative residual of a sweep is below delta."""
    def __init__(self, idx, pr, g, gamma, v0, gs=False):
        self.gs = gs; super().__init__(idx, pr, g, gamma, v0)

    def run(self, delta, cap, W):
        ng = np.nonzero(~self.g)[0]; c0 = self.cost(W); sweeps = 0
        while self.cost(W) - c0 < cap:
            if self.gs:
                rel = 0.0
                for s in ng:
                    d = self.bk(s); rel = max(rel, d / max(self.v[s], 1e-6))
            else:
                q = self.gamma * (self.pr * self.v[self.idx]).sum(-1); nv = self._q(q.max(-1)); nv[self.g] = 1.0
                rel = float((np.abs(nv - self.v) / np.maximum(self.v, 1e-6))[ng].max()); self.v = nv
                backup(self.ops, self.nz, ng); self.backups += len(ng)
            add(self.ops, nl=len(ng), cmp=len(ng)); sweeps += 1
            if rel < delta: break
        return sweeps


class PS(Base):
    """Prioritized sweeping (Moore & Atkeson 1993): the changed rows are queued with their own relative residual; after a backup
    of s with change dv, each predecessor p is queued with priority gamma * max_a P(s|p,a) * dv relative to its value.
    Each state is in the queue at most once, with the largest priority it was given (Moore & Atkeson; decrease-key done with lazy
    deletion: superseded heap entries are skipped, not backed up, and the heap is rebuilt when they outnumber the live ones; the
    heap cost is counted on the live size). Stops when the top priority is below delta or the queue is empty.
    (12-24 fix: the first version pushed duplicates and re-backed up stale entries; the heap grew without bound at small delta.)"""
    def set_table(self, idx, pr, changed):
        super().set_table(idx, pr, changed); NS = self.NS
        # predecessor lists {j: {s: max_a P(j|s,a)}}, kept incrementally: only the changed rows are rescanned (and counted)
        if not hasattr(self, 'pred'): self.pred = [dict() for _ in range(NS)]; self.succ = [dict() for _ in range(NS)]; rows = range(NS)
        else: rows = [] if changed is None else [int(c) for c in changed]
        for s in rows:
            for j in self.succ[s]: self.pred[j].pop(s, None)
            k = pr[s] > 0; js, ps = idx[s][k], pr[s][k]; d = {}
            for j, p in zip(js.tolist(), ps.tolist()): d[j] = max(d.get(j, 0.0), p)
            self.succ[s] = d
            for j, p in d.items(): self.pred[j][s] = p
            add(self.ops, cmp=int(k.sum()) + len(d), rd=int(k.sum()) * (ops23.B_IDX + ops23.B_P), wr=2 * len(d) * (ops23.B_IDX + ops23.B_P))
        if not hasattr(self, 'heap'): self.heap = []; self.prio = {}
        seed = np.arange(NS) if changed is None else changed
        for s in seed:
            s = int(s)
            if self.g[s]: continue
            r = abs(self.q(s).max() - self.v[s]); backup(self.ops, self.nz, s); self._push(s, r)

    def _push(self, s, r):
        r = r / max(self.v[s], 1e-6); add(self.ops, nl=1, cmp=1)
        if r > 1e-12 and r > self.prio.get(s, 0.0):
            self.prio[s] = r; heapq.heappush(self.heap, (-r, s)); add(self.ops, heap=math.log2(len(self.prio) + 1))
            if len(self.heap) > 2 * len(self.prio) + 64:
                self.heap = [(-p, x) for x, p in self.prio.items()]; heapq.heapify(self.heap); add(self.ops, heap=len(self.heap))

    def _top(self):
        while self.heap and self.prio.get(self.heap[0][1]) != -self.heap[0][0]: heapq.heappop(self.heap)   # superseded entry
        return -self.heap[0][0] if self.heap else None

    def run(self, delta, cap, W):
        c0 = self.cost(W); used = 0
        while self.cost(W) - c0 < cap:
            top = self._top()
            if top is None or top < delta: break
            _, s = heapq.heappop(self.heap); del self.prio[s]; add(self.ops, heap=math.log2(len(self.prio) + 2))
            dv = self.bk(s); used += 1
            if dv > 1e-12:
                for p, pp in self.pred[s].items(): add(self.ops, mul=2); self._push(p, self.gamma * pp * dv)
        return used


class LRTDP(Base):
    """Labeled RTDP (Bonet & Geffner 2003) for the reach probability (maximisation; warm values after a block are upper bounds).
    Trials from the agent's state follow the greedy action and sample successors from the table, backing up each visited state,
    until a goal, a solved state or the depth cap; then CHECKSOLVED in reverse order: a state is solved when every state of its
    greedy envelope has relative residual <= eps. On a table change the solved labels are removed either all ('all') or for the
    states that can reach a changed row ('reach', backward search over predecessors)."""
    def __init__(self, idx, pr, g, gamma, v0, unlabel='all', depth=None, rng=None):
        self.unlabel, self.depth, self.rng = unlabel, depth, rng; self.solved = np.zeros(len(g), bool); self.s0 = None
        super().__init__(idx, pr, g, gamma, v0); self.solved = g.copy()

    def set_table(self, idx, pr, changed):
        super().set_table(idx, pr, changed)
        if changed is None or not len(changed): return
        if self.unlabel == 'all': self.solved = self.g.copy(); add(self.ops, wr=self.NS); return
        rows = np.repeat(np.arange(self.NS), idx.shape[1] * idx.shape[2]); js = idx.reshape(-1); k = pr.reshape(-1) > 0
        pred = [[] for _ in range(self.NS)]
        for s, j in zip(rows[k], js[k]): pred[int(j)].append(int(s))
        seen = set(int(c) for c in changed); st = list(seen)
        while st:
            j = st.pop(); add(self.ops, cmp=len(pred[j]), rd=len(pred[j]) * ops23.B_IDX)
            for s in pred[j]:
                if s not in seen: seen.add(s); st.append(s)
        idxs = np.array(sorted(seen)); self.solved[idxs] = False; self.solved[self.g] = True

    def greedy(self, s):
        a = int(self.q(s).argmax()); backup(self.ops, self.nz, s); return a

    def residual(self, s):
        if self.g[s]: return 0.0
        backup(self.ops, self.nz, s); add(self.ops, nl=1)
        return abs(self.q(s).max() - self.v[s]) / max(self.v[s], 1e-6)

    def check_solved(self, s, eps):
        rv = True; open_, closed = [], []; seen = set()
        if not self.solved[s]: open_.append(s); seen.add(s)
        while open_:
            x = open_.pop(); closed.append(x)
            if self.residual(x) > eps: rv = False; continue
            a = self.greedy(x)
            for j, p in zip(self.idx[x, a], self.pr[x, a]):
                j = int(j)
                if p > 0 and not self.solved[j] and j not in seen: seen.add(j); open_.append(j)
            add(self.ops, cmp=self.nz.sa[x, a])
        if rv: self.solved[closed] = True
        else:
            for x in reversed(closed): self.bk(x)
        return rv

    def trial(self, s0, eps):
        visited = []; s = s0; d = 0
        while not self.solved[s] and d < self.depth:
            visited.append(s); self.bk(s); a = self.greedy(s)
            c = np.cumsum(self.pr[s, a]); j = int(np.searchsorted(c, self.rng.random() * c[-1], side='right'))
            j = min(j, len(c) - 1); add(self.ops, rng=1, cmp=math.log2(self.nz.sa[s, a] + 1))
            s = int(self.idx[s, a, j]); d += 1
        while visited:
            s = visited.pop()
            if not self.check_solved(s, eps): break

    def run(self, eps, cap, W):
        c0 = self.cost(W); trials = 0
        while not self.solved[self.s0] and self.cost(W) - c0 < cap:
            self.trial(self.s0, eps); trials += 1
        return trials


class RTDP(Base):
    """RTDP (Barto, Bradtke & Singh 1995), classic form: trials from the agent's state follow the greedy action, the next state is
    sampled from the table, and each visited state gets a full expected backup. 'trials' trials per agent step (or the cap)."""
    def __init__(self, idx, pr, g, gamma, v0, depth=None, rng=None):
        self.depth, self.rng = depth, rng; self.s0 = None; super().__init__(idx, pr, g, gamma, v0)

    def run(self, trials, cap, W):
        c0 = self.cost(W); t = 0
        while t < trials and self.cost(W) - c0 < cap:
            s = self.s0; d = 0
            while not self.g[s] and d < self.depth:
                self.bk(s); qa = self.q(s); a = int(qa.argmax()); backup(self.ops, self.nz, s)
                c = np.cumsum(self.pr[s, a]); j = min(int(np.searchsorted(c, self.rng.random() * c[-1], side='right')), len(c) - 1)
                add(self.ops, rng=1, cmp=math.log2(self.nz.sa[s, a] + 1)); s = int(self.idx[s, a, j]); d += 1
            t += 1
        return t


class MC(Base):
    """s24: the rollout algorithm (Bertsekas): at the agent's state, N rollouts per action on the learned table; the first step takes
    the action, then the base policy (greedy on the values of the first table, kept fixed); a rollout ends at a goal, with
    probability 1 - gamma per step (the same discounting as the network's rollouts) or at the depth cap. The action with the most
    goal arrivals is taken. No value table is updated after the start."""
    def __init__(self, idx, pr, g, gamma, v0, depth=None, rng=None):
        self.depth, self.rng = depth, rng; self.s0 = None; super().__init__(idx, pr, g, gamma, v0)
        self.base = super().policy(); self.choice = {}

    def set_table(self, idx, pr, changed):
        super().set_table(idx, pr, changed); self.cdf = np.cumsum(pr, -1); self.cdf[..., -1] = 1.0

    def run(self, N, cap, W):
        s = self.s0; A = self.pr.shape[1]; hits = np.zeros(A); c0 = self.cost(W)
        for a in range(A):
            for _ in range(int(N)):
                x, act, d = s, a, 0
                while d < self.depth and self.cost(W) - c0 < cap:
                    u = self.rng.random(); j = min(int(np.searchsorted(self.cdf[x, act], u, side='right')), self.cdf.shape[-1] - 1)
                    add(self.ops, rng=2, cmp=math.log2(self.nz.sa[x, act] + 1) + 2, rd=B_IDX + B_P)
                    x = int(self.idx[x, act, j]); d += 1
                    if self.g[x]: hits[a] += 1; add(self.ops, add=1); break
                    if self.rng.random() > self.gamma: break
                    act = int(self.base[x])
        add(self.ops, cmp=A)
        self.choice[s] = int(hits.argmax()); return int(N) * A

    def policy(self):
        p = self.base.copy()
        for s, a in self.choice.items(): p[s] = a
        return p
