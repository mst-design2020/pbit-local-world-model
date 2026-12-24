# s24 (2026-12-24): the network with everything outside the p-bit sampling done on bit ratios and integer counts
# (plans: sims/e22/s24/PLAN_S24.md). Parts, each switched on by its own flag in the agent's config:
#   ract : every action of a state gets its own K replica bits, drawn with p = gamma sum_j P(j|s,a) w_j; the action with the most
#          hits is taken (ties broken at random). No Q, no standard error, no exp. The taken action's bits become the state's bits.
#          The walk restart on a changed read-out action keeps only the integer part of its test (no value gap).
#   rint : the averages are integer counters: hits and draws. The long average is cumulative from its last reset (as the float
#          version, whose rate 1/n with n counting up is the cumulative mean) and halves both counters once n_max is passed; the
#          fast average (tau0) and the half-length one halve at twice their length; occupancy and action counts are integer
#          counters halved the same way. Ratios are formed only where something reads them.
#   rchg : the jump test compares squares (no square root) and reads the log term from a table indexed by n (no log).
#          Decisions are identical to the float test; only what it costs changes.
#   rstop: stop when the read-out action (most counted) of every state the rollouts passed within the last tau0 ticks has not
#          changed for tau0 ticks. No expected loss, no variance, no propagation, no threshold of its own (tau0 as before).
#   rread: the agent acts on the most counted action.
import numpy as np
import s18
from s18 import MaskNet
from s16 import MoveNet
from s9 import NA
import ops23
from ops23 import add, B_IDX, B_P, B_V


def _half(H, C, lim):
    """Integer counters (hits H, draws C): halve both where C reached lim (a right shift in hardware)."""
    h = C >= lim
    if h.any(): H[h] //= 2; C[h] //= 2
    return h


class RNet:
    """Mixin: s18.MaskNet (follow-up 5 network) with the s24 parts. Only the every-state tick (no mask) is used here."""

    def r_init(self):
        c = self.cfg; K = self.K; tau0 = c['tau0']
        if c.get('rint'):
            self.Hm = np.rint(self.m * self.n * K).astype(np.int64); self.Cm = (self.n * K).astype(np.int64)
            self.Hf = np.rint(self.mf * tau0 * K).astype(np.int64); self.Cf = np.full(self.NS, tau0 * K, np.int64)
            hn = np.maximum(self.n / 2, 1.0)
            self.Hs = np.rint(self.ms * hn * K).astype(np.int64); self.Cs = (hn * K).astype(np.int64)
            self.cnt_i = np.rint(self.cnt).astype(np.int64)
            ot = c['occ_tau']; self.occ_i = np.rint(self.occ * ot * K).astype(np.int64)
        self._zz2 = {}
        self.last_visit = np.full(self.NS, -10 ** 9); self.r_ready = True

    def zz2(self, n):
        """(sqrt(2 log(max(n,2) NS)) + z)^2 from a table indexed by the integer n."""
        out = np.empty(len(n))
        for i, v in enumerate(n.astype(np.int64)):
            if v not in self._zz2: self._zz2[v] = (np.sqrt(2 * np.log(max(v, 2) * self.NS)) + self.cfg['z']) ** 2
            out[i] = self._zz2[v]
        return out

    def decided(self):
        """A state's read-out is decided when the count margin of the most counted action over the second exceeds the spread of
        that difference (squared test, var ~ c1 + c2, with the same z term from the table as the jump test). No new threshold."""
        cs = np.sort(self.cnt, -1); c1, c2 = cs[:, -1], cs[:, -2]
        return (c1 - c2) ** 2 > self.zz2(self.n) * (c1 + c2)

    def step_mask(self, mask):
        if not getattr(self, 'r_ready', False): self.r_init()
        c = self.cfg
        if c.get('track'):   # the s17 tracking of MoveNet.step, needed only by the ELed stopping rule (ablations without rstop)
            if not hasattr(self, 'Wm'): self.track_reset()
            n = self.n.copy(); tau0 = c['tau0']; s2 = self.m * (1 - self.m) / self.K
            a = 1.0 / n; b = 1.0 / np.maximum(n / 2, 1.0); f = 1.0 / tau0
            self.Wm = (1 - a) ** 2 * self.Wm + a * a * s2; self.Ws = (1 - b) ** 2 * self.Ws + b * b * s2
            self.Cms = (1 - a) * (1 - b) * self.Cms + a * b * s2; self.Wf = (1 - f) ** 2 * self.Wf + f * f * s2
            self.Gm = (1 - a) * (self.Gm + 1); self.Gs = (1 - b) * (self.Gs + 1); self.Gf = (1 - f) * (self.Gf + 1)
            self._rstep()
            if self.xprev is not None:
                self.vx += ((self.x - self.m) ** 2 - self.vx) * a; self.dx += ((self.x - self.xprev) ** 2 - self.dx) * a
            self.xprev = self.x.copy()
            J = self.n == float(tau0)
            self.Wm[J] = self.Wf[J]; self.Ws[J] = self.Wf[J]; self.Cms[J] = self.Wf[J]; self.Gm[J] = self.Gf[J]; self.Gs[J] = self.Gf[J]
        else:
            self._rstep()

    def _rstep(self):
        c = self.cfg; idx, pr, g, rng, K, NS = self.idx, self.pr, self.g, self.rng, self.K, self.NS
        ar = np.arange(NS); gamma = c['gamma']; tau0 = c['tau0']; m, n = self.m, self.n
        wf = self.w.astype(np.float32)
        if c.get('ract'):
            A = pr.shape[1]; draws = np.zeros((K, NS, A), bool); P = np.zeros((K, NS, A), np.float32)
            # rsel (s24 fix 3): a state whose read-out is decided (count margin above its spread) draws only that action
            und = ~self.decided() if c.get('rsel') else np.ones(NS, bool)
            dec0 = self.cnt.argmax(-1)
            for a_ in range(A):
                rows = und | (dec0 == a_)
                if not rows.any(): continue
                ri = np.nonzero(rows)[0]
                P[:, ri, a_] = gamma * np.einsum('sj,ksj->ks', self.pr32[ri, a_], wf[:, idx[ri, a_]])
                draws[:, ri, a_] = rng.random((K, len(ri))) < P[:, ri, a_]
            hits = draws.sum(0).astype(float); hits[~und] = 0; hits[~und, dec0[~und]] = 1
            a = (hits + rng.random((NS, A)) * 0.5).argmax(-1)   # most hits; the uniform part only breaks ties
            if c.get('rdbl'):   # fix 1 (double estimator): the value bits are a fresh draw of the chosen action, not the draw that won
                self.w = rng.random((K, NS)) < P[:, ar, a]
            else:
                self.w = draws[:, ar, a]
            self.w[:, g] = True; se_b = None; self._und = und
        else:
            Q = (pr * m[idx]).sum(-1)
            se = np.sqrt((Q * (1 - Q) + 1.0 / (K * n[:, None])) / (K * n[:, None])).mean(-1, keepdims=True); se_b = se[:, 0]
            T = c['c'] * se; z = (Q - Q.max(-1, keepdims=True)) / T; p_a = np.exp(z); p_a /= p_a.sum(-1, keepdims=True)
            u = rng.random((NS, 1)); a = np.minimum((u > p_a.cumsum(-1)).sum(-1), NA - 1)
            ii = idx[ar, a]; pp = self.pr32[ar, a]
            p = gamma * np.einsum('sj,ksj->ks', pp, wf[:, ii])
            self.w = rng.random((K, NS)) < p; self.w[:, g] = True
        self._last_a = a
        h = self.w.sum(0); x = h / K; self.x = x
        if c.get('rint'):
            self.Hm += h; self.Cm += K; self.Hf += h; self.Cf += K; self.Hs += h; self.Cs += K
            _half(self.Hf, self.Cf, 2 * tau0 * K); _half(self.Hs, self.Cs, np.maximum(n, 2).astype(np.int64) * K)
            _half(self.Hm, self.Cm, 2 * c['n_max'] * K)
            for H_, C_ in ((self.Hm, self.Cm), (self.Hf, self.Cf), (self.Hs, self.Cs)): H_[g] = C_[g]
            m[:] = self.Hm / self.Cm; self.mf = self.Hf / self.Cf; self.ms = self.Hs / self.Cs
        else:
            m += (x - m) / n; self.mf += (x - self.mf) / tau0; m[g] = 1; self.mf[g] = 1
            self.ms += (x - self.ms) / np.maximum(n / 2, 1.0); self.ms[g] = 1
        var_f = (self.mf * (1 - self.mf) + 1.0 / (K * tau0)) / (K * tau0)
        if c.get('rchg'): jump = (self.mf - m) ** 2 > self.zz2(n) * var_f
        else: jump = np.abs(self.mf - m) > (np.sqrt(2 * np.log(np.maximum(n, 2.0) * NS)) + c['z']) * np.sqrt(var_f)
        self.n = n = np.where(jump, float(tau0), np.minimum(n + 1, c['n_max']))
        if c.get('rint'):
            self.Hm[jump] = self.Hf[jump]; self.Cm[jump] = self.Cf[jump]; self.Hs[jump] = self.Hf[jump]; self.Cs[jump] = self.Cf[jump]
            m[:] = self.Hm / self.Cm; self.ms = self.Hs / self.Cs
        else:
            m[jump] = self.mf[jump]; self.ms[jump] = self.mf[jump]
        W = np.minimum(n, c['W'])
        if c.get('rint'):
            self.cnt_i[ar, a] += 1; tot = self.cnt_i.sum(-1); hv = tot >= 2 * W
            self.cnt_i[hv] //= 2; self.cnt = self.cnt_i.astype(float)
        else:
            self.cnt *= (1 - 1.0 / W[:, None]); self.cnt[ar, a] += 1
        self.t += 1; t = self.t
        walk = self.walk; aw = a[walk]; u2 = rng.random(K)
        j = np.minimum((u2[:, None] > self.cdf[walk, aw]).sum(-1), self.cdf.shape[-1] - 1)
        walk = idx[walk, aw, j]
        endt = g[walk] | (rng.random(K) > gamma)
        self.trips += int(endt.sum()); self.succ += int(g[walk].sum())
        walk = np.where(endt, self.s0, walk)
        vis = np.bincount(walk, minlength=NS); self.last_visit[vis > 0] = t
        if c.get('rint'):
            self.occ_i += vis; ot = c['occ_tau']
            if self.occ_i.sum() >= 2 * ot * K: self.occ_i //= 2
            self.occ = self.occ_i / max(self.occ_i.sum(), 1)
        else:
            self.occ += (vis / K - self.occ) / min(t + 1, c['occ_tau'])
        dec = self.cnt.argmax(-1)
        if self.dec_prev is not None and t > 1:
            ch = (dec != self.dec_prev) & ~g
            if c.get('ract'): meaningful = ch & (self.occ >= c['occ_frac'] * self.occ.max())
            else:
                Qn = (pr * m[idx]).sum(-1); gain = Qn[ar, dec] - Qn[ar, self.dec_prev]
                meaningful = ch & (np.abs(gain) > se_b) & (self.occ >= c['occ_frac'] * self.occ.max())
            if meaningful.any(): self.last = t; self.trips = 0; self.succ = 0; walk[:] = self.s0
        self.walk = walk; self.dec_prev = dec


def think_r(net, st, cfg, D, B, C, flagged):
    """rstop: run ticks until the most counted action of every state the rollouts passed within tau0 ticks has stayed the same
    for tau0 ticks, or D ticks."""
    tau0 = cfg['tau0']; g = net.g; ng = ~g
    if len(flagged):
        net.n[flagged] = float(tau0)
        if cfg.get('rint'):   # the reset of the averaging length: the long counters restart from the fast ones
            f = np.asarray(flagged); net.Hm[f] = net.Hf[f]; net.Cm[f] = net.Cf[f]
    used = 0; calm = 0; prev = None
    while True:
        net.step(); used += 1; st['T'] += 1
        dec = net.cnt.argmax(-1); recent = (net.t - net.last_visit) < tau0
        if cfg.get('rtie'): recent = recent & net.decided()   # fix 2: a state whose two best counts are within their spread is 'either'
        if prev is not None:
            calm = 0 if ((dec != prev) & recent & ng).any() else calm + 1
        prev = dec
        done = calm >= tau0
        if done or used >= D:
            st['last'] = dict(look=recent & ng, settled=np.ones(net.NS, bool), by_rule=bool(done))
            return dict(ticks=used, deadline=not done, flips=0, missed=0.0)


def r_tick(acc, net, nz, K):
    """Operations of one every-state tick of RNet, by part. MACs and bit decisions are also tagged pb_mac / pb_flip (the
    native p-bit part), integer arithmetic tagged iadd / imul; both are included in add / mul / cmp / rng as in ops23."""
    c = net.cfg; NS, A = nz.sa.shape; ng = int((~net.g).sum())
    if c.get('ract'):
        und = getattr(net, '_und', None)
        if c.get('rsel') and und is not None:   # undecided states: every action; decided: the read-out action only
            dec0 = net.cnt.argmax(-1); k = int(nz.s[und].sum() + nz.sa[np.arange(NS), dec0][~und].sum())
            add(acc, mul=6 * NS, add=3 * NS, cmp=NS * A); acc['imul'] += 6 * NS; acc['iadd'] += 3 * NS   # decided test (sorted counts, squared)
        else:
            k = nz.all   # every action's replica field
        if c.get('rdbl'): add(acc, rng=K * ng, cmp=K * ng); acc['pb_flip'] += K * ng   # fresh draw of the chosen action
        add(acc, mul=K * k, add=K * k, rd=k * (B_IDX + 4) + K * k / 8); acc['pb_mac'] += K * k
        add(acc, rng=K * NS * A, cmp=K * ng * A); acc['pb_flip'] += K * ng * A
        add(acc, add=K * ng * A, cmp=ng * A, rng=ng * A, wr=K * ng / 8); acc['iadd'] += K * ng * A   # hit counts, most hits
    else:
        add(acc, mul=nz.all + 4 * NS * A, add=nz.all + 3 * NS * A, nl=3 * NS * A, cmp=2 * NS * A, rd=nz.all * (B_IDX + B_P + B_V))
        add(acc, rng=NS, cmp=NS * A)
        kf = int(nz.sa[np.arange(NS), net._last_a].sum())
        add(acc, mul=K * kf, add=K * kf, rd=kf * (B_IDX + 4) + K * kf / 8); acc['pb_mac'] += K * kf
        add(acc, rng=K * NS, cmp=K * ng, wr=K * ng / 8); acc['pb_flip'] += K * ng
    add(acc, add=K * ng); acc['iadd'] += K * ng   # hit count of the state's own bits
    if c.get('rint'):
        add(acc, add=6 * ng + 2 * ng, cmp=3 * ng, wr=6 * 4 * ng); acc['iadd'] += 8 * ng   # three counter pairs, halving tests
    else:
        add(acc, mul=6 * ng, add=9 * ng, wr=3 * B_V * ng)
    if c.get('rchg'):
        add(acc, mul=6 * ng, add=5 * ng, cmp=ng, rd=4 * ng); acc['imul'] += 6 * ng; acc['iadd'] += 5 * ng   # cross-multiplied, squared, table
    else:
        add(acc, mul=6 * ng, add=5 * ng, nl=4 * ng, cmp=ng)
    if c.get('rint'):
        add(acc, add=ng + 1, cmp=2 * ng, wr=4 * ng); acc['iadd'] += ng + 1   # action counts and their halving
    else:
        add(acc, mul=A * ng, add=ng, wr=B_V * A * ng)
    kw = int(np.mean(nz.sa[net.walk].max(-1)))
    add(acc, rng=2 * K, cmp=K * kw + 2 * K, add=K)                         # rollouts
    if c.get('rint'): add(acc, add=K + 1, cmp=1); acc['iadd'] += K + 1     # visit counts
    else: add(acc, add=NS + K, mul=NS)
    add(acc, cmp=NS * A)                                                   # read-out action (most counted)
    if not c.get('ract'): add(acc, mul=nz.all, add=nz.all, cmp=NS, rd=nz.all * (B_IDX + B_P + B_V))   # value gap of a changed action
    if c.get('track'): add(acc, mul=24 * ng, add=14 * ng, nl=ng, wr=10 * B_V * ng)


def r_stop(acc, NS, A, tie=False):
    """One tick of rstop: compare the read-out action with the last one and test 'passed within tau0' for every state."""
    add(acc, cmp=3 * NS + 1, add=1); acc['iadd'] += 1
    if tie: add(acc, mul=3 * NS, add=3 * NS, cmp=NS * A + NS); acc['imul'] += 3 * NS; acc['iadd'] += 3 * NS


# ---- energy model (assumed, not measured): picojoules per operation, 45 nm, Horowitz ISSCC 2014 ----
E45 = dict(f32_add=0.9, f32_mul=3.7, i32_add=0.1, i32_mul=3.1, i16_add=0.05, i16_mul=1.55, sram_byte=5.0 / 4)   # 8 KB SRAM: 5 pJ / 32 bit


def energy(ops, e_b, level, int_bits=32):
    """Energy (pJ) of an operation count under the assumed model, with e_b the energy of one native p-bit operation (a MAC step
    of a replica field or one bit decision). level 1: the native part at e_b, everything else free (device only); level 2: plus
    arithmetic, comparisons and random numbers outside it; level 3: plus memory traffic (bytes)."""
    pb = ops.get('pb_mac', 0) + ops.get('pb_flip', 0); E = e_b * pb
    if level >= 2:
        im, ia = ops.get('imul', 0), ops.get('iadd', 0); fm = max(ops['mul'] - ops.get('pb_mac', 0) - im, 0)
        fa = max(ops['add'] - ops.get('pb_mac', 0) - ia, 0)
        mi, ai = (E45['i16_mul'], E45['i16_add']) if int_bits == 16 else (E45['i32_mul'], E45['i32_add'])
        rest_cmp = max(ops['cmp'] - ops.get('pb_flip', 0), 0); rest_rng = max(ops['rng'] - ops.get('pb_flip', 0), 0)
        E += fm * E45['f32_mul'] + fa * E45['f32_add'] + im * mi + ia * ai + rest_cmp * E45['i32_add'] + rest_rng * 10 * E45['i32_add'] \
             + ops['nl'] * 20 * E45['f32_add'] + ops.get('heap', 0) * E45['i32_add']
    if level >= 3: E += (ops['rd'] + ops['wr']) * E45['sram_byte']
    return E
