"""s17 (plan v4, 12-10): stopping on the remaining movement of each average, reading the action from the values, and a
bank of unused ticks for flag steps. Same worlds, problems, seeds and measures as s16 (s16.episode with per-agent cfg).
Variants (A on = continue from the previous step; B, C as in s16):
  cur   : s16 rule, eps=0.3, action read from the counts           cur_q : same, action read from the values
  res   : remaining movement (delta=0.05), counts                  res_q : same, values
  res_qb: res_q + bank                                             e01_q : eps=0.1, values
  clock_q_D (A on, values, warm-up of res), vi_model, vi_true.
The pre-start warm-up is run with each agent's own stopping rule (and counted).
Run: python s17stop.py --rooms 4 --nq 12 --qfrom 1 --out DIR
"""
import sys, os, json, time, argparse, numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d) for d in ('.', '../followup4', '../followup3')]
import s9, s11, s16
from s9 import WindRoom, softmax

RULES = dict(cur=dict(stop='eps', eps=0.3, read='cnt'), cur_q=dict(stop='eps', eps=0.3, read='q'),
             res=dict(stop='resid', read='cnt'), res_q=dict(stop='resid', read='q'), res_qb=dict(stop='resid', read='q'),
             e01_q=dict(stop='eps', eps=0.1, read='q'),
             e01fix_q=dict(stop='eps', eps=0.1, read='q', thr_gamma=1 - 1 / 32),   # threshold kept at its 16x16 value
             e003_q=dict(stop='eps', eps=0.03, read='q'),                           # curve test (12-11): eps 0.3 / 0.1 / 0.03
             res_q_d025=dict(stop='resid', read='q', delta=0.025), res_q_d0125=dict(stop='resid', read='q', delta=0.0125))   # delta 5 / 2.5 / 1.25 %
WARM_KEY = dict(cur='eps0.3', cur_q='eps0.3', res='resid', res_q='resid', res_qb='resid', e01_q='eps0.1', e01fix_q='eps0.1fix',
                e003_q='eps0.03', res_q_d025='resid0.025', res_q_d0125='resid0.0125')
WARM_SRC = {'eps0.3': 'cur', 'eps0.1': 'e01_q', 'eps0.1fix': 'e01fix_q', 'resid': 'res', 'eps0.03': 'e003_q',
            'resid0.025': dict(stop='resid', read='cnt', delta=0.025), 'resid0.0125': dict(stop='resid', read='cnt', delta=0.0125)}


def agents(cfg):
    n = cfg['n']; out = []
    for D in (2, 8):
        for B, C in ((1, 1), (0, 0)):
            for k, rc in RULES.items():
                out.append(dict(name=f'{k}_B{B}C{C}_D{D}', type='net', A=1, B=B, C=C, D=D * n, bank=(k == 'res_qb'), cfg=rc, warm=WARM_KEY[k]))
        out.append(dict(name=f'clock_q_{D}', type='clock', A=1, budget=D * n, cfg=dict(stop='resid', read='q'), warm='resid'))
    return out + [dict(name='vi_model', type='vi_model'), dict(name='vi_true', type='vi_true')]


CFG = dict(s16.CFG); CFG.update(track=True, delta=0.05, split_rng=True, s17log=True, kinds=s16.KINDS, reps=2)

if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='1'); ap.add_argument('--size', type=int, default=16)
    ap.add_argument('--nq', type=int, default=2); ap.add_argument('--qfrom', type=int, default=1); ap.add_argument('--reps', type=int, default=2)
    ap.add_argument('--out', default='/tmp/s17'); ap.add_argument('--agents', default=''); ap.add_argument('--kinds', default=''); ap.add_argument('--set', default='')
    a = ap.parse_args(); cfg = dict(CFG); cfg.update(s11.SIZE[a.size]); cfg['reps'] = a.reps
    cfg['max_warm'] = int(cfg['max_warm'] * (cfg['n'] / 16) ** 2)   # size test (12-11): warm-up cap grows with the area (s10: ticks needed grow with the area)
    if a.set: cfg.update(json.loads(a.set))
    cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper'])
    net_nn = s9.train_nn(cfg, np.random.default_rng(0))
    Lv = len(cfg['levels']); P_model = softmax(net_nn.logits(np.eye(Lv))); P_model[P_model < cfg['p_floor']] = 0; P_model /= P_model.sum(-1, keepdims=True)
    AG = agents(cfg)
    if a.agents: AG = [x for x in AG if any(x['name'].startswith(p) for p in a.agents.split(','))]
    kinds = a.kinds.split(',') if a.kinds else cfg['kinds']
    for r in [int(x) for x in a.rooms.split(',')]:
        room = WindRoom(r, cfg); P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
        width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max())); tab = s16.Tables(room, width)
        probs = s16.problems(room, cfg, a.qfrom + a.nq - 1, np.random.default_rng(r + 7))
        for qi, (s0, g, L) in list(enumerate(probs, 1))[a.qfrom - 1:]:
            for rep in range(cfg['reps']):
                warms = {}
                for kind in kinds:
                    for ag in AG:
                        pf = os.path.join(a.out, f'n{a.size}_r{r}', kind, f'q{qi}_rep{rep}_{ag["name"]}.json')
                        if os.path.exists(pf): continue
                        warm = None
                        if ag.get('A'):
                            wk = ag['warm']
                            if wk not in warms:
                                src = WARM_SRC[wk]; wc = dict(cfg, **(RULES[src] if isinstance(src, str) else src))
                                idx0, pr0 = tab.build(room.obs, s16.Belief(room, cfg, P_model).Pcell()); t0 = time.time()
                                warms[wk] = s16.warmup(idx0, pr0, g, wc, [a.size, r, qi, rep, 3], s0)
                                print(json.dumps(dict(r=r, q=qi, rep=rep, warm=wk, ticks=warms[wk][2]['ticks'], deadline=warms[wk][2]['deadline'], sec=round(time.time() - t0, 1))), flush=True)
                            warm = warms[wk]
                        t0 = time.time()
                        seeds = dict(world=[a.size, r, qi, rep, 1, s16.KINDS.index(kind)], net=[a.size, r, qi, rep, 2, s16.KINDS.index(kind)])
                        e = s16.episode(room, g, s0, L, kind, ag, cfg, P_model, tab, seeds, warm); e['sec'] = time.time() - t0; e['L'] = L
                        os.makedirs(os.path.dirname(pf), exist_ok=True); tmp = f'{pf}.{os.getpid()}.tmp'; json.dump(e, open(tmp, 'w')); os.replace(tmp, pf)
                        lg = e['log']; k0 = e['change']['step']
                        print(json.dumps(dict(r=r, q=qi, kind=kind, rep=rep, ag=ag['name'], ok=e['reached'], steps=e['steps'], tt=e['ticks_total'],
                                              err_pre=round(float(np.mean([x['err'] for x in lg[:k0]])) if k0 and lg[:k0] else -1, 5),
                                              dl=round(e['deadline_frac'], 2), sec=round(e['sec'], 1))), flush=True)
