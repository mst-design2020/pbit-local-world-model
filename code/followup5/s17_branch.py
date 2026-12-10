"""s17 step 0b (12-10, plan v4): on the real network, (1) does the tracked noise sqrt(W) match the spread across copies that
differ only in their random numbers (x is time-correlated through the neighbours), and (2) at the moment the present rule
(eps=0.3) stops, is the network still moving the same way in every copy (slow movement) or only spreading (noise)?
Snapshot = the pre-start warm-up network at the moment its rule fired (same as s16). From it, NB copies with new random
streams run on with no stopping rule; tracking restarts at zero in each copy (spread is measured from the snapshot).
Run: python s17_branch.py --rooms 1,2,3 --nq 2 --out DIR   (16x16)
"""
import sys, os, json, copy, argparse, numpy as np
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), d) for d in ('.', '../followup4', '../followup3')]
import s9, s11, s16
from s9 import WindRoom, softmax

ap = argparse.ArgumentParser(); ap.add_argument('--rooms', default='1,2,3'); ap.add_argument('--nq', type=int, default=2)
ap.add_argument('--nb', type=int, default=16); ap.add_argument('--out', default='/tmp/s17b'); a = ap.parse_args()
cfg = dict(s16.CFG); cfg.update(s11.SIZE[16]); cfg['gamma'] = 1 - 1 / (2 * cfg['n']); cfg['K'] = int(cfg['n'] * cfg['Kper']); cfg['track'] = True
net_nn = s9.train_nn(cfg, np.random.default_rng(0)); Lv = len(cfg['levels'])
P_model = softmax(net_nn.logits(np.eye(Lv))); P_model[P_model < cfg['p_floor']] = 0; P_model /= P_model.sum(-1, keepdims=True)
CHK = [int(x) * cfg['n'] for x in os.environ.get('CHK', '1,4,16,64').split(',')]
os.makedirs(a.out, exist_ok=True); rows = []
for r in [int(x) for x in a.rooms.split(',')]:
    room = WindRoom(r, cfg); P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
    width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max())); tab = s16.Tables(room, width)
    for qi, (s0, g, L) in enumerate(s16.problems(room, cfg, a.nq, np.random.default_rng(r + 7)), 1):
        idx, pr = tab.build(room.obs, s16.Belief(room, cfg, P_model).Pcell())
        net, st, info = s16.warmup(idx, pr, g, cfg, [16, r, qi, 0, 3], s0)
        lag0 = net.resid(); fac = net.Gm / np.maximum(net.Gm - net.Gs, 1e-12); slag = fac * (net.ms - net.m)   # signed trend lag
        m0 = net.m.copy(); ng = ~g; infl0 = net.infl()
        br = []
        for b in range(a.nb):
            c = copy.deepcopy(net); c.rng = np.random.default_rng([16, r, qi, 77, b]); c.track_reset(zero=True); br.append(c)
        t = 0; res = dict(r=r, q=qi, warm=info['ticks'], by_rule=not info['deadline'], chk={})
        for T in CHK:
            while t < T:
                for c in br: c.step()
                t += 1
            M = np.stack([c.m for c in br]); D = np.stack([c.ms - c.m for c in br])
            sd_m = M.std(0, ddof=1); sd_d = D.std(0, ddof=1)
            pm = np.sqrt(np.mean([c.Wm for c in br], 0)); pd = np.sqrt(np.maximum(np.mean([c.Wm + c.Ws - 2 * c.Cms for c in br], 0), 0))
            move = M.mean(0) - m0                      # common movement of all copies since the snapshot
            sel = ng & (m0 > 0.02) & (m0 < 0.98)
            res['chk'][T] = dict(
                ratio_sd_m=float(np.median(sd_m[sel] / np.maximum(pm[sel], 1e-12))),
                ratio_sd_d=float(np.median(sd_d[sel] / np.maximum(pd[sel], 1e-12))),
                move_over_spread=float(np.median(np.abs(move[sel]) / np.maximum(sd_m[sel] / np.sqrt(a.nb), 1e-12))),
                frac_move_sig=float(np.mean(np.abs(move[sel]) > 3 * sd_m[sel] / np.sqrt(a.nb))),
                rel_move=float(np.median(np.abs(move[sel]) / m0[sel])),
                corr_lag_move=float(np.corrcoef(slag[sel], move[sel])[0, 1]) if sel.sum() > 2 else None,
                lag_pred_over_move=float(np.median(np.abs(slag[sel]) / np.maximum(np.abs(move[sel]), 1e-12))),
                settled_v4=float(np.mean((lag0 <= 0.05 * m0)[sel])), nsel=int(sel.sum()),
                est_infl=float(np.median(np.sqrt(infl0[sel]))))
        rows.append(res); print(json.dumps(res), flush=True)
json.dump(rows, open(os.path.join(a.out, 'branch.json'), 'w'), indent=1)
