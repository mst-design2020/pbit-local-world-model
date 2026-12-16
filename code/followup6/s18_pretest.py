# s18 pre-test G (PLAN_S18 2): does a state-dependent update rate shift what the network's averages converge to?
# Fixed table (the agent's initial model of a room), network from scratch, no world steps. At equal numbers of state
# updates, compare the averages m with the exact values V of value iteration on the same table (mean |m - V| over the
# non-goal states, and the need-free max). G0 all states every tick, G1 uniform u = B, G2 fixed random rates with mean B,
# G3 rates from r x occ (the s18 rule, u_min = B/2).
import sys, os, json, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import s18
from s18 import MaskNet, rates, Tables, Belief, WindRoom
from s10 import vi_disc
from s9 import goal_set, bfs

def run(size, room_id, B, seeds, checkpoints, which=('G0', 'G1', 'G2', 'G3')):
    cfg, P_model = s18.setup(size); room = WindRoom(room_id, cfg)
    P_true = np.stack([room.drift_prob(sg) for sg in cfg['levels']])
    width = int(max((P_model > 0).sum(-1).max(), (P_true > 1e-15).sum(-1).max())); tab = Tables(room, width)
    idx, pr = tab.build(room.obs, Belief(room, cfg, P_model).Pcell())
    out = []
    for sd in seeds:
        rng = np.random.default_rng([room_id, sd, 77])
        g = goal_set(room, room.cells[rng.integers(room.NS)]); s0 = int(rng.integers(room.NS))
        while g[s0]: s0 = int(rng.integers(room.NS))
        V = vi_disc(idx, pr, g, cfg['gamma'])[0]; ng = ~g; N = int(ng.sum())
        wf = rng.random(room.NS) ** 3
        u_fixed = rates(wf, B, 0.0, ng)        # heterogeneous fixed rates, mean B, no floor
        u_fixed_f = rates(wf, B, B / 2, ng)    # the same with the floor u_min = B/2
        for name in which:
            net = MaskNet(idx, pr, g, cfg, np.random.default_rng([room_id, sd, 5]), s0); rm = np.random.default_rng([room_id, sd, 6]); net.track_reset()
            upd = 0; ci = 0; rec = {}
            while ci < len(checkpoints):
                if name == 'G0': mask = None
                elif name == 'G1': mask = rm.random(room.NS) < B
                elif name == 'G2': mask = rm.random(room.NS) < u_fixed
                elif name == 'G2f': mask = rm.random(room.NS) < u_fixed_f
                else: mask = rm.random(room.NS) < rates(net.resid() * net.occ, B, B / 2, ng)
                if mask is not None: mask[g] = True
                net.step_mask(mask); upd += N if mask is None else int((mask & ng).sum())
                while ci < len(checkpoints) and upd >= checkpoints[ci] * N:
                    e = np.abs(net.m - V)[ng]; rec[checkpoints[ci]] = (float(e.mean()), float(e.max())); ci += 1
            out.append(dict(seed=sd, G=name, err={str(k): v for k, v in rec.items()}))
            print(json.dumps(out[-1]), flush=True)
    return out

if __name__ == '__main__':
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    # usage: s18_pretest.py OUT.json SEED G   (one seed and one schedule per process, so they can run side by side)
    res = run(16, 1, 0.25, [int(sys.argv[2])], [128, 512, 2048, 8192], [sys.argv[3]])
    json.dump(res, open(sys.argv[1], 'w'))
