"""P4a part C (plan v4.4 sections 4-8): energy per observation by Monte Carlo over the frozen ranges
(results/phys/p4a_ranges.json, commit f35d068), using the counts from p4a_count.py and the A2b sizing
from p4a_a2.py.  10,000 log-uniform draws, seed 20261231.  -> results/phys/p4a_energy.json
Counts are averaged over landscapes 61-84 (per observation); a per-landscape spread is also reported."""
import json, numpy as np

R = json.load(open('results/phys/p4a_ranges.json'))
C = json.load(open('results/phys/p4a_counts.json'))
A2 = json.load(open('results/phys/p4a_a2.json'))
ND = 10000
rng = np.random.default_rng(20261231)
TH = R['device_groups']['thermal_sMTJ (primary)']
AC = R['device_groups']['actuated_sMTJ (secondary, can only make the verdict less favourable to the p-bit side)']
N, Mf, M, NE = 64, 16, 32, 31


def lu(e, n=ND):
    lo, hi = float(e['low']), float(e['high'])
    return np.full(n, lo) if lo == hi else np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def counts(rows):
    g = lambda k: np.mean([r[k] for r in rows])
    pm = np.concatenate([r['pulse_max_att_all'] for r in rows]); fr = np.concatenate([r['free_att_per_chain_all'] for r in rows])
    return dict(A_mf=g('att_free_members'), A_mp=g('att_pulse_members'), A_fw=g('att_fwd'),
                free_per_chain=float(fr.mean()), pulse_max_per_chain=float(pm.mean()),
                gap_attempts=float(fr.mean()), pm_all=pm, fr_all=fr)


def draws():
    d = {}
    d['ta'] = lu(TH['attempt_time']); d['dead'] = rng.uniform(TH['readout_dead_fraction']['low'], TH['readout_dead_fraction']['high'], ND)
    d['I'] = lu(TH['bias_current']); d['V'] = lu(TH['V_supply']); d['Pcomp'] = lu(TH['P_comparator_static'])
    d['Eread'] = lu(TH['E_read']); d['Pdac'] = lu(R['P_DAC_static'])
    d['settle'] = lu(R['settling_per_bias_write']); d['Ewrite'] = lu(R['E_bias_write'])
    d['ebit'] = lu(R['interconnect_E_per_bit']); d['eop'] = lu(R['ASIC_op_energy_7nm']); d['emem'] = lu(R['ASIC_mem_access_7nm'])
    d['expops'] = lu(R['ASIC_exp_cost_ops']); d['gate_leak'] = lu(R['power_gated_leakage_fraction'])
    co = R['chip_overhead']
    d['ov_frac'] = lu(co['sMTJ_chip']['fraction_of_dynamic']); d['ov_static'] = lu(co['sMTJ_chip']['static_W'])
    d['ov_frac_asic_spec'] = lu(co['ASIC_filter']['fraction_of_dynamic']); d['ov_static_asic_spec'] = lu(co['ASIC_filter']['static_W'])
    d['ecpu'] = lu(R['CPU']['E_per_op_system'])
    F = R['conventional_FPGA_filter']; d['Pfpga'] = lu(F['P_device_W']); d['fclk'] = lu(F['clock_Hz']); d['fpar'] = lu(F['ops_per_cycle'])
    d['erng_bit'] = lu(R['digital_RNG_E_per_bit_7nm'])
    d['e_fpga_pbit'] = lu(R['FPGA_pbit']['E_per_update'])
    d['ac_E'] = lu(AC['E_per_attempt']); d['ac_read'] = lu(AC['E_read']); d['ac_Pstat'] = lu(AC['P_static_per_device'])
    return d


def shared_digital_ops(d):
    """Likelihood (256 exps + 256 adds), normalisation (63), smoothing (32): charged to both sides."""
    ops = 256 * d['expops'] + 256 + 63 + 32
    return ops


def smtj(d, c, ta=None, I=None, flags=()):
    ta = d['ta'] if ta is None else ta; I = d['I'] if I is None else I
    f_eff_t = ta / (1 - d['dead'])                       # chip time per attempt
    Pcell = I * d['V'] + d['Pcomp']; Pedge = Pcell + d['Pdac']
    Pch = 32 * Pcell + 31 * Pedge
    att = c['A_mf'] + c['A_mp'] + c['A_fw']
    if 'single_flip' in flags: att = att * 2
    nset = N * 2 + N * Mf
    # critical path per observation (sequential): program pulse biases (settle) -> slowest member's pulse ->
    # restore free biases (settle) -> latch + forward-sample initialisation (settle) -> free run and forward
    # samples in parallel over the gap -> readout (one attempt time).  Mean over observations (energy).
    t_crit = 3 * d['settle'] + (c['pulse_max_per_chain'] + c['free_per_chain'] + 1) * f_eff_t
    E_static = Pch * att * f_eff_t + Pch * nset * d['settle']
    if 'no_gating' in flags:
        E_static = Pch * (N + N * Mf) * t_crit
    else:   # forward samples gated during members' pulse: leakage
        E_static = E_static + d['gate_leak'] * Pch * N * Mf * c['pulse_max_per_chain'] * f_eff_t
    if 'xor4' in flags:
        E_static = E_static * 4
    E_read = 2 * att * (d['Eread'] if 'xor4' not in flags else 9.8e-15)
    E_write = N * 2 * NE * d['Ewrite']
    E_fan = (N * Mf + N) * (5 * d['ebit'] + d['eop'])
    E_cnt = N * Mf * (d['eop'] + d['emem'])
    E_shared = shared_digital_ops(d) * d['eop']
    dyn = E_read + E_write + E_fan + E_cnt + E_shared
    frac, stat = d['ov_frac'], d['ov_static']
    E = E_static + dyn * (1 + frac) + stat * t_crit
    return E, t_crit, dict(static=E_static, read=E_read, write=E_write, fan=E_fan, cnt=E_cnt, shared=E_shared, overhead=dyn * frac + stat * t_crit)


def exact_ops(c):
    """Exact filter, eigenbasis: 32 exps, two 32x32 mat-vec (a MAC = 2 ops), scalings, likelihood, normalise."""
    mac = 2 * 2 * 1024; other = 64 + 32 + 64
    mem = 2 * 1024 + 64
    return mac + other, 32, mem


def unif_ops(c):
    s = c['gap_attempts']; steps = np.ceil(s + 4 * np.sqrt(s) + 1)
    return steps * (2 * 96 + 64), 0, steps * 96


def a2_ops(c, Np):
    per = c['free_per_chain']                      # uniformization attempts per particle over the gap
    ops = Np * per * 3 + Np * 2 + Np * np.log2(Np) + Np  # attempts, weights, resampling search, histogram
    rngs = Np * per + Np                            # random numbers (16 bits each)
    mem = Np * per + Np * 2
    return ops, rngs, mem


def conv_costs(d, c, frac, stat):
    out = {}
    sh = shared_digital_ops(d)
    for name, (ops, exps_or_rng, mem) in (('exact_eig', exact_ops(c)), ('exact_unif', unif_ops(c)), ('A2b', a2_ops(c, A2['smallest_qualifying_N']))):
        if name == 'A2b':
            rng_bits = exps_or_rng * 16; tot_ops = ops + sh
            dyn = tot_ops * d['eop'] + mem * d['emem'] + rng_bits * d['erng_bit']
        else:
            tot_ops = ops + exps_or_rng * d['expops'] + sh
            dyn = tot_ops * d['eop'] + mem * d['emem']
        t_asic = tot_ops / 1e8                      # 1 op per cycle at 100 MHz (assumed, conservative for ASIC)
        out[name + '_ASIC'] = dyn * (1 + frac) + stat * t_asic
        out[name + '_CPU'] = tot_ops * d['ecpu'] + (exps_or_rng * 16 * 1e-12 if name == 'A2b' else 0)
        out[name + '_FPGA'] = d['Pfpga'] * tot_ops / (d['fclk'] * d['fpar'])
    return out


def summarize(x):
    return dict(median=float(np.median(x)), p05=float(np.quantile(x, 0.05)), p95=float(np.quantile(x, 0.95)))


if __name__ == '__main__':
    c = counts(C); d = draws()
    Es, tcrit, parts = smtj(d, c)
    conv = conv_costs(d, c, d['ov_frac'], d['ov_static'])          # primary: shared overhead draw
    best = np.minimum.reduce([conv[k] for k in conv])
    RE = Es / best
    res = dict(R_E_primary=summarize(RE), E_sMTJ=summarize(Es), E_best_conv=summarize(best),
               best_conv_name_share={k: float(np.mean(conv[k] == best)) for k in conv},
               conv={k: summarize(v) for k, v in conv.items()},
               sMTJ_parts_median={k: float(np.median(v)) for k, v in parts.items()},
               t_crit_s=summarize(tcrit))
    # feasibility gate (plan section 8): device independent ratio from the counts
    ratio0 = c['pm_all'] / c['fr_all']
    ft = d['ta'] / (1 - d['dead'])
    rd = np.array([np.median((c['pm_all'] * ft[i] + 2 * d['settle'][i]) / (c['fr_all'] * ft[i])) for i in range(0, ND, 50)])
    res['gate'] = dict(ratio_device_independent_pooled_median=float(np.median(ratio0)),
                       frac_obs_failing_pooled=float(np.mean(ratio0 > 0.1)),
                       ratio_with_settling_median_over_draws=summarize(rd), bound=0.1,
                       note='the ratio depends on the device only through settling')
    res['mean_chip_time_per_obs_s_used_for_energy'] = summarize(tcrit)
    # plan section 6 asks same-device numbers (attempt time, bias power, driver power) to be drawn jointly; the
    # frozen ranges give no correlation, so the primary draws are independent (departure). Sensitivity: one shared
    # quantile for attempt time, bias current and comparator power, in both directions.
    jt = {}
    for name, sign in (('same_direction', 1), ('opposite_direction', -1)):
        dj = dict(d); u = rng.uniform(0, 1, ND)
        def q(e, uu):
            lo, hi = float(e['low']), float(e['high']); return np.exp(np.log(lo) + uu * (np.log(hi) - np.log(lo)))
        dj['ta'] = q(TH['attempt_time'], u); dj['I'] = q(TH['bias_current'], u if sign > 0 else 1 - u)
        dj['Pcomp'] = q(TH['P_comparator_static'], u if sign > 0 else 1 - u)
        Ej, _, _ = smtj(dj, c); jt[name] = summarize(Ej / best)
    res['joint_device_draws_R_E'] = jt
    del res['t_crit_s']
    # break-even: chain power at which R_E = 1 (scale static part)
    Pcell = d['I'] * d['V'] + d['Pcomp']; Pch = 32 * Pcell + 31 * (Pcell + d['Pdac'])
    scale = (best - (Es - parts['static'])) / parts['static']
    res['breakeven_static_scale'] = summarize(scale)
    res['breakeven_static_scale_frac_negative'] = float(np.mean(scale < 0))
    res['breakeven_P_chain_W'] = summarize(Pch * scale)
    att_tot = c['A_mf'] + c['A_mp'] + c['A_fw']
    res['breakeven_e_per_attempt_J_ceiling_all_other_costs_zero'] = summarize(best / att_tot)
    res['attempts_total_per_obs'] = float(att_tot)
    # secondaries
    sec = {}
    for nm, kw in (('no_power_gating', dict(flags=('no_gating',))), ('single_flip_pessimistic', dict(flags=('single_flip',))),
                   ('xor4_whitening', dict(flags=('xor4',))), ('attempt_1ns_speculative', dict(ta=np.full(ND, 1e-9))),
                   ('device_2017_604us', dict(ta=np.full(ND, 6.04e-4))), ('low_current_0p1_1uA', dict(I=lu(TH['bias_current_low_sensitivity'])))):
        e, _, _ = smtj(d, c, **kw); sec[nm] = summarize(e / best)
    conv_spec = conv_costs(d, c, d['ov_frac_asic_spec'], d['ov_static_asic_spec'])
    best_spec = np.minimum.reduce([conv_spec[k] for k in conv_spec]); sec['asic_overhead_architecture_specific'] = summarize(Es / best_spec)
    # actuated sMTJ
    att = c['A_mf'] + c['A_mp'] + c['A_fw']; ta_ac = 9.6e-9
    t_ac = 3 * d['settle'] + (c['pulse_max_per_chain'] + c['free_per_chain'] + 1) * ta_ac
    dyn_other = parts['write'] + parts['fan'] + parts['cnt'] + parts['shared']
    Eac = (63 * d['ac_Pstat'] * (att * ta_ac + (N * 2 + N * Mf) * d['settle']) + att * 2 * (d['ac_E'] + d['ac_read'])
           + dyn_other * (1 + d['ov_frac']) + d['ov_static'] * t_ac)
    sec['actuated_sMTJ'] = summarize(Eac / best)
    # FPGA p-bits: whole-platform power x wall time (plan section 4). Aadit et al. 2026: 150-180 W for 50,653
    # p-bits at 50 MHz; scaled to this design's 1,088 x 63 p-bits; one attempt per clock, chains in parallel.
    Pplat = rng.uniform(150, 180, ND) * (1088 * 63) / 50653
    t_fp = (c['pulse_max_per_chain'] + c['free_per_chain'] + 1) / 50e6
    sec['FPGA_pbit_whole_platform_departure'] = summarize(Pplat * t_fp / best)
    sec['FPGA_pbit'] = summarize(att * 2 * d['e_fpga_pbit'] / best)   # frozen rule: E_per_update x 2 updates per attempt
    res['secondary_R_E'] = sec
    # per-landscape spread of the primary median
    pl = []
    for r in C:
        cc = counts([r]); e, _, _ = smtj(d, cc); cv = conv_costs(d, cc, d['ov_frac'], d['ov_static'])
        pl.append(float(np.median(e / np.minimum.reduce([cv[k] for k in cv]))))
    res['R_E_median_per_landscape'] = dict(min=min(pl), median=float(np.median(pl)), max=max(pl))
    med = res['R_E_primary']['median']
    feasible = res['gate']['ratio_device_independent_pooled_median'] <= 0.1
    res['shortest_obs_interval_s_median_obs'] = summarize(3 * d['settle'] + (np.median(c['pm_all'] + c['fr_all']) + 1) * d['ta'] / (1 - d['dead']))
    qmn = float(min(r['qmin'] for r in C)); qmx = float(max(r['qmax'] for r in C)); cal = {}
    for name, Vs, V0, b in [('integrated_Vs0.8', 0.8, 0.4, 3.43 * 1.55 / 0.4), ('integrated_Vs1.8', 1.8, 0.9, 3.43 * 1.55 / 0.9),
                            ('discrete_Singh', 1.8, 1.55, 3.43)]:
        vin = lambda q: V0 + np.arctanh(np.clip(2 * q - 1, -1 + 1e-16, 1 - 1e-16)) / b
        qr = lambda v: (np.tanh(b * (v - V0)) + 1) / 2
        ent = dict(V_IN_at_qmin=float(vin(qmn)), V_IN_at_qmax=float(vin(qmx)),
                   q_reachable_at_rails=[float(qr(0.0)), float(qr(Vs))])
        for bits in (8, 12):
            st = Vs / 2 ** bits   # smallest nonzero q step near the lower rail, relative error at qmin
            ent['q_after_one_step_from_lower_rail_%dbit' % bits] = float(qr(st))
        ent['qmin_within_rails'] = bool(0 <= vin(qmn) <= Vs); cal[name] = ent
    res['calibration'] = dict(qmin=qmn, qmax=qmx, cases=cal,
                              note='q = Q_ij/Lambda; V_IN = V0 + atanh(2q-1)/beta; reported only, not a gate')
    res['departures'] = ['ASIC filter time = ops at 1 op/cycle, 100 MHz (not in the frozen ranges; lengthens its static energy)',
                         'A2b CPU random numbers at 1 pJ/bit (not in the frozen ranges)',
                         'FPGA p-bit whole-platform case (150-180 W uniform, scaled linearly with p-bit count) added beside the frozen per-update rule',
                         'primary device draws independent (plan section 6 asks for joint draws; the frozen ranges give no correlation); joint draws reported as a sensitivity',
                         'descriptive calibration check (V_IN, rails, DAC) added by ranges v6.6; the primary energy assumes the needed probabilities are realised exactly',
                         'dead-time fraction drawn uniform on [0, 0.2] (log-uniform impossible with a zero lower bound)',
                         'forward-sample initialisations charged as interconnect, not E_bias_write; N latch writes carry no settling time (both negligible)',
                         'duty-cycle and hardware-reuse cases not computed (no frozen range); reuse would lengthen the critical path and so raise the peripheral static energy',
                         'counting code had Lambda = smallest exit rate in the first run (bug found in review); corrected and rerun once']
    res['reading'] = ('R_E median > 10: no hardware case in this world; change the world, not P2' if med > 10 else
                      '1 <= R_E <= 10: change the world, not P2' if med >= 1 else
                      ('R_E < 1 and feasible: P2 may proceed' if feasible else 'R_E < 1 but infeasible: no favourable verdict'))
    res['feasible'] = bool(feasible)
    res['counts'] = {k: v for k, v in c.items() if k not in ('pm_all', 'fr_all')}
    json.dump(res, open('results/phys/p4a_energy.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('R_E_primary', 'E_sMTJ', 'E_best_conv', 'best_conv_name_share', 'gate', 'reading', 'secondary_R_E', 'R_E_median_per_landscape', 'sMTJ_parts_median', 'mean_chip_time_per_obs_s_used_for_energy', 'joint_device_draws_R_E', 'breakeven_P_chain_W', 'breakeven_e_per_attempt_J_ceiling_all_other_costs_zero', 'breakeven_static_scale_frac_negative', 'attempts_total_per_obs', 'calibration', 'shortest_obs_interval_s_median_obs')}, indent=1))
