"""PLAN P4b v4.6 sections 5-7: energy over all observations of the counting seeds 101-124, by Monte Carlo over the
frozen ranges (results/phys/p4a_ranges.json, results/phys/p4b_ranges.json v1.0).  10,000 log-uniform draws, seed
20261231.  Needs results/phys/p4b_counts_N{N}.json and p4b_confirm_N{N}.json.  -> results/phys/p4b_energy_N{N}.json

Counts are taken per observation and per filter replicate, then averaged over the 4 replicates and summed over the
observations and the 24 seeds (the plan's "total energy over all observations and seeds 101-124").
Op-count conventions (labelled; the same rule on both sides where the work is shared):
- shared digital step per observation (H and D1/D2): likelihood 4N multiplies (5-value channel table), weight sum N,
  normalisation N, cumulative sum N, systematic search N log2 N compares, hidden marginals 12N accumulations + 12;
  one resampling uniform; memory: weights written and read (2N), states read for likelihood and marginals (2N);
  16-bit fixed point (ASIC_op_energy_7nm, ASIC_mem_access_7nm).
- digital step time on the D1 ASIC architecture (N lanes, 1 GHz): 4 + 12 + 4 log2 N + 2 cycles (likelihood, marginal
  accumulation, reductions/prefix/search as log2 N trees), deterministic.  Snapshot: 1 cycle.
- D1 per attempt: 2 uniforms (4-bit site, 12/16-bit threshold), 7 ops (3 adds for the neighbour sum, dE index,
  threshold lookup, compare, conditional flip); state in the engine register (no SRAM).  Per gap per particle: one
  uniform for the Poisson inversion plus (attempts + 1) CDF compares.  Gather of parent states as H (same network).
- E per term: 17 x 65,536 MACs (2 ops each) in 32-bit fixed point (or float64), rates on the fly (16 flips x 4 ops
  per state) or a stored table (16 SRAM reads per state), whichever is cheaper in the draw; SRAM accesses per state
  per term: 17 reads of v, 1 write of the new v, 1 read + 1 write of the running result; permutation network for the
  7 low-bit classes: 7 x 65,536 words x word bits.  Per observation: likelihood (5 ops) and normalisation (2 ops) and
  renormalisation after propagation (2 ops) and marginals (12 accumulations) per state, 4 SRAM accesses per state.
- CPU: every op and every uniform counted as one op (whole-system energy per op).  FPGA: device power x wall time.
"""
import sys, json, hashlib, numpy as np

N = int(sys.argv[1]) if len(sys.argv) > 1 else 128
RA = json.load(open('results/phys/p4a_ranges.json')); RB = json.load(open('results/phys/p4b_ranges.json'))
CN = json.load(open(f'results/phys/p4b_counts_N{N}.json')); CF = json.load(open(f'results/phys/p4b_confirm_N{N}.json'))
if CF['fallback_required']:
    sys.exit(f'N = {N} not robust on the new seeds: use the N = 256 fallback (plan section 2)')
assert RB['_note'].startswith('P4b numeric ranges, FROZEN v1.0')
SHA = {p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in
       ('results/phys/p4a_ranges.json', 'results/phys/p4b_ranges.json', f'results/phys/p4b_lock_N{N}.json')}
TH = RA['device_groups']['thermal_sMTJ (primary)']
ND = 10000; rng = np.random.default_rng(20261231)
NS = 65536; F_CLK = 1e9
RSTAR = CN['r_star']; RUNG = CF['lock']['d1_rung']; EVAR = CF['E_variant']
D1_OK = CF['D1_eligible']
D1_LOCKED_FAILED_CONF = RUNG is not None and not D1_OK     # plan section 3: larger-R_E rule applies only here


def lu(e, n=ND):
    lo, hi = float(e['low']), float(e['high'])
    return np.full(n, lo) if lo == hi else np.exp(rng.uniform(np.log(lo), np.log(hi), n))


def draws():
    d = {}
    d['tau_c'] = lu(TH['attempt_time']); d['I'] = lu(TH['bias_current']); d['V'] = lu(TH['V_supply'])
    d['Pcomp'] = lu(TH['P_comparator_static']); d['Eread'] = lu(TH['E_read'])
    d['settle_w'] = lu(RA['settling_per_bias_write']); d['Ebw'] = lu(RA['E_bias_write'])
    d['ebit'] = lu(RA['interconnect_E_per_bit']); d['eop'] = lu(RA['ASIC_op_energy_7nm']); d['emem'] = lu(RA['ASIC_mem_access_7nm'])
    d['e_upd'] = lu(RA['digital_ASIC_E_per_pbit_update_7nm'])
    co = RA['chip_overhead']; d['frac'] = lu(co['sMTJ_chip']['fraction_of_dynamic']); d['Pstat'] = lu(co['sMTJ_chip']['static_W'])
    d['frac_asic'] = lu(co['ASIC_filter']['fraction_of_dynamic']); d['Pstat_asic'] = lu(co['ASIC_filter']['static_W'])
    d['ecpu'] = lu(RA['CPU']['E_per_op_system'])
    F = RA['conventional_FPGA_filter']; d['Pfpga'] = lu(F['P_device_W']); d['fclk'] = lu(F['clock_Hz'])
    d['e_fpga_pbit'] = lu(RA['FPGA_pbit']['E_per_update']); d['expops'] = lu(RA['ASIC_exp_cost_ops'])
    d['Pin'] = lu(RB['input_coupling_static']); d['Phold'] = lu(RB['latch']['P_hold_leakage']); d['Elw'] = lu(RB['latch']['E_latch_write'])
    d['leak'] = lu(RB['gating']['leak_frac']); d['Egate'] = lu(RB['gating']['E_gate']); d['Pgc'] = lu(RB['gating']['P_gating_circuit_leakage'])
    d['Eclk'] = lu(RB['E_clock_event']); d['Esmp'] = lu(RB['E_sampler_transition'])
    d['s_pin'] = lu(RB['cell_write']['rule']['s'])
    rf = RB['routing_factor']; d['rf_g'] = lu(rf['gather']); d['rf_p'] = lu(rf['permutation']); d['Estage'] = lu(rf['gather_logic']['E_stage_per_bit'])
    d['eunif'] = lu(RB['digital_uniform_E_per_sample'])
    P = RB['precision_scale_factors']
    for plat in ('ASIC', 'FPGA', 'CPU'):
        for k in ('op_fixed32_vs_fixed16', 'op_float32_vs_fixed16', 'op_float64_vs_fixed16'):
            d[f'{plat}_{k}'] = lu(P[plat][k])
    d['Imeas'] = lu(RB['clock_source_MTJ_bias_power']['sensitivity_measured_current'])
    return d


# ---------------------------------------------------------------- counts (replicate-averaged totals)
def agg_h(key):
    """Totals over all seeds/observations of the H counters (replicate mean): gap, clock, latch, sampler, written, hamming."""
    tot = np.zeros(6); nobs = 0
    for r in CN['rows']:
        a = np.mean(np.array(r[key], float), axis=0)         # (nobs, 6), mean over replicates
        tot += a.sum(0); nobs += a.shape[0]
    return dict(gap=tot[0], clock=tot[1], latch=tot[2], sampler=tot[3], written=tot[4], hamming=tot[5], nobs=nobs)


GAPS = np.concatenate([r['gaps'] for r in CN['rows']]); NOBS = len(GAPS); GAP_SUM = GAPS.sum()
ATT = sum(np.mean(r['d1_attempts'], 0).sum() for r in CN['rows'])            # attempts over all particles
ATT_MAX_OBS = np.concatenate([np.mean(r['d1_attempts_max'], 0) for r in CN['rows']])   # slowest engine per obs
ATT_MAX = ATT_MAX_OBS.sum()
ETERMS_OBS = np.concatenate([np.array(r['E_terms'], float) for r in CN['rows']]); ETERMS = ETERMS_OBS.sum()
KMAX_CDF = (16 * GAPS + 12 * np.sqrt(16 * GAPS) + 20).sum()           # Poisson CDF entries built per observation
LOG2N = np.log2(N)


def shared_digital(d, n=N):
    ops = 4 * n + n + n + n + n * np.log2(n) + 12 * n + 12
    mem = 4 * n
    return ops * d['eop'] + mem * d['emem'] + d['eunif'], ops + 1, mem


def t_digital(n=N):
    return (4 + 12 + 4 * np.log2(n) + 2) / F_CLK


def gather(d, n=N):
    # routing_factor.gather wire term + gather_logic explicit all-nodes count (p4b_ranges.json v1.0 rule)
    wire = d['ebit'] * (16 * n + n * np.log2(n)) * d['rf_g']
    logic = (16 * n * n + 16 * n * (n - 1)) * d['Estage']
    return wire + logic


# ---------------------------------------------------------------- H
def energy_H(d, c, n=N, I=None, tau_c=None, dig_factor=1.0):
    I = d['I'] if I is None else I; tc = d['tau_c'] if tau_c is None else tau_c
    ncell = 16 * n; tau = RSTAR * tc
    Pbias = I * d['V']                                   # sampler bias; clock-source bias the same (same draw)
    Pg = 2 * Pbias + 2 * d['Pcomp'] + d['Pin']; Pu = d['Phold'] + d['Pgc']; Pon = Pg + Pu
    g = 1000.0; Ipin = d['s_pin'] * I * np.log(g)
    t_pin = d['settle_w'] + np.log(1000) * tc / g
    E_cw = d['Ebw'] + Ipin * d['V'] * np.log(1000) * tc / g
    T_halt = 1 / F_CLK + t_digital(n) + t_pin
    E_prop = ncell * Pon * c['gap'] * (tau + tc)
    E_settle = ncell * Pon * 3 * tc * NOBS
    E_halt = ncell * (Pg * d['leak'] + Pu) * T_halt * NOBS
    E_gate = ncell * d['Egate'] * NOBS
    E_ev = c['clock'] * d['Eclk'] + c['latch'] * 4 * d['ebit'] + c['sampler'] * d['Esmp']
    E_snap = ncell * (d['Eread'] + d['ebit']) * NOBS
    E_wb = c['written'] * 16 * (E_cw + d['Elw']) + gather(d, n) * NOBS
    Edig1, _, _ = shared_digital(d, n); E_dig = Edig1 * NOBS * dig_factor
    dyn = E_gate + E_ev + E_snap + E_wb + E_dig
    T_wall = c['gap'] * (tau + tc) + 3 * tc * NOBS + T_halt * NOBS
    E = E_prop + E_settle + E_halt + dyn * (1 + d['frac']) + d['Pstat'] * T_wall
    parts = dict(propagation=E_prop, settle=E_settle, halt=E_halt, gate=E_gate * (1 + d['frac']), events=E_ev * (1 + d['frac']),
                 snapshot=E_snap * (1 + d['frac']), writeback_cells=(E_wb - gather(d, n) * NOBS) * (1 + d['frac']),
                 gather=gather(d, n) * NOBS * (1 + d['frac']), digital=E_dig * (1 + d['frac']), fixed=d['Pstat'] * T_wall)
    return E, parts, dict(T_halt=T_halt, T_prop_mean=c['gap'] / NOBS * (tau + tc), Pon=Pon, E_cw=E_cw, t_pin=t_pin,
                          tau_sum=tau + tc, T_wall=T_wall)


# ---------------------------------------------------------------- D1, D2
def d1_counts(packed=False):
    # primary: per attempt 2 uniforms (site index, threshold; p4b_ranges digital_uniform 'applies_to'); per gap per
    # particle 1 (Poisson). packed: one word per attempt carries both (secondary, can only lower the verdict)
    unif = (1 if packed else 2) * ATT + N * NOBS
    ops_kernel = 7 * ATT + (ATT + N * NOBS) + 2 * KMAX_CDF  # attempt ops + Poisson CDF compares + CDF build (MACs)
    return unif, ops_kernel


def kernel_factor(d, plat):
    if RUNG in ('12', '16'):
        return np.ones(ND)
    return d[f'{plat}_op_float32_vs_fixed16']


def energy_D(d, packed=False, d2_literal=False):
    unif, opsk = d1_counts(packed)
    opsk_exp = NOBS * d['expops']                        # one exp per observation for the Poisson CDF
    Esh, ops_sh, mem_sh = shared_digital(d); Esh_tot = Esh * NOBS
    Eg = gather(d) * NOBS
    kf = kernel_factor(d, 'ASIC')
    dyn_asic = (opsk + opsk_exp) * d['eop'] * kf + unif * d['eunif'] + Esh_tot + Eg
    T_asic = (ATT_MAX + NOBS) / F_CLK + t_digital() * NOBS
    out = {'D1_ASIC': dyn_asic * (1 + d['frac']) + d['Pstat'] * T_asic}
    tot_ops = ((opsk + opsk_exp) * kernel_factor(d, 'CPU') + unif + (ops_sh + mem_sh) * NOBS + 16 * N * NOBS)
    out['D1_CPU'] = tot_ops * d['ecpu']
    T_fpga = ((ATT_MAX + NOBS) * kernel_factor(d, 'FPGA') + (4 + 12 + 4 * LOG2N + 2) * NOBS) / d['fclk']
    out['D1_FPGA'] = d['Pfpga'] * T_fpga
    # D2 (ASIC only). Primary (clarification): the per-update entry is the whole local update (neighbour MAC, RNG
    # compare, state update; P4a note), so D2 keeps only the site-index uniform, the Poisson uniform and CDF work.
    # d2_literal: the plan's literal reading (only lookup + threshold uniform + compare replaced), reported only.
    ops_d2 = (opsk - 2 * ATT) if d2_literal else (opsk - 7 * ATT)
    ops_d2 = ops_d2 + opsk_exp
    unif_d2 = ATT + N * NOBS
    other = ops_d2 * d['eop'] + unif_d2 * d['eunif'] + Esh_tot + Eg
    out['D2_ASIC'] = ATT * d['e_upd'] + other * (1 + d['frac']) + d['Pstat'] * T_asic
    return out


# ---------------------------------------------------------------- E
def energy_E(d):
    f64 = EVAR.startswith('float64')
    opf = {p: d[f'{p}_op_float64_vs_fixed16'] if f64 else d[f'{p}_op_fixed32_vs_fixed16'] for p in ('ASIC', 'FPGA', 'CPU')}
    sram = d['emem'] * (4 if f64 else 2); wbits = 64 if f64 else 32
    mac_ops = 2 * 17 * NS * ETERMS
    rate_onfly = 16 * 4 * NS * ETERMS * d['eop'] * opf['ASIC']; rate_table = 16 * NS * ETERMS * sram
    acc_term = (17 + 1 + 2) * NS * ETERMS
    perm = 7 * NS * ETERMS * wbits * d['ebit'] * d['rf_p']
    obs_ops = (5 + 2 + 2 + 12) * NS * NOBS; obs_mem = 4 * NS * NOBS
    dyn = ((mac_ops + obs_ops) * d['eop'] * opf['ASIC'] + np.minimum(rate_onfly, rate_table)
           + (acc_term + obs_mem) * sram + perm)
    T_asic = (ETERMS * 512 * 17 + NOBS * 512 * 16) / F_CLK
    out = {'E_ASIC': dyn * (1 + d['frac']) + d['Pstat'] * T_asic}
    out['E_CPU'] = (mac_ops + 16 * 4 * NS * ETERMS + obs_ops) * d['ecpu'] * opf['CPU']
    T_fpga = (ETERMS * 2048 * 17 + NOBS * 2048 * 16) * opf['FPGA'] / d['fclk']
    out['E_FPGA'] = d['Pfpga'] * T_fpga
    return out, dict(T_asic_per_obs=T_asic / NOBS)


def summ(x):
    x = np.asarray(x); return dict(median=float(np.median(x)), p05=float(np.quantile(x, 0.05)), p95=float(np.quantile(x, 0.95)))


def q_shared(e, u):
    lo, hi = float(e['low']), float(e['high']); return np.exp(np.log(lo) + u * (np.log(hi) - np.log(lo)))


if __name__ == '__main__':
    if RSTAR is None:
        sys.exit('H not eligible: no energy computed (plan section 10)')
    d = draws(); c = agg_h('h')
    EH, parts, tm = energy_H(d, c)
    D = energy_D(d); Ee, te = energy_E(d)
    cand = dict(Ee)
    if D1_OK:
        cand.update(D)
    best = np.minimum.reduce(list(cand.values()))
    RE = EH / best
    res = dict(N=N, r_star=RSTAR, d1_rung=RUNG, d1_eligible=D1_OK, E_variant=EVAR, nobs_total=int(NOBS), sha256=SHA,
               R_E_primary=summ(RE), E_H_total=summ(EH), E_best=summ(best),
               best_share={k: float(np.mean(v == best)) for k, v in cand.items()},
               comparators={k: summ(v) for k, v in {**D, **Ee}.items()},
               H_parts_share_median={k: float(np.median(v / EH)) for k, v in parts.items()},
               H_parts_note='writeback_cells + gather = E_writeback; shares are medians over draws of each part / E_H',
               counts=dict(h=c, d1_attempts=float(ATT), E_terms=float(ETERMS), gap_sum=float(GAP_SUM)))
    if D1_LOCKED_FAILED_CONF:   # plan section 3: D1 passed selection, failed confirmation; the verdict uses the larger R_E
        bestD = np.minimum.reduce(list({**Ee, **D}.values()))
        res['R_E_with_D1_at_locked_rung'] = summ(EH / bestD)
        res['R_E_verdict'] = res['R_E_with_D1_at_locked_rung'] if np.median(EH / bestD) > np.median(RE) else res['R_E_primary']
    else:
        res['R_E_verdict'] = res['R_E_primary']
    # secondaries that can only lower the verdict (applied in that direction only)
    sec = {}
    e, _, _ = energy_H(d, agg_h('h_asym')); sec['clock_asymmetry_1to2'] = summ(e / best)
    e, _, _ = energy_H(d, c, I=d['Imeas']); sec['measured_bias_current_14_20uA'] = summ(e / best)
    if N == 128:
        e, _, _ = energy_H(d, agg_h('h_2N'), n=2 * N); sec['H_at_2N_vs_N_denominator'] = summ(e / best)
    e, _, _ = energy_H(d, c, dig_factor=d['ASIC_op_float64_vs_fixed16']); sec['H_digital_step_at_float64'] = summ(e / best)
    if D1_OK:
        Dp = energy_D(d, packed=True); bp = np.minimum.reduce(list({**Ee, **Dp}.values()))
        sec['D1_one_packed_uniform_per_attempt'] = summ(EH / bp)
    res['secondary_can_only_lower'] = sec
    # reading rule (plan section 8), operational: band of the verdict median, moved to the less favourable band if any
    # can-only-lower secondary's median falls there (bands: <1 favourable, 1-10 not favourable, >10 no case)
    band = lambda m: 0 if m < 1 else (1 if m <= 10 else 2)
    names = ['below 1: model-based energy advantage on this world (P2 may start)', '1 to 10: not favourable; next = a larger world',
             'above 10: no energy case for H on this world']
    b0 = band(res['R_E_verdict']['median']); b1 = max([b0] + [band(v['median']) for v in sec.values()])
    res['reading'] = dict(primary_band=names[b0], final_band=names[b1], lowered_by=[k for k, v in sec.items() if band(v['median']) > b0])
    rep = {}
    e, _, _ = energy_H(d, c, tau_c=np.full(ND, float(TH['attempt_time_2017_device']['low'])))
    rep['device_2017_tau_c_only'] = summ(e / best)
    e, _, _ = energy_H(d, c, tau_c=np.full(ND, 1e-9)); rep['tau_c_1ns_speculative'] = summ(e / best)
    ch = dict(c); ch['written'] = c['hamming'] / 16.0
    e, _, _ = energy_H(d, ch); rep['hamming_count_writes'] = summ(e / best)
    rep['FPGA_pbit_test_bed'] = summ(c['clock'] * d['e_fpga_pbit'] / best)   # one update per clock event
    if D1_OK:
        Dl = energy_D(d, d2_literal=True); rep['D2_literal_reading_cost'] = summ(Dl['D2_ASIC'])
    dd = dict(d); dd['frac'] = d['frac_asic']; dd['Pstat'] = d['Pstat_asic']
    ca = dict(energy_E(dd)[0]); ca.update(energy_D(dd) if D1_OK else {})
    rep['ASIC_filter_overhead_for_comparators'] = summ(EH / np.minimum.reduce(list(ca.values())))
    jt = {}
    for nm, sg in (('same_direction', 1), ('opposite_direction', -1)):
        u = rng.uniform(0, 1, ND); uo = u if sg > 0 else 1 - u
        e, _, _ = energy_H({**d, 'Pcomp': q_shared(TH['P_comparator_static'], uo)}, c,
                           I=q_shared(TH['bias_current'], uo), tau_c=q_shared(TH['attempt_time'], u))
        jt[nm] = summ(e / best)
    rep['joint_device_draw_sensitivity'] = jt
    res['reported_only'] = rep
    # break-even P_on (all other H terms kept): R_E = 1
    nonprop = EH - parts['propagation'] - parts['settle']
    be = (best - nonprop) / (16 * N * (c['gap'] * (RSTAR + 1) * d['tau_c'] + 3 * d['tau_c'] * NOBS))
    res['breakeven_P_on_W_per_cell'] = summ(be[be > 0]) if np.any(be > 0) else None
    res['breakeven_frac_draws_unreachable'] = float(np.mean(be <= 0))
    res['P_on_W_per_cell'] = summ(tm['Pon'])
    # section 6 time numbers (reported, not a gate)
    inv = 1.0 / GAPS
    tw_d1_asic = (ATT_MAX_OBS + 1) / F_CLK + t_digital()
    tw_e_asic = (ETERMS_OBS * 512 * 17 + 512 * 16) / F_CLK
    kf = kernel_factor(d, 'FPGA')
    tw_d1_fpga_med = np.array([np.median((ATT_MAX_OBS + 1) * kf[i] + (4 + 12 + 4 * LOG2N + 2)) for i in range(0, ND, 100)]) / d['fclk'][::100]
    f64 = EVAR.startswith('float64'); opfF = d['FPGA_op_float64_vs_fixed16'] if f64 else d['FPGA_op_fixed32_vs_fixed16']
    tw_e_fpga_mean = (ETERMS / NOBS * 2048 * 17 + 2048 * 16) * opfF / d['fclk']
    res['time'] = dict(
        T_halt_s=summ(tm['T_halt']),
        T_halt_over_prop_median_obs=summ(tm['T_halt'] / tm['tau_sum'] * np.median(inv)),
        T_halt_over_prop_p90_obs=summ(tm['T_halt'] / tm['tau_sum'] * np.quantile(inv, 0.9)),
        H_wall_per_obs_mean_s=summ(tm['T_wall'] / NOBS),
        D1_ASIC_wall_per_obs_s=dict(median=float(np.median(tw_d1_asic)), p90=float(np.quantile(tw_d1_asic, 0.9))),
        E_ASIC_wall_per_obs_s=dict(median=float(np.median(tw_e_asic)), p90=float(np.quantile(tw_e_asic, 0.9))),
        D1_FPGA_wall_per_obs_median_s=summ(tw_d1_fpga_med), E_FPGA_wall_per_obs_mean_s=summ(tw_e_fpga_mean),
        max_obs_rate_per_s=dict(H=summ(NOBS / tm['T_wall']), D1_ASIC=float(NOBS / tw_d1_asic.sum()),
                                E_ASIC=float(NOBS / tw_e_asic.sum())),
        note='offline processing of the recorded stream; obs rate = observations processed per second of wall time')
    json.dump(res, open(f'results/phys/p4b_energy_N{N}.json', 'w'), indent=1)
    print(json.dumps({k: res[k] for k in ('R_E_primary', 'R_E_verdict', 'reading', 'best_share', 'secondary_can_only_lower')}, indent=1))
