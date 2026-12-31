"""P5 stage 0 (plans/phys/p5/PLAN_P5_breakeven_v1.md): closed-form break-even of the probabilistic-bit part.
All numbers come from results/phys/p4a_ranges.json, p4b_ranges.json (P4b, frozen v1.0) and p5s0_ranges.json.
10,000 log-uniform draws, seed fixed below.  -> results/phys/p5s0_breakeven.json
Per independent sample (interval dt):
  H'  = P_on * dt + 2 E_clock + 2 E_sampler + 4 E_wire_bit + E_hold   (P4b cell as is, dt = (1 + r*) tau_c, r* = 1;
        (the no-clock-MTJ variant still charges 2 clock events: slightly harsh on H')
        P_on includes the P4b input circuit (its driver), the clock-source MTJ bias and two comparators; a variant
        without the clock MTJ and its comparator is also reported)
  H'' = (P_tilt + P_driver) * dt + E_read + E_hold   (current-mode voltage tilt, PRIMARY)
        E_tilt + E_read + E_hold                      (field-only, SECONDARY, needs a 3-terminal / gated device)
        dt = 2 tau, tau = mean dwell time without tilt (Daniels et al. 2020 independence condition)
        assumes the tilt can set the probability with k-bit resolution, and the tilt is applied during dt
  C(k) = E_uniform * k/32 + E_comparator + a 2^k C_u V^2       (sensitivity: one whole word per sample; C-2C DAC ~3k C_u)
        C compares during the crossbar read, so it needs no hold (E_hold is charged to H' and H'' only: conservative
        against the p-bit).  k = 4 and 8 are primary; k = 12 is reference (binary DAC becomes a pessimistic upper bound).
  Device points combine a speed from one device with the tilt power range from another (Jia et al.): composite points.
Amdahl bounds: share of the random part in a digital update (D) and possible saving against C with a crossbar.
"""
import json, hashlib, sys, numpy as np

RA = json.load(open('results/phys/p4a_ranges.json')); RB = json.load(open('results/phys/p4b_ranges.json'))
R5 = json.load(open('results/phys/p5s0_ranges.json'))
assert R5['_note'].startswith('P5 stage 0 numeric ranges, FROZEN')
LOCK = json.load(open('results/phys/p4b_lock_N128.json'))
ND = 10000; rng = np.random.default_rng(20270101)
TH = RA['device_groups']['thermal_sMTJ (primary)']


def lu(e):
    lo, hi = float(e['low']), float(e['high'])
    return np.full(ND, lo) if lo == hi else np.exp(rng.uniform(np.log(lo), np.log(hi), ND))


d = {}
for k, e in (('tau_c', TH['attempt_time']), ('I', TH['bias_current']), ('V', TH['V_supply']), ('Pcomp', TH['P_comparator_static']),
             ('Pin', RB['input_coupling_static']), ('Phold', RB['latch']['P_hold_leakage']), ('Pgc', RB['gating']['P_gating_circuit_leakage']),
             ('Eclk', RB['E_clock_event']), ('Esmp', RB['E_sampler_transition']), ('ebit', RA['interconnect_E_per_bit']),
             ('eunif', RB['digital_uniform_E_per_sample']), ('eop', RA['ASIC_op_energy_7nm']), ('emem', RA['ASIC_mem_access_7nm']),
             ('Eread', R5['E_read_pulse']), ('Ptilt', R5['P_tilt_current_mode']), ('Pdrv', R5['P_tilt_driver']), ('Etilt', R5['E_tilt_field_only']),
             ('Ehold', R5['E_hold']), ('Ecmp', R5['E_comparator']), ('Cu', R5['DAC_unit_cap']), ('alpha', R5['DAC_switch_factor']),
             ('Vref', R5['V_ref']), ('G', R5['crossbar_G']), ('Vr', R5['crossbar_V_read']), ('tr', R5['crossbar_t_read'])):
    d[k] = lu(e)
RSTAR = float(LOCK['r_star'])
assert RSTAR == 1.0, 'plan v1.2 assumes r* = 1 so that (1 + r*) tau_c = 2 tau_c matches dt = 2 tau'
KS = R5['k_bits']['values']
Pon = 2 * d['I'] * d['V'] + 2 * d['Pcomp'] + d['Pin'] + d['Phold'] + d['Pgc']
Pon_noclk = d['I'] * d['V'] + d['Pcomp'] + d['Pin'] + d['Phold'] + d['Pgc']


def E_Hp(dt, P=None): return (Pon if P is None else P) * dt + 2 * d['Eclk'] + 2 * d['Esmp'] + 4 * d['ebit'] + d['Ehold']
def E_Hpp(dt, Pdrv=None): return (d['Ptilt'] + (d['Pdrv'] if Pdrv is None else Pdrv)) * dt + d['Eread'] + d['Ehold']
def E_Hpp_field(): return d['Etilt'] + d['Eread'] + d['Ehold']
def E_C(k, word=False, dac_linear=False):
    dac = d['alpha'] * (3 * k if dac_linear else 2 ** k) * d['Cu'] * d['Vref'] ** 2    # binary array, or C-2C ladder (about 3k units)
    return d['eunif'] * (1.0 if word else k / 32) + d['Ecmp'] + dac


def q(x):
    x = np.asarray(x); return dict(median=float(np.median(x)), p05=float(np.quantile(x, .05)), p95=float(np.quantile(x, .95)))


out = dict(r_star=RSTAR, n_draws=ND, seed=20270101,
           sha256={p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in
                   ('results/phys/p4a_ranges.json', 'results/phys/p4b_ranges.json', 'results/phys/p5s0_ranges.json')})
out['E_C'] = {str(k): q(E_C(k)) for k in KS}
# P4b cell at its own frozen tau_c
out['H_prime_P4b'] = q(E_Hp((1 + RSTAR) * d['tau_c']))
out['P_on'] = q(Pon)
grid = np.logspace(-9, -5, 41)
rows = []
for tau in grid:
    hp = E_Hp((1 + RSTAR) * tau); hpp = E_Hpp(2 * tau)
    row = dict(tau=float(tau), H_prime=q(hp), H_dprime=q(hpp))
    for k in KS:
        c = E_C(k)
        row[f'frac_Hp_lt_C{k}'] = float(np.mean(hp < c)); row[f'frac_Hpp_lt_C{k}'] = float(np.mean(hpp < c))
        row[f'ratio_Hpp_C{k}_median'] = float(np.median(hpp / c))
    rows.append(row)
out['grid'] = rows
out['H_dprime_field_only'] = q(E_Hpp_field())
out['field_only_frac_lt_C'] = {str(k): float(np.mean(E_Hpp_field() < E_C(k))) for k in KS}


def last_below(key):
    """largest grid tau where the median ratio is < 1; 'never' if none, '>=grid_max' if still < 1 at the top."""
    ok = [r['tau'] for r in rows if r[key] < 1]
    if not ok: return 'never on grid'
    return ('>=%g' % grid[-1]) if max(ok) == grid[-1] else max(ok)


out['tau_breakeven_median'] = {str(k): last_below(f'ratio_Hpp_C{k}_median') for k in KS}
# break-even tilt+driver power P*(tau, k) = (E_C - E_read - E_hold) / (2 tau); H' : P_on* = (E_C - events - E_hold) / (2 tau)
be = []
for tau in grid:
    row = dict(tau=float(tau))
    for k in KS:
        c = E_C(k)
        row[f'Pstar_Hpp_k{k}'] = q(np.maximum(0, c - d['Eread'] - d['Ehold']) / (2 * tau))
        row[f'Pstar_Hp_k{k}'] = q(np.maximum(0, c - 2 * d['Eclk'] - 2 * d['Esmp'] - 4 * d['ebit'] - d['Ehold']) / ((1 + RSTAR) * tau))
    be.append(row)
out['breakeven_power'] = be
out['sensitivity'] = {
    'Hpp_driver_at_P4b_input_range_frac_lt_C8': {str(t): float(np.mean(E_Hpp(2 * t, Pdrv=d['Pin']) < E_C(8))) for t in (8e-9, 6.5e-8, 3e-7)},
    'C_whole_word_E_C': {str(k): q(E_C(k, word=True)) for k in KS},
    'C_dac_linear_E_C': {str(k): q(E_C(k, dac_linear=True)) for k in KS},
    'frac_Hpp_lt_C_dac_linear': {f'{k}_{t}': float(np.mean(E_Hpp(2 * t) < E_C(k, dac_linear=True))) for k in KS for t in (8e-9, 6.5e-8, 3e-7)},
    'frac_Hpp_lt_C_whole_word': {f'{k}_{t}': float(np.mean(E_Hpp(2 * t) < E_C(k, word=True))) for k in KS for t in (8e-9, 6.5e-8, 3e-7)},
    'Hp_no_clock_MTJ_at_P4b_tau': q(E_Hp((1 + RSTAR) * d['tau_c'], P=Pon_noclk)),
}
dev = []
for dv in R5['reported_devices']:
    if dv.get('mean_dwell_s'): taus = [dv['mean_dwell_s']]
    elif dv.get('sampling_time_s'): taus = [dv['sampling_time_s'] / 2]
    elif 'mean_dwell_s_low' in dv: taus = [dv['mean_dwell_s_low'], dv['mean_dwell_s_high']]
    else: continue
    for tau in taus:
        hpp = E_Hpp(2 * tau); hp = E_Hp((1 + RSTAR) * tau)
        dev.append(dict(name=dv['name'], tau=tau, H_dprime=q(hpp), H_prime=q(hp),
                        **{f'frac_Hpp_lt_C{k}': float(np.mean(hpp < E_C(k))) for k in KS},
                        **{f'frac_Hp_lt_C{k}': float(np.mean(hp < E_C(k))) for k in KS}))
out['devices'] = dev
# Amdahl UPPER bounds (no crossbar periphery: TIA, drivers, partial sums)
am = []
for n in (16, 256, 4096):
    row = dict(n=n)
    for k in KS:
        rnd = d['eunif'] * k / 32 + d['eop']                      # digital random part: k bits + one compare op
        ED = (n - 1) * (d['emem'] + d['eop']) + rnd
        row[f'digital_update_k{k}'] = q(ED); row[f'random_share_of_digital_k{k}'] = q(rnd / ED)
        Ctot = (n - 1) * d['Vr'] ** 2 * d['G'] * d['tr'] + E_C(k)
        row[f'C_total_k{k}'] = q(Ctot); row[f'C_part_share_k{k}'] = q(E_C(k) / Ctot)
        for name, tau in (('8ns', 8e-9), ('65ns', 6.5e-8)):
            row[f'max_saving_vs_C_k{k}_{name}'] = q(np.maximum(0, E_C(k) - E_Hpp(2 * tau)) / Ctot)
        row[f'max_saving_vs_C_k{k}_field_only'] = q(np.maximum(0, E_C(k) - E_Hpp_field()) / Ctot)
    am.append(row)
out['amdahl_upper_bound_no_periphery'] = am
json.dump(out, open('results/phys/p5s0_breakeven.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('E_C', 'H_prime_P4b', 'H_dprime_field_only', 'field_only_frac_lt_C', 'tau_breakeven_median')}, indent=1))
