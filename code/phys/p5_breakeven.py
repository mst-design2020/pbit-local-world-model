"""P5 stage 0 (plans/phys/p5/PLAN_P5_breakeven_v1.md): closed-form break-even of the probabilistic-bit part.
All numbers come from results/phys/p4a_ranges.json, p4b_ranges.json (P4b, frozen v1.0) and p5s0_ranges.json.
10,000 log-uniform draws, seed fixed below.  -> results/phys/p5s0_breakeven.json
Per independent sample (interval dt):
  H'  = P_on * dt + E_clock + 2 E_sampler + 4 E_wire_bit + E_hold        (P4b cell, dt = (1 + r*) tau_c)
  H'' = P_tilt * dt + E_read + E_hold      (current-mode voltage tilt)   or  E_tilt + E_read + E_hold (field-only)
        dt = 2 tau_dwell (Daniels et al. 2020 independence condition)
  C(k) = E_uniform + E_comparator + a 2^k C_u V^2
Amdahl bounds: share of the random part in a digital update (D) and possible saving against C with a crossbar.
"""
import json, hashlib, sys, numpy as np

RA = json.load(open('results/phys/p4a_ranges.json')); RB = json.load(open('results/phys/p4b_ranges.json'))
R5 = json.load(open('results/phys/p5s0_ranges.json'))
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
             ('Eread', R5['E_read_pulse']), ('Ptilt', R5['P_tilt_current_mode']), ('Etilt', R5['E_tilt_field_only']),
             ('Ehold', R5['E_hold']), ('Ecmp', R5['E_comparator']), ('Cu', R5['DAC_unit_cap']), ('alpha', R5['DAC_switch_factor']),
             ('Vref', R5['V_ref']), ('G', R5['crossbar_G']), ('Vr', R5['crossbar_V_read']), ('tr', R5['crossbar_t_read'])):
    d[k] = lu(e)
RSTAR = float(LOCK.get('r_star', LOCK.get('lock', {}).get('r_star', 1)))
KS = R5['k_bits']['values']
Pon = 2 * d['I'] * d['V'] + 2 * d['Pcomp'] + d['Pin'] + d['Phold'] + d['Pgc']


def E_Hp(dt): return Pon * dt + d['Eclk'] + 2 * d['Esmp'] + 4 * d['ebit'] + d['Ehold']
def E_Hpp(dt): return d['Ptilt'] * dt + d['Eread'] + d['Ehold']
def E_Hpp_field(): return d['Etilt'] + d['Eread'] + d['Ehold']
def E_C(k): return d['eunif'] + d['Ecmp'] + d['alpha'] * 2 ** k * d['Cu'] * d['Vref'] ** 2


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


def first_cross(key):
    """largest tau on the grid where the median ratio is still < 1 (H'' cheaper), None if never."""
    ok = [r['tau'] for r in rows if r[key] < 1]
    return max(ok) if ok else None


out['tau_breakeven_median'] = {str(k): first_cross(f'ratio_Hpp_C{k}_median') for k in KS}
dev = []
for dv in R5['reported_devices']:
    taus = [dv['mean_dwell_s']] if 'mean_dwell_s' in dv else [dv['mean_dwell_s_low'], dv['mean_dwell_s_high']]
    for tau in taus:
        hpp = E_Hpp(2 * tau); hp = E_Hp((1 + RSTAR) * tau)
        dev.append(dict(name=dv['name'], tau=tau, H_dprime=q(hpp), H_prime=q(hp),
                        **{f'frac_Hpp_lt_C{k}': float(np.mean(hpp < E_C(k))) for k in KS},
                        **{f'frac_Hp_lt_C{k}': float(np.mean(hp < E_C(k))) for k in KS}))
out['devices'] = dev
# Amdahl bounds
am = []
for n in (16, 256, 4096):
    ED = (n - 1) * (d['emem'] + d['eop']) + d['eunif'] + d['eop']
    share_D = (d['eunif'] + d['eop']) / ED
    row = dict(n=n, digital_update=q(ED), random_share_of_digital=q(share_D))
    for k in KS:
        Ctot = (n - 1) * d['Vr'] ** 2 * d['G'] * d['tr'] + E_C(k)
        row[f'C_total_k{k}'] = q(Ctot); row[f'C_part_share_k{k}'] = q(E_C(k) / Ctot)
        for name, tau in (('8ns', 8e-9), ('130ns', 1.3e-7)):
            sav = np.maximum(0, E_C(k) - E_Hpp(2 * tau)) / Ctot
            row[f'max_saving_vs_C_k{k}_{name}'] = q(sav)
        row[f'max_saving_vs_C_k{k}_field_only'] = q(np.maximum(0, E_C(k) - E_Hpp_field()) / Ctot)
    am.append(row)
out['amdahl'] = am
json.dump(out, open('results/phys/p5s0_breakeven.json', 'w'), indent=1)
print(json.dumps({k: out[k] for k in ('E_C', 'H_prime_P4b', 'H_dprime_field_only', 'field_only_frac_lt_C', 'tau_breakeven_median')}, indent=1))
