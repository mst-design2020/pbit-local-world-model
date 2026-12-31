"""P6 stage 0-prime (plans/phys/p6/PLAN_P6s0_v1_1.md): sparse p-bit update, all-digital D vs sMTJ H''-analog vs C-analog.
Numbers: results/phys/p4a_ranges.json, p4b_ranges.json, p5s0_ranges.json (frozen) and p6s0_ranges.json (this stage).
10,000 log-uniform draws, fixed seed. Order fixed in code: (1) D alone and the Aadit check, (2) only then the ratios.
Per update of one p-bit with d neighbours, k-bit probability resolution, states s = +-1 (sign-select add, no multiply):
  w = k + ceil(log2 d) bits per add
  D(i)   = d (E_wread + E_add(w)) + 2 E_add(w) [piecewise-linear threshold] + E_rng + E_add(w) [compare] + d E_wire
  D(ii)  = d (E_wread + E_add(w)) + E_add(w) [add k-bit noise, take the sign] + E_rng + d E_wire
  D(iii) = d (E_wread + E_add(w)) + E_LUT + E_rng + E_add(w) + d E_wire              (sensitivity)
     E_wread = register (k bits, primary) or SRAM (p4a 16-bit access x k/16, primary as well)
     E_rng   = uniform word x k/32 (primary, favours D) or one whole word (sensitivity)
  analog sum = d V^2 G t + P_iv t + (d+1) C_par V^2 (parasitic lines and node)
  H''a   = d V^2 G t_r + P_iv t_r + E_hold + (P_tilt + P_drv) 2 tau + E_read + d E_wire
     sensitivities: sum applied during 2 tau (no hold): d V^2 G 2tau + P_iv 2tau + (P_tilt+P_drv) 2tau + E_read + d E_wire;
                    + k-bit trim DAC for offset / h / beta
  C-a    = d V^2 G t_r + P_iv t_r + d E_wire + E_rng + E_DAC(k) + E_comparator
  H''d   = d (E_wread + E_add(w)) + E_DAC(k) + E_hold + (P_tilt + P_drv) 2 tau + E_read + d E_wire   (secondary)
Learning (per sample): + E_corr = (d/2) E_add(w) on every side (variants: every 4th sample, d adds, + E_grad); writes (d/2) weights per p-bit per update, every M updates,
  spread over S samples: digital (d/2) k E_regwrite / (S M); analog crossbar sides (d/2) E_reswrite / (S M).
Gate (plan v1.1): for d = 4 AND d = 8, k = 8, tau = 8 ns: (a) median E_D/E_H''a >= 2 for D(i),D(ii) x {register, SRAM};
  (b) median E_Ca/E_H''a >= 2.  Pass only if (a) and (b).  Learning (M = 10) must also satisfy (a) and (b).
"""
import json, sys, math, hashlib, numpy as np

RA = json.load(open('results/phys/p4a_ranges.json')); RB = json.load(open('results/phys/p4b_ranges.json'))
R5 = json.load(open('results/phys/p5s0_ranges.json')); R6 = json.load(open('results/phys/p6s0_ranges.json'))
assert R5['_note'].startswith('P5 stage 0 numeric ranges, FROZEN')
TEST = '--test' in sys.argv
ND = 64 if TEST else 10000
rng = np.random.default_rng(20270102)


def lu(e, n=ND):
    lo, hi = float(e['low']), float(e['high'])
    return np.full(n, lo) if lo == hi else np.exp(rng.uniform(np.log(lo), np.log(hi), n))


p = {}
for k, e in (('ebit', RA['interconnect_E_per_bit']), ('emem16', RA['ASIC_mem_access_7nm']), ('eunif', RB['digital_uniform_E_per_sample']),
             ('Eread', R5['E_read_pulse']), ('Ptilt', R5['P_tilt_current_mode']), ('Pdrv', R5['P_tilt_driver']), ('Ehold', R5['E_hold']),
             ('Ecmp', R5['E_comparator']), ('Cu', R5['DAC_unit_cap']), ('alpha', R5['DAC_switch_factor']), ('Vref', R5['V_ref']),
             ('G', R5['crossbar_G']), ('Vr', R5['crossbar_V_read']), ('tr', R5['crossbar_t_read']),
             ('eadd', R6['E_add_per_bit']), ('ereg', R6['E_regread_per_bit']), ('eregw', R6['E_regwrite_per_bit']),
             ('Elut', R6['E_LUT_threshold']), ('Piv', R6['P_iv_static']), ('Eres', R6['E_resistive_write']), ('Cpar', R6['C_parasitic_per_node']), ('Pleak', R6['P_leak_per_pbit'])):
    p[k] = lu(e)
NPWL = float(R6['threshold_pwl_adds']['low']); S = float(R6['learning_samples_per_update']['low'])
M0 = float(R6['learning_write_interval_M']['low']); MS = R6['learning_write_interval_M']['sensitivity']
DS, KS, TAUS = (2, 4, 8, 16), (4, 8), (8e-9, 6.5e-8)


def w(d, k): return k + math.ceil(math.log2(d))
def Eadd(d, k): return p['eadd'] * w(d, k)
def Ewread(k, mem): return p['ereg'] * k if mem == 'reg' else p['emem16'] * k / 16
def Erng(k, word=False): return p['eunif'] * (1.0 if word else k / 32)
def Edac(k): return p['alpha'] * 2 ** k * p['Cu'] * p['Vref'] ** 2
def field_dig(d, k, mem): return d * (Ewread(k, mem) + Eadd(d, k))
def wire(d): return d * p['ebit']


def ED(d, k, th, mem, word=False):
    f = field_dig(d, k, mem) + Erng(k, word) + wire(d)
    if th == 'i': return f + NPWL * Eadd(d, k) + Eadd(d, k)
    if th == 'ii': return f + Eadd(d, k)
    if th == 'iii': return f + p['Elut'] + Eadd(d, k)
    raise ValueError(th)


def sum_ana(d, t): return d * p['Vr'] ** 2 * p['G'] * t + p['Piv'] * t + (d + 1) * p['Cpar'] * p['Vr'] ** 2
def EHa(d, k, tau, variant='main'):
    if variant == 'main': return sum_ana(d, p['tr']) + p['Ehold'] + (p['Ptilt'] + p['Pdrv']) * 2 * tau + p['Eread'] + wire(d)
    if variant == 'nohold': return sum_ana(d, 2 * tau) + (p['Ptilt'] + p['Pdrv']) * 2 * tau + p['Eread'] + wire(d)
    if variant == 'trim': return EHa(d, k, tau) + Edac(k)
    raise ValueError(variant)
def ECa(d, k, word=False): return sum_ana(d, p['tr']) + wire(d) + Erng(k, word) + Edac(k) + p['Ecmp']
def EHd(d, k, tau, mem='reg'): return field_dig(d, k, mem) + Edac(k) + p['Ehold'] + (p['Ptilt'] + p['Pdrv']) * 2 * tau + p['Eread'] + wire(d)


LV = R6['learning_variants']
def learn_add(d, k, analog, M, mem='reg', corr='half', grad=False):
    c = {'half': d / 2, 'every4': d / 2 / LV['corr_every_n_samples'], 'full': d}[corr] * Eadd(d, k)
    wcell = p['Eres'] if analog else (k * p['eregw'] if mem == 'reg' else p['emem16'] * k / 16)
    wr = d / 2 * wcell / (S * M)
    g = d / 2 * LV['E_grad_adds_per_weight'] * Eadd(d, k) / S if grad else 0.0
    return c + wr + g


def q(x):
    x = np.asarray(x); return dict(median=float(np.median(x)), p05=float(np.quantile(x, .05)), p95=float(np.quantile(x, .95)),
                                   frac_ge2=float(np.mean(x >= 2)), frac_ge3=float(np.mean(x >= 3)))


if TEST:
    # formula checks with fixed numbers (no result values are printed)
    for key in p: p[key] = np.ones(1)
    p['tr'] = np.full(1, 1e-8)
    assert w(4, 8) == 10 and w(8, 8) == 11 and w(2, 4) == 5
    assert np.isclose(ED(4, 8, 'ii', 'reg'), 4 * (8 + 10) + 8 / 32 + 4 + 10)
    assert np.isclose(ED(4, 8, 'i', 'reg'), 4 * (8 + 10) + 8 / 32 + 4 + 3 * 10)
    assert np.isclose(ED(4, 8, 'ii', 'sram'), 4 * (0.5 + 10) + 0.25 + 4 + 10)
    assert np.isclose(EHa(4, 8, 1e-8), 4 * 1e-8 + 1e-8 + 5 + 1 + 2 * 2e-8 + 1 + 4)
    assert np.isclose(ECa(4, 8), 4 * 1e-8 + 1e-8 + 5 + 4 + 0.25 + 256 + 1)
    assert np.isclose(learn_add(4, 8, True, 10), 2 * 10 + 2 / 20)
    assert np.isclose(learn_add(4, 8, False, 10, 'sram'), 2 * 10 + 2 * 0.5 / 20)
    assert np.isclose(learn_add(4, 8, True, 10, corr='full', grad=True), 4 * 10 + 2 / 20 + 2 * 10 / 2)
    print('tests passed'); sys.exit(0)

out = dict(plan='plans/phys/p6/PLAN_P6s0_v1_1.md', n_draws=ND, seed=20270102,
           inputs_sha256={f: hashlib.sha256(open(f, 'rb').read()).hexdigest() for f in
                          ('results/phys/p4a_ranges.json', 'results/phys/p4b_ranges.json', 'results/phys/p5s0_ranges.json',
                           'results/phys/p6s0_ranges.json', 'code/phys/p6_sparse.py')})
# (1) D alone and the Aadit check, before any ratio
band = R6['aadit_check']; chk = {}
for d in (4, 8):
    m = float(np.median(ED(d, 8, 'i', 'reg'))); chk[d] = dict(median_D_i_reg_k8=m, inside=bool(band['low'] <= m <= band['high']))
out['aadit_check'] = chk
print('Aadit check:', json.dumps(chk))
if not all(v['inside'] for v in chk.values()):
    out['stopped'] = 'D outside the Aadit band: stop and review (plan v1.1)'
    json.dump(out, open('results/phys/p6s0_result.json', 'w'), indent=1); sys.exit('stopped at the Aadit check')

# (2) ratios
rows = []
for d in DS:
    for k in KS:
        for tau in TAUS:
            h = EHa(d, k, tau); c = ECa(d, k)
            r = dict(d=d, k=k, tau=tau, E_Ha=q(h), E_Ca=q(c), Ca_over_Ha=q(c / h), Hd=q(EHd(d, k, tau)),
                     Ca_over_Ha_nohold=q(c / EHa(d, k, tau, 'nohold')), Ca_over_Ha_trim=q(c / EHa(d, k, tau, 'trim')),
                     Ca_word_over_Ha=q(ECa(d, k, True) / h))
            for th in ('i', 'ii', 'iii'):
                for mem in ('reg', 'sram'):
                    dd = ED(d, k, th, mem)
                    r[f'D_{th}_{mem}'] = q(dd); r[f'D_{th}_{mem}_over_Ha'] = q(dd / h)
                    r[f'D_{th}_{mem}_over_Ha_nohold'] = q(dd / EHa(d, k, tau, 'nohold'))
                    r[f'D_{th}_{mem}_over_Ha_trim'] = q(dd / EHa(d, k, tau, 'trim'))
                    r[f'D_{th}_{mem}_word_over_Ha'] = q(ED(d, k, th, mem, True) / h)
            lr = {}
            for M in [M0] + list(MS):
                hl = h + learn_add(d, k, True, M); cl = c + learn_add(d, k, True, M)
                e = dict(Ca_over_Ha=q(cl / hl))
                for th in ('i', 'ii'):
                    for mem in ('reg', 'sram'):
                        e[f'D_{th}_{mem}_over_Ha'] = q((ED(d, k, th, mem) + learn_add(d, k, False, M, mem)) / hl)
                lr[f'M{int(M)}'] = e
                # write energy x10 (program-verify) sensitivity at this M
                hl10 = hl + 9 * d / 2 * p['Eres'] / (S * M); cl10 = cl + 9 * d / 2 * p['Eres'] / (S * M)
                lr[f'M{int(M)}_reswrite_x10'] = dict(Ca_over_Ha=q(cl10 / hl10),
                    **{f'D_{th}_{mem}_over_Ha': q((ED(d, k, th, mem) + learn_add(d, k, False, M, mem)) / hl10)
                       for th in ('i', 'ii') for mem in ('reg', 'sram')})
            for var, kw in (('corr_every4', dict(corr='every4')), ('corr_full_d', dict(corr='full')), ('with_grad', dict(grad=True))):
                hl = h + learn_add(d, k, True, M0, **kw); cl = c + learn_add(d, k, True, M0, **kw)
                lr[f'M{int(M0)}_{var}'] = dict(Ca_over_Ha=q(cl / hl), **{f'D_{th}_{mem}_over_Ha':
                    q((ED(d, k, th, mem) + learn_add(d, k, False, M0, mem, **kw)) / hl) for th in ('i', 'ii') for mem in ('reg', 'sram')})
            # break-even M: smallest M on a log grid where every gate ratio median (a: D(i/ii) x reg/sram, b: C-a) is >= 2
            Mgrid = np.unique(np.round(np.logspace(0, 4, 41)))
            be = None
            for M in Mgrid:
                hl = h + learn_add(d, k, True, M); cl = c + learn_add(d, k, True, M)
                meds = [np.median(cl / hl)] + [np.median((ED(d, k, th, mem) + learn_add(d, k, False, M, mem)) / hl)
                                               for th in ('i', 'ii') for mem in ('reg', 'sram')]
                if min(meds) >= 2: be = float(M); break
            lr['breakeven_M_all_ratios_ge2'] = be   # None = no M up to 1e4 gives all gate ratios >= 2
            # upper bound against C-a (same field method): share of the probability part in C-a with E_corr
            efield = sum_ana(d, p['tr']) + wire(d); eprob = Erng(k) + Edac(k) + p['Ecmp']
            lr['share_prob_in_Ca_with_corr_and_writes_M10'] = q(eprob / (efield + eprob + learn_add(d, k, True, M0) ))
            r['learning'] = lr
            # leakage sensitivity: P_leak x time per update (D 1 ns, C-a t_read, H''a t_read + 2 tau)
            hk = h + p['Pleak'] * (p['tr'] + 2 * tau); ck = c + p['Pleak'] * p['tr']
            r['leak_sensitivity'] = dict(Ca_over_Ha=q(ck / hk), **{f'D_{th}_{mem}_over_Ha': q((ED(d, k, th, mem) + p['Pleak'] * 1e-9) / hk)
                                                               for th in ('i', 'ii') for mem in ('reg', 'sram')})
            rows.append(r)
out['rows'] = rows


def get(d, k, tau): return next(r for r in rows if r['d'] == d and r['k'] == k and r['tau'] == tau)


gate = {}
for mode in ('inference', 'learning_M10'):
    ok_a = ok_b = True; det = {}
    for d in (4, 8):
        r = get(d, 8, 8e-9); src = r if mode == 'inference' else r['learning']['M10']
        a = {f'{th}_{mem}': src[f'D_{th}_{mem}_over_Ha']['median'] for th in ('i', 'ii') for mem in ('reg', 'sram')}
        b = src['Ca_over_Ha']['median']
        det[d] = dict(a_medians=a, b_median=b)
        ok_a &= all(v >= 2 for v in a.values()); ok_b &= b >= 2
    gate[mode] = dict(details=det, a=bool(ok_a), b=bool(ok_b), passed=bool(ok_a and ok_b))
out['gate'] = gate
gi = gate['inference']
out['verdict'] = ('pass' if gi['passed'] and gate['learning_M10']['passed'] else
                  'pass_inference_only' if gi['passed'] else
                  'gain_from_analog_sum_only' if gi['a'] else
                  'pbit_gain_but_loses_to_D' if gi['b'] else 'close_power_line')
# area proxy (description only)
tc = R6['transistor_counts']
out['area_proxy'] = dict(note='transistors for the random part only (Singh 2024 Fig. 4a); sMTJ p-bit about 4 equivalents',
                         lfsr_shared_k8=tc['lfsr32'] * 8 / 32, lfsr_with_lut=tc['lfsr32_with_lut'], smtj=tc['smtj_pbit_equiv'],
                         samples_per_s_digital_1GHz=1e9, samples_per_s_smtj={str(t): 1 / (2 * t) for t in TAUS},
                         resistors_per_pbit={str(d): d for d in DS},
                         equal_throughput_smtj_transistors={str(t): tc['smtj_pbit_equiv'] * 1e9 * 2 * t for t in TAUS},
                         equal_throughput_note='sMTJ p-bits needed to match one digital p-bit at 1 GHz = 1e9 x 2 tau; transistor proxy for the random part only. The d resistors and the I-to-V stage of each H-double-prime-analog p-bit are multiplied by the same factor and are NOT counted here.')
json.dump(out, open('results/phys/p6s0_result.json', 'w'), indent=1)
print(json.dumps(dict(gate=gate, verdict=out['verdict']), indent=1))
