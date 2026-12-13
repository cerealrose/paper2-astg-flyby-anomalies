"""Recompute the numbers of the paper and compare each with the printed value at the printed precision.

Prints one PASS or FAIL line per number and a summary; exits with status 1 if any check fails.  A NOTE line marks a
value that the code reproduces only to a stated tolerance, with the reason (the Juno shadow of Section 5.3, which comes
out 3 s shorter here).  An INFO line reports a number that the text does not print.  Runs in about a minute (the
covariance analysis of Table 5 dominates)."""
import sys
import numpy as np
import astg
import law
import likelihood as lk
from galileo_projected_area import totals, largest_area, hga_disc_area
from galileo_drag import geometry, density_profile, unit_impulse, drag_cases, residual, pointing_sensitivity, appendix_c
from cassini_refit import table3
from juno_prediction import juno, z_at, appendix_a, SIGMA_ADOPTED
from juno_covariance import table5, perigee_state, check_partials
from two_term_fit import two_term_fit
from juno_candidates import multipole_l2, spin_ratios, table6, IORIO_2014
from juno_shadow import shadow, thermal, srp_lost
from juno_drag import juno_drag
import selection_rules as sr
from refit import refit, table11

results = []


def check(label, value, printed, decimals):
    ok = abs(value - printed) <= 0.5 * 10**(-decimals) + 1e-9
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label:62s} computed {value:+.{decimals + 3}f}  printed {printed:+.{decimals}f}")


def check_sci(label, value, printed, sig):
    """Compare in scientific notation with sig significant figures."""
    ok = float(f"{value:.{sig - 1}e}") == printed
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {label:62s} computed {value:.{sig + 1}e}  printed {printed:.{sig - 1}e}")


def check_true(label, condition, detail=''):
    results.append(bool(condition))
    print(f"{'PASS' if condition else 'FAIL'}  {label:62s} {detail}")


def note(label, value, printed, tol, reason):
    ok = abs(value - printed) <= tol
    results.append(ok)
    print(f"NOTE  {label:62s} computed {value:+.4f}  printed {printed:+.4f}  (within {tol}: {reason})")


fl = astg.load_flybys()
four = astg.anomalous_fit(fl)
lp = law.parameters()

# Section 1
check('kappa_A (1e-6)', astg.KAPPA_A * 1e6, 3.099, 3)
check('Sec. 1 L (m)', lp['L'], 17.3, 1)
check('Sec. 1 sigma L (m)', lp['sigma_L'], 2.6, 1)
check('Sec. 1 lambda1 (1e3)', four['lam'] / 1e3, 3.902, 3)
check('Sec. 1 sigma lambda1 (1e3)', four['se'] / 1e3, 0.576, 3)
check('Sec. 1 intrinsic scatter f', lp['f'], 0.58, 2)
check('Sec. 1 f 68% low', lp['f_ci'][0], 0.40, 2)
check('Sec. 1 f 68% high', lp['f_ci'][1], 0.95, 2)
check('Sec. 1 relative uncertainty of L (%)', lp['u'] * 100, 15, 0)

# Table 1 and Section 2.2
t = totals()
for lab, val, pr in (('axial min', t['ax'][0], 9.5), ('axial max', t['ax'][1], 14.8), ('broadside min', t['tr'][0], 10.9),
                     ('broadside max', t['tr'][1], 16.1)):
    check(f'Table 1 total {lab} (m^2)', val, pr, 1)
g = geometry(); hs, rho_h = density_profile()
cases = drag_cases(g, hs, rho_h)
check('Sec. 2.2 alpha at perigee (deg)', g['alpha_perigee'], 56.0, 1)
check('Sec. 2.2 alpha over 90% of the drag, low (deg)', cases['central']['alpha90'][0], 52.7, 1)
check('Sec. 2.2 alpha over 90% of the drag, high (deg)', cases['central']['alpha90'][1], 59.2, 1)
check('Sec. 2.2 projected area at perigee, low (m^2)', cases['lower']['area'], 14.3, 1)
check('Sec. 2.2 projected area at perigee, high (m^2)', cases['upper']['area'], 21.6, 1)
check_true('Sec. 2.2 areas close to the largest value at any angle',
           cases['lower']['area'] / largest_area(t['ax'][0], t['tr'][0]) > 0.98 and cases['upper']['area'] / largest_area(t['ax'][1], t['tr'][1]) > 0.98,
           f"{cases['lower']['area'] / largest_area(t['ax'][0], t['tr'][0]):.3f}, {cases['upper']['area'] / largest_area(t['ax'][1], t['tr'][1]):.3f} of the largest")
check('Sec. 2.2 pointing error of 5 deg, at most (%)', pointing_sensitivity(g, hs, rho_h) * 100, 1.6, 1)
check('Sec. 2.2 4.8 m dish end-on (m^2)', hga_disc_area(), 18.1, 1)
check('Fig. 1 caption, deployed HGA at alpha (m^2)', hga_disc_area() * np.cos(np.radians(g['alpha_perigee'])), 10.1, 1)

# Sections 2.1 and 2.3
r = residual(cases)
check('Sec. 2.1 measured change at perigee (mm/s)', r['measured'], -5.04, 2)
check('Sec. 2.1 its uncertainty (mm/s)', r['sigma_measured'], 0.63, 2)
check_sci('Sec. 2.3 density at closest approach (kg/m^3)', rho_h[0], 3.12e-11, 3)
check('Sec. 2.3 relative speed at perigee (km/s)', g['vr_perigee'], 14.45, 2)
check('Sec. 2.3 inertial perigee speed (km/s)', g['vp'], 14.08, 2)
check('Sec. 2.3 rp (Mm)', g['rp'] / 1e3, 6.674, 3)
check('Sec. 2.3 eps', g['ecc'], 2.319, 3)
u = unit_impulse(g, hs, rho_h)
check('Sec. 2.3 Eq. (4) for C_D A/m = 1 m^2/kg (mm/s)', -u['k_rot'], -429.7, 1)
check('Sec. 2.3 local scale height (km)', u['H'], 52.4, 1)
check('Sec. 2.3 single exponential, % less (inertial)', (1 - u['l_exp'] / u['l_eff']) * 100, 4.5, 1)
check('Sec. 2.3 single exponential, % less (relative speed)', (1 - u['k_exp_rot'] / u['k_rot']) * 100, 4.5, 1)

# Table 2
for name, area, cda, dv in (('lower', 14.3, 0.0115, -4.94), ('central', 18.0, 0.0158, -6.81), ('upper', 21.6, 0.0208, -8.93)):
    check(f'Table 2 {name} area (m^2)', cases[name]['area'], area, 1)
    check(f'Table 2 {name} C_D A/m (m^2/kg)', cases[name]['cda_m'], cda, 4)
    check(f'Table 2 {name} drag impulse (mm/s)', cases[name]['dv'], dv, 2)

# Sections 2.3 (drag uncertainty) and 2.4
check('Sec. 2.3 drag impulse with a 15% density error (mm/s)', r['central'], -6.81, 2)
check('Sec. 2.3 its uncertainty (mm/s)', r['sigma_drag'], 2.24, 2)
check('Sec. 2.4 residual (mm/s)', r['residual'], 1.76, 2)
check('Sec. 2.4 its uncertainty (mm/s)', r['sigma_residual'], 2.33, 2)
check('Sec. 2.4 law (mm/s)', r['law'], -1.87, 2)
check('Sec. 2.4 its uncertainty (mm/s)', r['sigma_law'], 1.12, 2)
check('Sec. 2.4 dcos', r['dcos'], -0.1699, 4)
check('Sec. 2.4 deviation from the law (sigma)', r['z_law'], 1.4, 1)
check('Sec. 2.4 deviation from zero (sigma)', r['z_zero'], 0.8, 1)
check('Sec. 2.4 uniform reading: residual uncertainty (mm/s)', r['sigma_uniform'], 1.66, 2)
check('Sec. 2.4 uniform reading: from the law (sigma)', r['z_law_uniform'], 1.8, 1)
check('Sec. 2.4 uniform reading: from zero (sigma)', r['z_zero_uniform'], 1.1, 1)
TG = {0.0: ((-4.94, -8.93), 2.09, (-0.11, 3.88), 1.5, 0.8), 0.15: ((-4.20, -10.27), 2.33, (-0.85, 5.22), 1.4, 0.8),
      0.30: ((-3.46, -11.61), 2.92, (-1.59, 6.56), 1.2, 0.6)}
for e, (dr, sres, rr, zl, zz) in TG.items():
    d = r['by_density'][e]; lab = f"Table gal density error {e * 100:.0f}%"
    check(f'{lab} drag range low (mm/s)', d['drag_range'][0], dr[0], 2)
    check(f'{lab} drag range high (mm/s)', d['drag_range'][1], dr[1], 2)
    check(f'{lab} residual uncertainty (mm/s)', d['sigma_residual'], sres, 2)
    check(f'{lab} residual range low (mm/s)', d['residual_range'][0], rr[0], 2)
    check(f'{lab} residual range high (mm/s)', d['residual_range'][1], rr[1], 2)
    check(f'{lab} from the law (sigma)', d['z_law'], zl, 1)
    check(f'{lab} from zero (sigma)', d['z_zero'], zz, 1)
check('Sec. 2.4 lowest drag share of the measured change, 15% (%)', r['by_density'][0.15]['lowest_drag_share'] * 100, 83, 0)
check('Sec. 2.4 lowest drag share of the measured change, 30% (%)', r['by_density'][0.30]['lowest_drag_share'] * 100, 69, 0)
check('Sec. 2.4 Anderson drag at perigee (mm/s)', r['anderson_drag_perigee'], 2.14, 2)
check('Sec. 2.4 forward estimate / Anderson estimate ("about three")', r['forward_over_anderson'], 3, 0)
check('Sec. 2.4 drag range spans (mm/s)', r['drag_span'], 4.0, 1)
check_true('Sec. 2.4 span more than twice the predicted signal', r['drag_span'] > 2 * abs(r['law']), f"{r['drag_span']:.2f} > {2 * abs(r['law']):.2f}")

# Section 3 and Table 3
rows3, pred_c, s_pred_c, _ = table3(fl)
check('Sec. 3 law for Cassini (mm/s)', pred_c, -0.137, 3)
check('Sec. 3 its uncertainty (mm/s)', s_pred_c, 0.082, 3)
check('Sec. 3 Cassini dcos', astg.derived(fl['Cassini'])['dcos'], -0.0215, 4)
for row, dvp, sd, z, L, sL in ((rows3[0], -1.683, 0.842, 1.8, 17.3, 2.6), (rows3[1], -0.42, 0.42, 0.7, 17.3, 2.2)):
    src = row['source'].split()[0]
    check(f'Table 3 {src} dVp (mm/s)', row['dvp'], dvp, 3 if src == 'Anderson' else 2)
    check(f'Table 3 {src} sigma (mm/s)', row['sigma_dvp'], sd, 3 if src == 'Anderson' else 2)
    check(f'Table 3 {src} deviation (sigma)', row['deviation'], z, 1)
    check(f'Table 3 {src} L refit (m)', row['L'], L, 1)
    check(f'Table 3 {src} sigma L (m)', row['sigma_L'], sL, 1)
check('Sec. 3 Jouannic dVinf scaled to perigee (mm/s)', rows3[1]['dvp_scaled'], -0.42, 2)
check('Sec. 3 length moves by (%)', abs(rows3[1]['L'] / rows3[0]['L'] - 1) * 100, 0.14, 2)
check_sci('Sec. 3 Cassini leverage', four['leverage'][astg.ANOMALOUS.index('Cassini')], 1.5e-4, 2)

# Section 4 and Table 4
j = juno(fl); d = j['d']
check('Sec. 1 / 4 Juno with the scatter (sigma)', j['z_adopted'], 1.6, 1)
check('Table 4 rp (Mm)', d['rp'] / 1e6, 6.933, 3)
check('Table 4 Vp (km/s)', d['vp'] / 1e3, 14.931, 3)
check('Table 4 eps', d['eps'], 2.877, 3)
check('Table 4 dcos', d['dcos'], 0.1977, 4)
check('Table 4 S', j['S'], 0.881, 3)
check('Eq. (5) law (mm/s)', j['prediction'], 1.90, 2)
check('Eq. (5) its uncertainty (mm/s)', j['sigma'], 1.14, 2)
check('Sec. 4 uncertainty from L (mm/s)', j['sigma_from_L'], 0.28, 2)
check('Sec. 4 factor over the adopted uncertainty', j['factor'], 9.5, 1)
check('Sec. 4 deviation without the scatter (sigma)', j['z_no_scatter'], 5.5, 1)
check('Sec. 4 deviation at f = 0.40 (sigma)', j['z_f_range'][0], 2.3, 1)
check('Sec. 4 deviation at f = 0.95 (sigma)', j['z_f_range'][1], 1.0, 1)
check('Sec. 4 u', j['u'], 0.148, 3)
check('Sec. 4 ceiling 1/sqrt(f^2 + u^2)', j['ceiling'], 1.67, 2)
check('Sec. 4 null population under the law mixture', j['null_membership_law'], 0.95, 2)
check('Sec. 5 membership probability in the law population', 1 - j['null_membership_law'], 0.05, 2)
check_true('Sec. 4 both mixtures place Juno among the nulls', j['null_membership_law'] > 0.5 and j['null_membership_anderson'] > 0.5,
           f"{j['null_membership_law']:.2f} and {j['null_membership_anderson']:.2f}")
check('Sec. 4 Anderson relation at infinity (mm/s)', j['anderson_inf'], 6.37, 2)
check('Sec. 4 Anderson relation at perigee (mm/s)', j['anderson_p'], 4.43, 2)

# Section 4.1 and Table 5
jd, xp = perigee_state()
check_true('Sec. 4.1 partials agree with finite differences', check_partials(xp, jd) < 1e-6)
T5 = [(8613, 0.0057, 0.017), (8522, 0.0063, 0.019), (8282, 0.0064, 0.019), (2853, 0.0089, 0.027), (14373, 0.0045, 0.014),
      (8613, 0.0028, 0.0085), (8613, 0.0114, 0.034), (8613, 0.0063, 0.019), (8282, 0.0156, 0.047)]
rows5 = table5(xp, jd)
for row, (n, s1, s3) in zip(rows5, T5):
    check(f"Table 5 {row['case'][:34]} observations", row['n_obs'], n, 0)
    check(f"Table 5 {row['case'][:34]} 1 sigma (mm/s)", row['sigma'], s1, 4)
    check(f"Table 5 {row['case'][:34]} 3 sigma (mm/s)", row['three_sigma'], s3, 4 if s3 < 0.01 else 3)
worst = rows5[-1]['sigma']
check('Sec. 4.1 most pessimistic case (mm/s)', worst, 0.016, 3)
check_true('Sec. 4.1 0.05 mm/s detected at 3 sigma in every case', max(r5['three_sigma'] for r5 in rows5) < 0.05,
           f"largest 3 sigma {max(r5['three_sigma'] for r5 in rows5):.4f}")
check_true('Sec. 4.1 0.200 mm/s exceeds the pessimistic case tenfold', SIGMA_ADOPTED / worst > 10, f"ratio {SIGMA_ADOPTED / worst:.1f}")
check('Abstract, detectable change at 3 sigma (mm/s)', rows5[0]['three_sigma'], 0.02, 2)
check('Sec. 4.1 deviation at the adopted uncertainty (sigma)', j['z_adopted'], 1.64, 2)
check('Sec. 4.1 deviation at the 1-sigma baseline limit (sigma)', z_at(rows5[0]['sigma'], j), 1.67, 2)
check('Sec. 4.1 without the scatter at the adopted uncertainty (sigma)', j['z_no_scatter'], 5.5, 1)
check('Sec. 4.1 without the scatter at the baseline limit (sigma)', z_at(rows5[0]['sigma'], j, f=0.0), 6.8, 1)
check('Sec. 8 detectable at 3 sigma (mm/s)', rows5[0]['three_sigma'], 0.02, 2)

# Section 5
check('Sec. 5 required suppression (mm/s)', j['required_suppression'], 1.70, 2)
tt = two_term_fit(fl)
check('Sec. 5.1 L_a (m)', tt['La'], 18.2, 1)
check('Sec. 5.1 sigma L_a (m)', tt['se_a'], 11.1, 1)
check('Sec. 5.1 L_b (m)', tt['Lb'], -0.4, 1)
check('Sec. 5.1 sigma L_b (m)', tt['se_b'], 4.7, 1)
check('Sec. 5.1 correlation', tt['corr'], -0.96, 2)
check('Sec. 5.1 R^2 about the origin, two terms', tt['r2'], 0.939, 3)
check('Sec. 5.1 R^2 about the origin, single term', tt['r2_single'], 0.939, 3)
check('Sec. 5.1 Juno -S', -tt['juno_S'], -0.881, 3)
check('Sec. 5.1 / Table 6 two-term Juno prediction (mm/s)', tt['juno'], 2.19, 2)
check('Sec. 5.1 / Table 6 its uncertainty (mm/s)', tt['sigma_juno'], 3.47, 2)
check('Sec. 5.1 L_b that cancels the prediction (m)', tt['Lb_cancel'], 4.1, 1)
check('Sec. 5.1 its distance from the fitted value (sigma)', tt['Lb_cancel_sigma'], 0.96, 2)
l2 = multipole_l2(j['prediction'])
check('Sec. 5.2 lambda_12 / lambda_11', l2['ratio'], -0.08, 2)
check_sci('Sec. 5.2 GM / (rp c0^2) at a typical perigee', l2['intrinsic'], 6e-10, 1)
check_true('Table 6 l = 2 multipole of order 1e-10 mm/s', round(np.log10(l2['effect'])) == -10, f"{l2['effect']:.2e}")
sh = shadow(); th = thermal(sh['duration']); srp = srp_lost(sh)
check('Sec. 5.3 shadow entry before perigee (min)', -sh['t_in'] / 60, 1.9, 1)
note('Sec. 5.3 shadow exit after perigee (min)', sh['t_out'] / 60, 17.9, 0.1, 'shadow 3 s shorter here than in the paper')
note('Sec. 5.3 time in shadow (min)', sh['duration'] / 60, 19.8, 0.1, 'shadow 3 s shorter here than in the paper')
note('Sec. 5.3 time in shadow (s)', sh['duration'], 1185, 5, 'shadow 3 s shorter here than in the paper')
note('Sec. 5.3 altitude at entry (km)', sh['alt_in'], 708, 5, 'two-body arc from the Horizons perigee state')
note('Sec. 5.3 altitude at exit (km)', sh['alt_out'], 8706, 50, 'two-body arc from the Horizons perigee state')
check('Sec. 5.3 absorbed power (kW)', th['power'] / 1e3, 73.5, 1)
check('Sec. 5.3 flyby mass (kg)', 3625 - 752, 2873, 0)
check('Sec. 5.3 Eq. (7) thermal recoil (mm/s)', th['dv'], 0.101, 3)
check('Sec. 5.3 factor short of the required suppression', j['required_suppression'] / th['dv'], 17, 0)
check('Sec. 5.3 asymmetry, dT = 5 K (mm/s)', th['asymmetry'][0], 0.002, 3)
check('Sec. 5.3 asymmetry, dT = 20 K (mm/s)', th['asymmetry'][1], 0.008, 3)
check_sci('Sec. 5.3 solar pressure, low (m/s^2)', srp['acc'][0], 1.2e-7, 2)
check_sci('Sec. 5.3 solar pressure, high (m/s^2)', srp['acc'][1], 1.8e-7, 2)
note('Sec. 5.3 solar pressure lost in the shadow, low (mm/s)', srp['dvp'][0], -0.087, 0.0015, 'shadow 3 s shorter here than in the paper')
note('Sec. 5.3 solar pressure lost in the shadow, high (mm/s)', srp['dvp'][1], -0.129, 0.0015, 'shadow 3 s shorter here than in the paper')
check('Sec. 5.3 solar pressure, times short, low', j['required_suppression'] / abs(srp['dvp'][1]), 13, 0)
check('Sec. 5.3 solar pressure, times short, high', j['required_suppression'] / abs(srp['dvp'][0]), 20, 0)
S_e, ratios = spin_ratios()
check_sci('Sec. 5.4 Earth specific spin angular momentum (m^2/s)', S_e, 9.79e8, 3)
check_sci('Sec. 5.4 Juno spin ratio', ratios['Juno'], 9e-9, 1)
check_sci('Sec. 5.4 Galileo spin ratio', ratios['Galileo'], 7e-10, 1)
jd_ = juno_drag()
check('Sec. 5.5 perigee latitude (deg S)', -jd_['perigee']['lat'], 34.4, 1)
check('Sec. 5.5 perigee longitude (deg E)', jd_['perigee']['lon'], 33.7, 1)
check_sci('Sec. 5.5 density at 561.5 km (kg/m^3)', jd_['rho_p'], 2.00e-13, 3)
check('Sec. 5.5 drag impulse (mm/s)', jd_['dv'], 0.132, 3)
check('Sec. 5.5 co-rotation lowers the impulse by (%)', (1 - jd_['dv'] / jd_['dv_inertial']) * 100, 4.5, 1)
check('Sec. 5.5 local scale height (km)', jd_['H'], 62.8, 1)
check('Sec. 5.5 single exponential, % less', (1 - jd_['exp_relative'] / jd_['dv']) * 100, 5, 0)
check('Sec. 5.5 drag, factor short of the required suppression', j['required_suppression'] / jd_['dv'], 13, 0)
check('Sec. 5.5 with a 30% density error, factor short', j['required_suppression'] / (1.3 * jd_['dv']), 10, 0)
rel = sum(IORIO_2014.values())
check('Sec. 5.6 Iorio (2014) terms summed (mm/s)', rel, 0.026, 3)
check('Sec. 5.6 factor short', j['required_suppression'] / rel, 65, 0)
rows6, pred6, need6 = table6()
v6 = {name: val for name, kind, val in rows6}
check_true('Table 6 spacecraft spin of order 1e-8 mm/s', round(np.log10(v6['Spacecraft spin'])) == -8, f"{v6['Spacecraft spin']:.2e}")
orders = {n: np.log10(need6 / (max(v) if isinstance(v, tuple) else v)) for n, k, v in rows6 if k == 'suppression'}
check('Table 6 l = 2 multipole, orders of magnitude short', orders['l = 2 multipole'], 10, 0)
check('Sec. 5.4 / Table 6 spacecraft spin, orders of magnitude short', orders['Spacecraft spin'], 8, 0)
external = [orders[n] for n in ('Eclipse thermal recoil', 'Solar pressure lost in shadow', 'Atmospheric drag', 'Relativistic and classical', 'Spacecraft spin')]
check('Sec. 5.7 external mechanisms, fewest orders short', min(external), 1, 0)
check('Sec. 5.7 external mechanisms, most orders short', max(external), 8, 0)
check_true('Sec. 8 six physical mechanisms short by a factor of 10 or more',
           all(need6 / (max(v) if isinstance(v, tuple) else v) >= 9.95 for n, k, v in rows6 if k == 'suppression'))

# Section 6, Tables 7, 8, nulls and 9
T7S = {'Galileo I': -0.778, 'Galileo II': -0.648, 'NEAR': -1.305, 'Cassini': -0.311, 'Rosetta I': -0.612, 'MESSENGER': -0.007,
       'Rosetta II': 0.131, 'EPOXI I': 0.200, 'EPOXI II': 1.193, 'Rosetta III': 0.730, 'EPOXI III': -1.038, 'Juno': 0.881}
for row in sr.table7(fl):
    check(f"Table 7 {row['spacecraft']} S", row['S'], T7S[row['spacecraft']], 3)
T8 = {'date': (5, [], 0.0013, 0.0083), 'hemispheric': (6, ['EPOXI III'], 0.0076, 0.033), 'altitude': (6, ['Juno'], 0.0076, 0.033),
      'S<0': (7, ['MESSENGER', 'EPOXI III'], 0.027, 0.083)}
for row in sr.table8(fl):
    size, exc, p12, p10 = T8[row['rule']]; lab = sr.LABELS[row['rule']]
    check_true(f'Table 8 {lab}: class size {size}', row['size'] == size, str(row['size']))
    check_true(f'Table 8 {lab}: exceptions', sorted(row['exceptions']) == sorted(exc) and sorted(row['exceptions10']) == sorted(exc),
               ', '.join(row['exceptions']) or 'None')
    check(f'Table 8 {lab}: p (5 of 12)', row['p12'], p12, 4 if p12 < 0.01 else 3)
    check(f'Table 8 {lab}: p (3 of 10)', row['p10'], p10, 4 if p10 < 0.01 else 3)
le = sr.look_elsewhere(fl)
check('Sec. 6.1 family of classes, 12 encounters', le['5 of 12']['classes'], 84, 0)
check('Sec. 6.1 look-elsewhere probability, 5 of 12', le['5 of 12']['p'], 0.009, 3)
check('Sec. 6.1 family of classes, 10 encounters', le['3 of 10']['classes'], 72, 0)
check('Sec. 6.1 look-elsewhere probability, 3 of 10', le['3 of 10']['p'], 0.058, 3)
check('Sec. 8 look-elsewhere probability, 3 of 10 ("0.06" in the abstract)', le['3 of 10']['p'], 0.06, 2)
check_true('Sec. 6.1 the date rule contains the detections exactly', le['5 of 12']['date_contains'] and le['3 of 10']['date_contains'])
rows_n, chi = sr.table_nulls(fl)
TN = {'MESSENGER': (1.3, 1.8, 1.8, 1.8, 1.3), 'Rosetta II': (1.1, None, None, None, None), 'Rosetta III': (1.4, None, None, None, None),
      'Juno': (1.6, None, None, 1.6, None), 'EPOXI I': (0.7, None, None, None, None), 'EPOXI II': (1.4, None, None, None, None),
      'EPOXI III': (1.6, None, 1.6, None, 1.6)}
for row in rows_n:
    vals = TN[row['spacecraft']]
    for key, v in zip(['alone'] + sr.RULES, vals):
        if v is None:
            check_true(f"Table nulls {row['spacecraft']} {key}: dash (predicted null, within 0.05 sigma)", not row.get(key + '_inside', False) and row[key] < 0.05,
                       f"{row[key]:.3f}")
        else:
            check(f"Table nulls {row['spacecraft']} {key}", row[key], v, 1)
for key, v in zip(['alone'] + sr.RULES, (12.6, 3.2, 5.6, 5.8, 4.3)):
    check(f'Table nulls chi^2 {key}', chi[key], v, 1)
T9 = {'Law alone': (2, 0.0, 7.7, 1.33), 'Law, date before mid-2005': (3, 11.4, 19.2, 0.52), 'Law, both declinations negative': (3, 6.9, 14.8, 0.78),
      'Law, perigee below 2000 km': (3, 5.5, 14.6, 0.81), 'Law, S < 0': (3, 5.5, 12.5, 0.90), 'Power law': (4, 3.1, None, 0.63),
      'Law, selection mixture': (3, 0.8, 14.9, 0.73), 'Anderson relation alone': (2, -7.5, None, 1.17),
      'Anderson relation, date before mid-2005': (3, 27.0, None, 0.066), 'Anderson relation, selection mixture': (3, 13.4, None, 0.067)}
t9 = {r9['model']: r9 for r9 in sr.table9()}
for name, (k, gain, L, f) in T9.items():
    r9 = t9[name]
    check_true(f'Table 9 {name}: k = {k}', r9['k'] == k, str(r9['k']))
    check(f'Table 9 {name}: dAICc', r9['gain'], gain, 1)
    if L is not None:
        check(f'Table 9 {name}: L (m)', r9['coef'], L, 1)
    check(f'Table 9 {name}: f', r9['f'], f, 3 if f < 0.1 else 2)
check('Table 9 caption: law mixture w', t9['Law, selection mixture']['w'], 0.45, 2)
check('Table 9 caption: Anderson mixture w', t9['Anderson relation, selection mixture']['w'], 0.34, 2)
law_rules = [t9[n]['gain'] for n in T9 if n.startswith('Law, ') and 'mixture' not in n]
check('Sec. 6.2 every rule improves on the law alone by at least', min(law_rules), 5.5, 1)
date = t9['Law, date before mid-2005']['gain']
check('Sec. 6.2 date rule over the other rules by at least', date - max(g for g in law_rules if g != date), 4.5, 1)
check('Sec. 6.2 date rule over the power law', date - t9['Power law']['gain'], 8.3, 1)
check('Sec. 6.2 Anderson with the date rule over the law with the date rule',
      t9['Anderson relation, date before mid-2005']['gain'] - date, 15.6, 1)
and_rules = [t9[f'Anderson relation, {lk.RULE_LABELS[rl]}']['gain'] for rl in ('hemispheric', 'altitude', 'S<0')]
check('Sec. 6.2 Anderson under the other three rules, low', min(and_rules), 9.3, 1)
check('Sec. 6.2 Anderson under the other three rules, high', max(and_rules), 10.2, 1)
law_shift, and_shift = sr.cassini_revised_shift(fl)
check_true('Sec. 6.2 revised Cassini value changes the law margins by less than 0.3', law_shift < 0.3, f"{law_shift:.2f}")
print(f"INFO  the revised Cassini value changes the Anderson rows of Table 9 by up to {and_shift:.2f} (the text speaks of the margins of the law)")
mx = {rel: lk.fit(lk.Record(fl), rel, 'mixture') for rel in ('law', 'anderson')}
rc = lk.Record(fl); mem = lk.membership(rc, mx['anderson']['pred'], mx['anderson']['f'], mx['anderson']['w'])
for k in ('Galileo I', 'NEAR', 'Rosetta I'):
    check(f'Sec. 6.2 Anderson mixture membership {k}', mem[rc.names.index(k)], 1.00, 2)
check('Sec. 6.2 Anderson mixture membership Cassini', mem[rc.names.index('Cassini')], 0.70, 2)
check('Sec. 6.2 Anderson mixture scatter (%)', mx['anderson']['f'] * 100, 7, 0)
check('Sec. 6.2 law mixture scatter (%)', mx['law']['f'] * 100, 73, 0)
pw = lk.fit_power(rc); pj = pw['pred'][rc.names.index('Juno')]
check('Sec. 6.2 power law at Juno (mm/s)', pj, 3.05, 2)
check('Sec. 6.2 its distance from the null (sigma)', pj / np.hypot(0.2, pw['f'] * pj), 1.6, 1)
rows15, _ = sr.since_2015(fl); low = [x for x in rows15 if x['hp_km'] < 2000]
check_true('Sec. 6.2 five later flybys below 2000 km', len(low) == 5, ', '.join(x['encounter'] for x in low))
check('Sec. 6.2 law at them, smallest magnitude (mm/s)', min(abs(x['law']) for x in low), 0.8, 1)
check('Sec. 6.2 law at them, largest magnitude (mm/s)', max(abs(x['law']) for x in low), 5.6, 1)
check('Sec. 6.2 power law at them, smallest magnitude (mm/s)', min(abs(x['power']) for x in low), 1.0, 1)
check('Sec. 6.2 power law at them, largest magnitude (mm/s)', max(abs(x['power']) for x in low), 4.9, 1)
e3, _ = law.predict(fl['EPOXI III'])
check('Sec. 6.2 EPOXI III perigee altitude (km)', fl['EPOXI III']['hp_km'], 30488, 0)
check('Sec. 6.2 EPOXI III law (mm/s)', e3, -0.49, 2)
check('Sec. 6.2 EPOXI III with the scatter (sigma)', law.deviation(0, 0.1, e3), 1.6, 1)
check('Sec. 6.2 EPOXI III without (sigma)', law.deviation(0, 0.1, e3, f=0.0), 4.0, 1)
h = rows15[0]
check('Sec. 6.2 Hayabusa2 2015 perigee (km)', h['hp_km'], 3148, 0)
check('Sec. 6.2 Hayabusa2 2015 delta_in (deg)', h['delta_in_deg'], -15.9, 1)
check('Sec. 6.2 Hayabusa2 2015 delta_out (deg)', h['delta_out_deg'], -52.6, 1)
check('Sec. 6.2 Hayabusa2 2015 law (mm/s)', h['law'], 2.77, 2)
check('Sec. 6.2 Hayabusa2 2015 law uncertainty (mm/s)', h['s_law'], 1.66, 2)
check('Sec. 6.2 Hayabusa2 2015 Anderson (mm/s)', h['anderson'], 1.21, 2)

# Section 7, Tables 10 and 11
f4, f5, ml, f_ls, gg = refit(fl, r)
for lab, f, L, sL, tv, pv, r2 in (('four', f4, 17.3, 2.6, 6.77, 0.0066, 0.939), ('five', f5, 15.6, 4.1, 3.86, 0.018, 0.789)):
    check(f'Table 10 {lab} encounters L (m)', astg.length(f['lam']), L, 1)
    check(f'Table 10 {lab} encounters sigma L (m)', astg.length(f['se']), sL, 1)
    check(f'Table 10 {lab} encounters t', f['t'], tv, 2)
    check(f'Table 10 {lab} encounters p', f['p'], pv, 4 if lab == 'four' else 3)
    check(f'Table 10 {lab} encounters R^2', f['r2_origin'], r2, 3)
check('Eq. (8) L (m)', ml['coef'], 16.9, 1)
check('Eq. (8) 68% low (m)', ml['ci68'][0], 10.1, 1)
check('Eq. (8) 68% high (m)', ml['ci68'][1], 23.0, 1)
check('Eq. (8) f', ml['f'], 0.61, 2)
check('Sec. 7 scatter at the least-squares length', f_ls, 0.68, 2)
L4, L5 = astg.length(f4['lam']), astg.length(f5['lam'])
check('Sec. 7 least-squares length moves by (%)', abs(L5 / L4 - 1) * 100, 9.6, 1)
check('Sec. 7 in units of the original uncertainty (sigma)', abs(L5 - L4) / astg.length(f4['se']), 0.65, 2)
T11 = {'Galileo II': ((-2.90, 0.70), (1.76, 2.33), 0.8, 1.4), 'Cassini': ((-1.683, 0.842), (-0.42, 0.42), 1.8, 0.7),
       'Juno': ((0.0, 0.200), (0.0, 0.200), 1.6, 0.0)}
for row in table11(fl, gg):
    k = row['encounter']; (bv, bs), (av, as_), zb, za = T11[k]
    dec = 3 if k in ('Cassini', 'Juno') else 2
    check(f'Table 11 {k} before', row['before'][0], bv, dec); check(f'Table 11 {k} before sigma', row['before'][1], bs, dec)
    check(f'Table 11 {k} after', row['after'][0], av, 2 if k != 'Juno' else 3)
    check(f'Table 11 {k} after sigma', row['after'][1], as_, 2 if k != 'Juno' else 3)
    check(f'Table 11 {k} deviation before (sigma)', row['z_before'], zb, 1)
    check(f'Table 11 {k} deviation after (sigma)', row['z_after'], za, 1)

# Appendix A
a = appendix_a()
check('App. A rp (1e6 m)', a['rp'] / 1e6, 6.9325, 4)
check('App. A Vinf^2 (1e8 m^2/s^2)', a['vinf2'] / 1e8, 1.07931, 5)
check('App. A 2GM/rp (1e8 m^2/s^2)', a['grav'] / 1e8, 1.14995, 5)
check('App. A Vp^2 (1e8 m^2/s^2)', a['vp2'] / 1e8, 2.22926, 5)
check('App. A Vp (km/s)', a['vp'] / 1e3, 14.931, 3)
check('App. A eps - 1', a['eps_minus_1'], 1.877, 3)
check('App. A cos 14.17', a['cos_in'], 0.96957, 5)
check('App. A cos 39.48', a['cos_out'], 0.77185, 5)
check('App. A dcos', a['dcos'], 0.1977, 4)
check('App. A Eq. (A3) with L = 17.31 m (mm/s)', a['dvp'], 1.90, 2)

# Appendix C
c = appendix_c(g, hs, rho_h)
check_sci('App. C density over latitude and local time, min (kg/m^3)', c['rho_min'], 1.72e-11, 3)
check_sci('App. C density over latitude and local time, max (kg/m^3)', c['rho_max'], 3.43e-11, 3)
check('App. C density along the arc changes the impulse by (%)', (c['arc_ratio'] - 1) * 100, -0.4, 1)
check('App. C grid points', c['n_points'], 40001, 0)
check_true('App. C arc above 1200 km below one part in 1e4', c['above_top'] < 1e-4, f"{c['above_top']:.1e}")
check_true('App. C halving the grid below one part in 1e6', c['grid_halving'] < 1e-6, f"{c['grid_halving']:.1e}")

n_fail = results.count(False)
print(f"\n{len(results) - n_fail} of {len(results)} checks pass")
sys.exit(1 if n_fail else 0)
