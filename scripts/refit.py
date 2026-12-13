"""Refit with the corrected encounters (Section 7, Eq. 8, Tables 10 and 11, Appendix B).

Galileo II enters at its drag-corrected residual (galileo_drag.py, +1.76 +- 2.33 mm/s) and Cassini at the value of
Jouannic et al. (2015), -0.42 +- 0.42 mm/s.
  Eq. (8)   maximum likelihood on the five encounters with a fractional intrinsic scatter (likelihood.py), with the
            68% profile interval of L
  Table 10  ordinary least squares through the origin on the four anomalous encounters and on the five, and the
            maximum-likelihood fit; the scatter at the least-squares length
  Table 11  the three treated encounters before and after correction, compared with the law at L = 17.3 m and its
            intrinsic scatter both times; Juno after correction under the date, hemispheric or S < 0 rule"""
import numpy as np
import astg
import law
import likelihood as lk
from galileo_drag import residual
from cassini_refit import JOUANNIC
from juno_prediction import juno, SIGMA_ADOPTED

FIVE = astg.ANOMALOUS + ['Galileo II']


def refit(fl=None, g=None):
    fl = fl or astg.load_flybys()
    g = g or residual()
    four = astg.anomalous_fit(fl)
    five = astg.anomalous_fit(fl, dvp_override={'Cassini': JOUANNIC['dvp'], 'Galileo II': g['residual']}, names=FIVE)
    r5 = lk.Record(fl, FIVE, override={'Cassini': (JOUANNIC['dvp'], JOUANNIC['sigma_dvp']),
                                       'Galileo II': (g['residual'], g['sigma_residual'])})
    ml = lk.fit(r5, 'law', 'alone')
    ml['ci68'] = lk.interval(lambda c: lk.fit(r5, 'law', 'alone', coef=c), ml['coef'], ml['lnl'], 1.0, 60.0, 1.0)
    f_ls = lk.fit(r5, 'law', 'alone', coef=astg.length(five['lam']))['f']
    return four, five, ml, f_ls, g


def table11(fl=None, g=None):
    fl = fl or astg.load_flybys(); g = g or residual()
    gal, _ = law.predict(fl['Galileo II']); cas, _ = law.predict(fl['Cassini']); c = fl['Cassini']; j = juno(fl)
    return [dict(encounter='Galileo II', before=(fl['Galileo II']['dVp_mm_s'], fl['Galileo II']['sigma_dVp_mm_s']),
                 after=(g['residual'], g['sigma_residual']),
                 z_before=law.deviation(fl['Galileo II']['dVp_mm_s'], fl['Galileo II']['sigma_dVp_mm_s'], gal),
                 z_after=law.deviation(g['residual'], g['sigma_residual'], gal)),
            dict(encounter='Cassini', before=(c['dVp_mm_s'], c['sigma_dVp_mm_s']), after=(JOUANNIC['dvp'], JOUANNIC['sigma_dvp']),
                 z_before=law.deviation(c['dVp_mm_s'], c['sigma_dVp_mm_s'], cas),
                 z_after=law.deviation(JOUANNIC['dvp'], JOUANNIC['sigma_dvp'], cas)),
            dict(encounter='Juno', before=(0.0, SIGMA_ADOPTED), after=(0.0, SIGMA_ADOPTED), z_before=j['z_adopted'], z_after=0.0)]


if __name__ == '__main__':
    four, five, ml, f_ls, g = refit()
    print('Table 10. Determinations of the length')
    for name, f in (('Four anomalous encounters', four), ('With corrected Galileo II and Cassini', five)):
        print(f"  {name:38s} n = {f['dof'] + 1}  L = {astg.length(f['lam']):.2f} +- {astg.length(f['se']):.2f} m  "
              f"t = {f['t']:.2f}  p = {f['p']:.4f}  R^2 = {f['r2_origin']:.3f}")
    print(f"  The same, maximum likelihood                n = 5  L = {ml['coef']:.2f} m (68% {ml['ci68'][0]:.1f} to {ml['ci68'][1]:.1f}), f = {ml['f']:.3f}")
    L4, L5 = astg.length(four['lam']), astg.length(five['lam'])
    print(f"\n  scatter at the least-squares length f = {f_ls:.3f}; the least-squares length moves by {abs(L5 / L4 - 1) * 100:.1f}%, "
          f"or {abs(L5 - L4) / astg.length(four['se']):.2f} sigma of the original uncertainty")
    print('\nTable 11. The three treated encounters before and after correction (mm/s; deviations in sigma)')
    for r in table11(g=g):
        print(f"  {r['encounter']:11s} before {r['before'][0]:+7.3f} +- {r['before'][1]:.3f}   after {r['after'][0]:+7.3f} +- {r['after'][1]:.3f}"
              f"   {r['z_before']:.1f} -> {r['z_after']:.1f}")
