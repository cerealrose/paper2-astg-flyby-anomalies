"""The Cassini encounter (Section 3, Table 3): the anomaly in the two published sources, its deviation from the
prediction of the law and the length refitted on the four anomalous encounters with each.

  Anderson et al. (2008): dVinf = -2.0 +- 1.0 mm/s, scaled to perigee by Vinf/Vp (data/earth_flybys.csv)
  Jouannic et al. (2015): dVinf = -0.5 +- 0.5 mm/s, listed at perigee as dVp = -0.42 +- 0.42 mm/s
The prediction carries the 15% uncertainty of L and the intrinsic scatter (law.py); deviations add the measurement
error in quadrature."""
import numpy as np
import astg
import law

JOUANNIC = dict(dvinf=-0.5, sigma_dvinf=0.5, dvp=-0.42, sigma_dvp=0.42)


def table3(flybys=None):
    fl = flybys or astg.load_flybys()
    pred, s_pred = law.predict(fl['Cassini'])
    d = astg.derived(fl['Cassini'])
    rows = []
    for source, dvinf, sdvinf, dvp, sdvp in (
            ('Anderson et al. (2008)', fl['Cassini']['dVinf_mm_s'], fl['Cassini']['sigma_dVinf_mm_s'],
             fl['Cassini']['dVp_mm_s'], fl['Cassini']['sigma_dVp_mm_s']),
            ('Jouannic et al. (2015)', JOUANNIC['dvinf'], JOUANNIC['sigma_dvinf'], JOUANNIC['dvp'], JOUANNIC['sigma_dvp'])):
        fit = astg.anomalous_fit(fl, dvp_override={'Cassini': dvp})
        rows.append(dict(source=source, dvinf=dvinf, sigma_dvinf=sdvinf, dvp=dvp, sigma_dvp=sdvp,
                         dvp_scaled=dvinf * d['vinf'] / d['vp'], deviation=abs(dvp - pred) / np.hypot(sdvp, s_pred),
                         L=astg.length(fit['lam']), sigma_L=astg.length(fit['se'])))
    return rows, pred, s_pred, fl


if __name__ == '__main__':
    rows, pred, s_pred, fl = table3()
    print(f"Law for Cassini: {pred:+.3f} +- {s_pred:.3f} mm/s (dcos = {astg.derived(fl['Cassini'])['dcos']:+.4f})")
    print('\nTable 3. The Cassini anomaly in the two published sources')
    for r in rows:
        print(f"  {r['source']:24s} {r['dvinf']:+5.1f} +- {r['sigma_dvinf']:.1f}   {r['dvp']:+7.3f} +- {r['sigma_dvp']:.3f}   "
              f"{r['deviation']:.1f}   L = {r['L']:.2f} +- {r['sigma_L']:.2f} m")
    lev = astg.anomalous_fit(fl)['leverage'][astg.ANOMALOUS.index('Cassini')]
    print(f"\nJouannic dVinf scaled to perigee: {rows[1]['dvp_scaled']:+.3f} mm/s (listed -0.42); length moves by "
          f"{abs(rows[1]['L'] / rows[0]['L'] - 1) * 100:.2f}%; Cassini leverage {lev:.1e}")
