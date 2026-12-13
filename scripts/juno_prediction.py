"""The Juno prediction (Section 4, Table 4, Eq. 5 and Appendix A).

Table 4 and Eq. (5) follow from data/earth_flybys.csv (JPL Horizons osculating state at perigee) and the law with the
length and intrinsic scatter of the first paper (law.py).  Deviations from the null are |P| / sqrt(sigma_obs^2 +
(u^2 + f^2) P^2), with sigma_obs the adopted 0.200 mm/s or the 1-sigma detection limit of juno_covariance.py.  The
selection mixture is that of Table 9 of the first paper (likelihood.py).  Appendix A repeats the arithmetic with the
rounded values printed there."""
import numpy as np
import astg
import law
import likelihood as lk

SIGMA_ADOPTED = 0.200        # mm/s


def juno(flybys=None):
    fl = flybys or astg.load_flybys()
    p = law.parameters()
    rec = fl['Juno']; d = astg.derived(rec)
    pred, s_pred = law.predict(rec)
    S = np.sin(np.radians(rec['delta_in_deg'])) + np.sin(np.radians(rec['delta_out_deg']))
    out = dict(rec=rec, d=d, L=p['L'], u=p['u'], f=p['f'], prediction=pred, sigma=s_pred, sigma_from_L=pred * p['u'], S=S,
               factor=pred / SIGMA_ADOPTED, z_adopted=law.deviation(0.0, SIGMA_ADOPTED, pred),
               z_no_scatter=law.deviation(0.0, SIGMA_ADOPTED, pred, f=0.0),
               z_f_range=tuple(law.deviation(0.0, SIGMA_ADOPTED, pred, f=round(f, 2)) for f in p['f_ci']),
               ceiling=1 / np.hypot(p['u'], p['f']), anderson_inf=astg.anderson_dvinf(rec), anderson_p=astg.anderson_dvp(rec),
               required_suppression=pred - SIGMA_ADOPTED)
    rc = lk.Record(fl)
    for rel in ('law', 'anderson'):
        m = lk.fit(rc, rel, 'mixture')
        out[f'null_membership_{rel}'] = 1 - lk.membership(rc, m['pred'], m['f'], m['w'])[rc.names.index('Juno')]
    return out


def z_at(sigma_obs, j=None, f=None):
    j = j or juno()
    return law.deviation(0.0, sigma_obs, j['prediction'], f=f)


def appendix_a():
    """The arithmetic of Appendix A with the rounded inputs printed there."""
    rp = astg.R_EARTH + 561.5e3; vinf = 10.389e3
    vinf2 = vinf**2; grav = 2 * astg.GM / rp
    eps_minus_1 = rp * vinf2 / astg.GM
    c_in, c_out = np.cos(np.radians(14.17)), np.cos(np.radians(39.48))
    dvp = 14931 * 17.31 * 0.1977 / (6.9325e6 * 3.877) * 1e3
    return dict(rp=rp, vinf2=vinf2, grav=grav, vp2=vinf2 + grav, vp=np.sqrt(vinf2 + grav), eps_minus_1=eps_minus_1,
                cos_in=c_in, cos_out=c_out, dcos=c_in - c_out, dvp=dvp)


if __name__ == '__main__':
    j = juno(); d = j['d']; r = j['rec']
    print('Table 4. Observed and derived quantities for the Juno Earth flyby')
    print(f"  date {r['date']}   hp {r['hp_km']} km   Vinf {r['Vinf_km_s']:.3f} km/s   delta_in {r['delta_in_deg']:+.2f}   delta_out {r['delta_out_deg']:+.2f}")
    print(f"  rp {d['rp'] / 1e6:.3f} Mm   Vp {d['vp'] / 1e3:.3f} km/s   eps {d['eps']:.3f}   dcos {d['dcos']:+.4f}   S {j['S']:+.3f}")
    print(f"\nEq. (5): {j['prediction']:+.2f} +- {j['sigma']:.2f} mm/s (L = {j['L']:.2f} m; {j['sigma_from_L']:.2f} from L); "
          f"{j['factor']:.1f} times the adopted uncertainty")
    print(f"  deviation {j['z_adopted']:.2f} sigma ({j['z_no_scatter']:.1f} without the scatter); {j['z_f_range'][0]:.1f} at f = 0.40, "
          f"{j['z_f_range'][1]:.1f} at f = 0.95; ceiling {j['ceiling']:.2f} (u = {j['u']:.3f})")
    print(f"  at the 1-sigma detection limit of Table 5 (0.0057 mm/s): {z_at(0.0057, j):.2f} sigma ({z_at(0.0057, j, f=0.0):.1f} without the scatter)")
    print(f"  null population under the mixtures: law {j['null_membership_law']:.2f}, Anderson {j['null_membership_anderson']:.2f}")
    print(f"  Anderson relation, Eq. (1): {j['anderson_inf']:+.2f} mm/s at infinity, {j['anderson_p']:+.2f} mm/s at perigee")
    print(f"  suppression required to reach the observed limit: {j['required_suppression']:.2f} mm/s")
    a = appendix_a()
    print('\nAppendix A')
    print(f"  rp = {a['rp']:.4e} m;  Vp^2 = {a['vinf2']:.5e} + {a['grav']:.5e} = {a['vp2']:.5e} m^2/s^2;  Vp = {a['vp'] / 1e3:.3f} km/s")
    print(f"  eps = 1 + {a['eps_minus_1']:.3f};  dcos = {a['cos_in']:.5f} - {a['cos_out']:.5f} = {a['dcos']:+.4f};  dVp = {a['dvp']:+.2f} mm/s")
