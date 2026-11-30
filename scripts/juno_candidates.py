"""Candidate suppressions of the Juno prediction (Sections 5.2 to 5.7, Table 6, Figure 2).

  5.1  additional angular term                       two_term_fit.py
  5.2  higher multipoles: lambda_1l = (-1)^(l+1) (S_star / S*_l)^l (Nyambuya 2015), S*_l = (G_1l M R)^(1/2) with
       G_11 = 678 G and G_12 = 6.06 G, applied to the Earth's specific spin angular momentum 0.3307 R^2 omega,
       times the intrinsic GM / (rp c0^2) suppression of an l = 2 term at a 7000 km perigee
  5.3  the eclipse: thermal recoil and the solar pressure lost in the shadow   juno_shadow.py
  5.4  spacecraft spin: S = 0.4 r^2 omega with r = 10 m at 2 rpm (Juno, array half-span) and r = 2.3 m at 3 rpm
       (Galileo rotor), against the Earth's 0.3307 R^2 omega
  5.5  atmospheric drag                              juno_drag.py
  5.6  relativistic and classical terms at Juno's geometry as computed by Iorio (2014), summed in absolute value"""
import numpy as np
import astg
from juno_prediction import juno
from two_term_fit import two_term_fit
from juno_drag import juno_drag
from juno_shadow import shadow, thermal, srp_lost

G11_OVER_G, G12_OVER_G = 678.0, 6.06            # Nyambuya (2015)
MOI_FACTOR = 0.3307                              # Earth's moment-of-inertia factor C / (M R^2)
IORIO_2014 = {'Newtonian J2': 1.0e-3, 'Schwarzschild': 25e-3, 'Lense-Thirring': 0.05e-3, 'post-Newtonian J2': 0.015e-3}   # mm/s
SPIN = {'Juno': (10.0, 2.0), 'Galileo': (2.3, 3.0)}     # radius (m), rpm


def earth_specific_spin():
    return MOI_FACTOR * astg.R_EARTH**2 * astg.OMEGA


def multipole_l2(prediction):
    S = earth_specific_spin()
    s1 = np.sqrt(G11_OVER_G * astg.GM * astg.R_EARTH); s2 = np.sqrt(G12_OVER_G * astg.GM * astg.R_EARTH)
    lam11, lam12 = S / s1, -(S / s2)**2
    supp = astg.GM / (7.0e6 * astg.C0**2)
    return dict(lam11=lam11, lam12=lam12, ratio=lam12 / lam11, intrinsic=supp, effect=abs(prediction * lam12 / lam11 * supp))


def spin_ratios():
    S_e = earth_specific_spin()
    return S_e, {k: 0.4 * r**2 * rpm * 2 * np.pi / 60 / S_e for k, (r, rpm) in SPIN.items()}


def table6():
    j = juno(); pred = j['prediction']; need = j['required_suppression']
    sh = shadow(); th = thermal(sh['duration']); srp = srp_lost(sh)
    S_e, ratios = spin_ratios(); tt = two_term_fit()
    rows = [('Additional angular term', 'prediction', (tt['juno'], tt['sigma_juno'])),
            ('l = 2 multipole', 'suppression', multipole_l2(pred)['effect']),
            ('Eclipse thermal recoil', 'suppression', th['dv']),
            ('Solar pressure lost in shadow', 'suppression', (abs(srp['dvp'][0]), abs(srp['dvp'][1]))),
            ('Atmospheric drag', 'suppression', juno_drag()['dv']),
            ('Relativistic and classical', 'suppression', sum(IORIO_2014.values())),
            ('Spacecraft spin', 'suppression', pred * ratios['Juno']),
            ('Gravity-model fidelity', 'excluded by reprocessing (Antreasian and Guinn 1998)', None)]
    return rows, pred, need


if __name__ == '__main__':
    j = juno(); pred = j['prediction']; need = j['required_suppression']
    l2 = multipole_l2(pred)
    print(f"5.2  lambda_11 = {l2['lam11']:.3e}, lambda_12 = {l2['lam12']:.3e}, lambda_12/lambda_11 = {l2['ratio']:.3f}; "
          f"GM/(rp c0^2) at 7000 km = {l2['intrinsic']:.1e}; l = 2 term ~ {l2['effect']:.0e} mm/s")
    sh = shadow(); th = thermal(sh['duration']); srp = srp_lost(sh)
    print(f"5.3  shadow {sh['t_in'] / 60:+.1f} to {sh['t_out'] / 60:+.1f} min ({sh['duration'] / 60:.1f} min, {sh['duration']:.0f} s), "
          f"{sh['alt_in']:.0f} to {sh['alt_out']:.0f} km")
    print(f"     absorbed power {th['power'] / 1e3:.1f} kW; directed recoil {th['dv']:.3f} mm/s, a factor of {need / th['dv']:.0f} short; "
          f"asymmetry {th['asymmetry'][0]:.3f} to {th['asymmetry'][1]:.3f} mm/s")
    print(f"     solar pressure {srp['acc'][0]:.1e} to {srp['acc'][1]:.1e} m/s^2; lost in the shadow {srp['dvp'][0]:+.3f} to {srp['dvp'][1]:+.3f} mm/s, "
          f"{need / abs(srp['dvp'][1]):.0f} to {need / abs(srp['dvp'][0]):.0f} times short")
    S_e, ratios = spin_ratios()
    print(f"5.4  Earth's specific spin angular momentum {S_e:.3e} m^2/s; S_sc/S_earth: Juno {ratios['Juno']:.1e}, Galileo {ratios['Galileo']:.1e}")
    rel = sum(IORIO_2014.values())
    print(f"5.6  Iorio (2014) terms summed in absolute value: {rel:.3f} mm/s, a factor of {need / rel:.0f} short")
    rows, pred, need = table6()
    print(f"\nTable 6. Candidates (prediction {pred:+.2f} mm/s, required suppression {need:.2f} mm/s)")
    for name, kind, val in rows:
        if val is None:
            print(f"  {name:32s} {kind}")
        elif kind == 'prediction':
            print(f"  {name:32s} Juno prediction {val[0]:+.2f} +- {val[1]:.2f} mm/s")
        elif isinstance(val, tuple):
            print(f"  {name:32s} {val[0]:.3f} to {val[1]:.3f} mm/s   factor {need / val[1]:.0f} to {need / val[0]:.0f} short")
        else:
            print(f"  {name:32s} {val:9.2e} mm/s   factor {need / val:9.3g} short (log10 {np.log10(need / val):.1f})")
