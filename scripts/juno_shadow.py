"""The eclipse of Juno's arrays at closest approach (Section 5.3).

  * Trajectory: two-body propagation of the JPL Horizons ICRF perigee state of Juno (data/horizons_states.csv).
  * Sun: low-precision solar coordinates of the Astronomical Almanac (accurate to about 0.01 deg), precessed from the
    mean equator of date to J2000 (IAU 1976); an error of 0.01 deg moves the shadow boundaries by well under a second.
  * Shadow: conical model of a spherical Earth of equatorial radius 6378.137 km and a Sun of radius 696,000 km; the
    shadow interval runs from penumbra entry to penumbra exit.
  * Thermal recoil, Eq. (7): the absorbed power P = alpha S A of a 60 m^2 array (alpha = 0.90, S = 1361 W/m^2)
    released as perfectly directed photon thrust for the whole time in shadow, m = 2873 kg; Lambertian emission
    reduces it by 2/3, and a front-to-back difference dT at T = 330 K leaves the fraction 2 dT / T.
  * Solar pressure lost in the shadow: Sun-facing area 65 to 77 m^2 (arrays with the high-gain antenna) and a
    reflectivity coefficient of 1.2 to 1.5 at 1361 W/m^2; the change of perigee speed is
    -(1/V_p) integral (1 - nu) a (-s_hat . v) dt over the passage, with nu the visible fraction of the solar disc."""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq
import astg
import drag_model as dm

GM = astg.GM / 1e9                  # km^3 s^-2
RE = astg.R_EARTH / 1e3             # km, mean radius
R_EQ, R_SUN, AU = 6378.137, 696000.0, 1.495978707e8
C0 = astg.C0
S1AU = 1361.0                       # W/m^2
ARRAY, ABSORPTIVITY, MASS, PANEL_T, DELTA_T = 60.0, 0.90, 3625.0 - 752.0, 330.0, (5.0, 20.0)
SUN_FACING, CR = (65.0, 77.0), (1.2, 1.5)
TDB_MINUS_UTC = 67.184


def sun_icrf(jd_tdb):
    """Geocentric position of the Sun (km), Astronomical Almanac low-precision formulae, precessed to J2000."""
    n = jd_tdb - 2451545.0
    L = np.radians((280.460 + 0.9856474 * n) % 360); g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439 - 4e-7 * n)
    R = (1.00014 - 0.01671 * np.cos(g) - 0.00014 * np.cos(2 * g)) * AU
    r_date = R * np.array([np.cos(lam), np.cos(eps) * np.sin(lam), np.sin(eps) * np.sin(lam)])
    T = n / 36525; as2r = np.pi / 180 / 3600
    zeta = (2306.2181 * T + 0.30188 * T**2) * as2r; z = (2306.2181 * T + 1.09468 * T**2) * as2r
    theta = (2004.3109 * T - 0.42665 * T**2) * as2r

    def R2(a): c, s = np.cos(a), np.sin(a); return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])

    def R3(a): c, s = np.cos(a), np.sin(a); return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])
    P = R3(-z) @ R2(theta) @ R3(-zeta)            # J2000 -> date
    return P.T @ r_date


def _f(t, y):
    return np.concatenate([y[3:], -GM * y[:3] / np.linalg.norm(y[:3])**3])


def _setup():
    jd, r0, v0 = dm.state('juno_perigee')
    sun = sun_icrf(jd)
    fw = solve_ivp(_f, (0, 3600.0), np.concatenate([r0, v0]), rtol=1e-12, atol=1e-9, method='DOP853', dense_output=True)
    bw = solve_ivp(_f, (0, -3600.0), np.concatenate([r0, v0]), rtol=1e-12, atol=1e-9, method='DOP853', dense_output=True)
    state = lambda t: (fw if t >= 0 else bw).sol(t)
    return jd, r0, v0, sun, state


def illumination(r, sun, r_eq=R_EQ):
    d_s = sun - r; ds = np.linalg.norm(d_s); de = np.linalg.norm(r)
    a = np.arcsin(R_SUN / ds); b = np.arcsin(r_eq / de)
    c = np.arccos(np.clip(np.dot(d_s, -r) / (ds * de), -1, 1))
    if c >= a + b:
        return 1.0
    if c <= b - a:
        return 0.0
    if c <= a - b:
        return 1.0 - (b / a)**2
    x = (c * c + a * a - b * b) / (2 * c); y = np.sqrt(max(a * a - x * x, 0))
    area = a * a * np.arccos(x / a) + b * b * np.arccos((c - x) / b) - c * y
    return 1.0 - area / (np.pi * a * a)


def shadow():
    jd, r0, v0, sun, state = _setup()

    def pen(t):
        r = state(t)[:3]; d_s = sun - r; ds = np.linalg.norm(d_s); de = np.linalg.norm(r)
        return np.arccos(np.dot(d_s, -r) / (ds * de)) - (np.arcsin(R_SUN / ds) + np.arcsin(R_EQ / de))
    t_in = brentq(pen, -1200.0, 0.0) if pen(0.0) < 0 else brentq(pen, 0.0, 1200.0)
    t_out = brentq(pen, max(t_in, 0.0) + 1.0, 3500.0)
    alt = lambda t: np.linalg.norm(state(t)[:3]) - RE
    ts = np.linspace(t_in - 60, t_out + 60, 20001); dt = ts[1] - ts[0]
    s_hat = sun / np.linalg.norm(sun); vp = np.linalg.norm(v0) * 1e3
    work = 0.0
    for t in ts:
        y = state(t)
        work += (1 - illumination(y[:3], sun)) * (y[3:] * 1e3) @ (-s_hat) * dt       # integral of (1 - nu)(-s.v) dt, m
    return dict(t_in=t_in, t_out=t_out, duration=t_out - t_in, alt_in=alt(t_in), alt_out=alt(t_out), work_per_acc=work,
                vp=vp, sun_distance_au=np.linalg.norm(sun) / AU)


def thermal(duration):
    P = ABSORPTIVITY * S1AU * ARRAY
    dv = P * duration / (MASS * C0) * 1e3
    lam = dv * 2 / 3
    return dict(power=P, dv=dv, lambertian=lam, asymmetry=tuple(lam * 2 * dT / PANEL_T for dT in DELTA_T))


def srp_lost(sh=None):
    sh = sh or shadow()
    acc = [S1AU / C0 * A * cr / MASS for A, cr in zip(SUN_FACING, CR)]
    dvp = [-a * sh['work_per_acc'] / sh['vp'] * 1e3 for a in acc]     # mm/s
    return dict(acc=acc, dvp=dvp)


if __name__ == '__main__':
    sh = shadow()
    print(f"Sun distance {sh['sun_distance_au']:.4f} au")
    print(f"Earth shadow from {sh['t_in'] / 60:+.1f} to {sh['t_out'] / 60:+.1f} min from perigee ({sh['duration'] / 60:.1f} min, "
          f"{sh['duration']:.0f} s), altitudes {sh['alt_in']:.0f} and {sh['alt_out']:.0f} km")
    th = thermal(sh['duration'])
    print(f"Eq. (7): absorbed power {th['power'] / 1e3:.1f} kW, directed recoil {th['dv']:.3f} mm/s, Lambertian {th['lambertian']:.4f}, "
          f"asymmetry {th['asymmetry'][0]:.4f} to {th['asymmetry'][1]:.4f} mm/s")
    s = srp_lost(sh)
    print(f"solar pressure {s['acc'][0]:.2e} to {s['acc'][1]:.2e} m/s^2; lost in the shadow: {s['dvp'][0]:+.3f} to {s['dvp'][1]:+.3f} mm/s")
