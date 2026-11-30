"""An additional angular term (Section 5.1, Eq. 6, Appendix B).

Ordinary least squares with no intercept on the four anomalous encounters,
    Y_i = L_a X_i + L_b W_i,   X_i = dcos_i / p_s,i,   W_i = -S_i / p_s,i,   Y_i = (dVp / Vp)_i,
with S = sin(delta_in) + sin(delta_out), standard errors from the residual variance on two degrees of freedom and R^2
about the origin.  The Juno prediction and its uncertainty follow from the covariance of the fit."""
import numpy as np
import astg


def two_term_fit(flybys=None):
    fl = flybys or astg.load_flybys()
    def rows(k):
        r = fl[k]; d = astg.derived(r)
        S = np.sin(np.radians(r['delta_in_deg'])) + np.sin(np.radians(r['delta_out_deg']))
        return d['dcos'] / d['semilatus'], -S / d['semilatus'], d, S
    X, W, Y = [], [], []
    for k in astg.ANOMALOUS:
        x, w, d, _ = rows(k); X.append(x); W.append(w); Y.append(fl[k]['dVp_mm_s'] * 1e-3 / d['vp'])
    A = np.column_stack([X, W]); Y = np.array(Y)
    coef = np.linalg.lstsq(A, Y, rcond=None)[0]
    res = Y - A @ coef; dof = len(Y) - 2
    cov = res @ res / dof * np.linalg.inv(A.T @ A)
    se = np.sqrt(np.diag(cov))
    single = astg.anomalous_fit(fl)
    xj, wj, dj, Sj = rows('Juno')
    g = np.array([xj, wj]) * dj['vp'] * 1e3
    return dict(La=coef[0], Lb=coef[1], se_a=se[0], se_b=se[1], corr=cov[0, 1] / (se[0] * se[1]),
                r2=1 - res @ res / (Y @ Y), r2_single=single['r2_origin'], juno=g @ coef, sigma_juno=np.sqrt(g @ cov @ g),
                juno_S=Sj, Lb_cancel=coef[0] * xj / (-wj), Lb_cancel_sigma=(coef[0] * xj / (-wj) - coef[1]) / se[1])


if __name__ == '__main__':
    t = two_term_fit()
    print('Eq. (6), four anomalous encounters, no intercept')
    print(f"  L_a = {t['La']:.1f} +- {t['se_a']:.1f} m,  L_b = {t['Lb']:.1f} +- {t['se_b']:.1f} m,  correlation {t['corr']:+.2f}")
    print(f"  R^2 about the origin {t['r2']:.3f} ({t['r2_single']:.3f} with the single term)")
    print(f"  Juno: -S = {-t['juno_S']:+.3f}; prediction {t['juno']:+.2f} +- {t['sigma_juno']:.2f} mm/s; L_b = {t['Lb_cancel']:+.1f} m "
          f"({t['Lb_cancel_sigma']:.2f} sigma from its fitted value) would cancel it")
