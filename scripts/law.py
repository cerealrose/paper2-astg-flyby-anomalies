"""The phenomenological law of the first paper as used throughout this paper.

L is the least-squares length of the four anomalous encounters (17.3 +- 2.6 m), u its relative uncertainty and f the
intrinsic scatter fitted by maximum likelihood at that length (0.58, 68% interval 0.40 to 0.95).  The uncertainty of
a prediction P combines the two, |P| sqrt(u^2 + f^2); a deviation from an observation x +- s is
|x - P| / sqrt(s^2 + (u^2 + f^2) P^2)."""
import functools
import numpy as np
import astg
import likelihood as lk


@functools.lru_cache(maxsize=None)
def parameters():
    fl = astg.load_flybys()
    fit = astg.anomalous_fit(fl)
    L = astg.length(fit['lam']); u = fit['se'] / fit['lam']
    an = lk.Record(fl, astg.ANOMALOUS)
    best = lk.fit(an, 'law', 'alone', coef=L)
    ci = lk.interval(lambda f: lk.fit(an, 'law', 'alone', coef=L, f=f), best['f'], best['lnl'], 0.05, 5.0, 1.0)
    return dict(L=L, sigma_L=astg.length(fit['se']), u=u, f=best['f'], f_ci=ci, lam=fit['lam'], se=fit['se'], fit=fit)


def predict(rec, L=None):
    p = parameters()
    P = astg.law_dvp(rec, L if L is not None else p['L'])
    return P, abs(P) * np.hypot(p['u'], p['f'])


def deviation(obs, sigma, P, f=None, u=None):
    p = parameters()
    f = p['f'] if f is None else f; u = p['u'] if u is None else u
    return abs(obs - P) / np.sqrt(sigma**2 + (f**2 + u**2) * P**2)
