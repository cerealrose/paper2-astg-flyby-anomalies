"""Four selection rules (Section 6, Tables 7, 8, nulls and 9).

  Table 7      the twelve encounters in order of date with S = sin(delta_in) + sin(delta_out)
  Table 8      class size, exceptions and a one-sided Fisher exact test of each rule, with the five published
               detections among twelve encounters and with the three that need no drag or thrusting correction
               (Galileo I, NEAR, Rosetta I) among the ten that leave out Galileo II and Cassini
  look-elsewhere  a family of classes from twelve properties: nine declination features, each with its complement
               (signs of delta_in and delta_out, both negative, both positive, opposite signs, sign of S, sign of
               dcos, sign of sin(delta_out) - sin(delta_in), |delta_out| > |delta_in|), and the date, perigee
               altitude and excess speed, each cut at every threshold from either end; the probability that some
               class of no more than k members contains a random set of k encounters, over all such sets
  Table nulls  the seven nulls under each rule, with the law and its scatter inside the class and zero outside
  Table 9      maximum-likelihood fits to the eleven encounters (likelihood.py), AICc improvement over the law alone
Section 6.2 also uses the Earth flybys since 2015 of the third paper (data/flybys_since_2015.csv)."""
import csv
import itertools
import os
import numpy as np
from scipy import stats
import astg
import law
import likelihood as lk

ORDER = ['Galileo I', 'Galileo II', 'NEAR', 'Cassini', 'Rosetta I', 'MESSENGER', 'Rosetta II', 'EPOXI I', 'EPOXI II',
         'Rosetta III', 'EPOXI III', 'Juno']
NONZERO = ['Galileo I', 'Galileo II', 'NEAR', 'Cassini', 'Rosetta I']
CLEAN = ['Galileo I', 'NEAR', 'Rosetta I']
RULES = ['date', 'hemispheric', 'altitude', 'S<0']
LABELS = {'date': 'Date before mid-2005', 'hemispheric': 'Both declinations negative', 'altitude': 'Perigee below 2000 km',
          'S<0': 'S < 0'}
CASSINI_REVISED = (-0.42, 0.42)
SINCE_2015 = os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, 'data', 'flybys_since_2015.csv')


def S(r):
    return np.sin(np.radians(r['delta_in_deg'])) + np.sin(np.radians(r['delta_out_deg']))


def table7(fl=None):
    fl = fl or astg.load_flybys()
    return [dict(spacecraft=k, date=fl[k]['date'], hp=fl[k]['hp_km'], din=fl[k]['delta_in_deg'], dout=fl[k]['delta_out_deg'], S=S(fl[k]),
                 observed='Non-zero' if k in NONZERO else 'Null') for k in ORDER]


def fisher(cls, detected, universe):
    a = len([k for k in cls if k in detected]); b = len([k for k in cls if k not in detected])
    c = len([k for k in universe if k in detected and k not in cls]); d = len(universe) - a - b - c
    return stats.fisher_exact([[a, b], [c, d]], alternative='greater')[1]


def table8(fl=None):
    fl = fl or astg.load_flybys()
    rows = []
    ten = [k for k in ORDER if k not in ('Galileo II', 'Cassini')]
    for r in RULES:
        cls = [k for k in ORDER if lk.RULES[r](fl[k])]
        exc = [k for k in ORDER if (k in cls) != (k in NONZERO)]
        rows.append(dict(rule=r, size=len(cls), exceptions=exc, p12=fisher(cls, NONZERO, ORDER),
                         p10=fisher([k for k in cls if k in ten], CLEAN, ten),
                         exceptions10=[k for k in ten if (k in cls) != (k in CLEAN)]))
    return rows


def family(names, fl):
    """The classes of the look-elsewhere family for the encounters `names`."""
    r = {k: fl[k] for k in names}
    sd = lambda k: np.sin(np.radians(r[k]['delta_in_deg'])); so = lambda k: np.sin(np.radians(r[k]['delta_out_deg']))
    feats = [lambda k: r[k]['delta_in_deg'] < 0, lambda k: r[k]['delta_out_deg'] < 0,
             lambda k: r[k]['delta_in_deg'] < 0 and r[k]['delta_out_deg'] < 0,
             lambda k: r[k]['delta_in_deg'] > 0 and r[k]['delta_out_deg'] > 0,
             lambda k: r[k]['delta_in_deg'] * r[k]['delta_out_deg'] < 0,
             lambda k: sd(k) + so(k) < 0, lambda k: astg.derived(r[k])['dcos'] > 0, lambda k: so(k) - sd(k) > 0,
             lambda k: abs(r[k]['delta_out_deg']) > abs(r[k]['delta_in_deg'])]
    classes = []
    for f in feats:
        inside = frozenset(k for k in names if f(k))
        classes += [inside, frozenset(names) - inside]
    for key in ('date', 'hp_km', 'Vinf_km_s'):
        srt = sorted(names, key=lambda k: r[k][key])
        for i in range(1, len(names)):
            classes += [frozenset(srt[:i]), frozenset(srt[i:])]
    return classes


def look_elsewhere(fl=None):
    fl = fl or astg.load_flybys()
    out = {}
    for label, names, det in (('5 of 12', ORDER, NONZERO), ('3 of 10', [k for k in ORDER if k not in ('Galileo II', 'Cassini')], CLEAN)):
        fam = family(names, fl); k = len(det)
        sets = list(itertools.combinations(names, k))
        hit = sum(1 for s in sets if any(len(c) <= k and set(s) <= c for c in fam))
        date = [c for c in fam if set(det) <= c and len(c) <= k]
        out[label] = dict(classes=len(fam), sets=len(sets), hits=hit, p=hit / len(sets), date_contains=len(date) > 0)
    return out


def table_nulls(fl=None):
    fl = fl or astg.load_flybys()
    rows = []
    for k in astg.NULLS:
        r = fl[k]; P, _ = law.predict(r); o, s = r['dVp_mm_s'], r['sigma_dVp_mm_s']
        row = dict(spacecraft=k, alone=law.deviation(o, s, P))
        for rule in RULES:
            row[rule] = law.deviation(o, s, P) if lk.RULES[rule](r) else abs(o) / s
            row[rule + '_inside'] = bool(lk.RULES[rule](r))
        rows.append(row)
    chi = {key: sum(r[key]**2 for r in rows) for key in ['alone'] + RULES}
    return rows, chi


def table9(rec=None):
    rec = rec or lk.Record()
    base = lk.fit(rec, 'law', 'alone')
    rows = [('Law alone', base)]
    rows += [(f'Law, {lk.RULE_LABELS[r]}', lk.fit(rec, 'law', 'rule', r)) for r in RULES]
    pw = lk.fit_power(rec); pw.update(coef=None, w=None)
    rows.append(('Power law', pw))
    rows.append(('Law, selection mixture', lk.fit(rec, 'law', 'mixture')))
    rows.append(('Anderson relation alone', lk.fit(rec, 'anderson', 'alone')))
    rows += [(f'Anderson relation, {lk.RULE_LABELS[r]}', lk.fit(rec, 'anderson', 'rule', r)) for r in RULES]
    rows.append(('Anderson relation, selection mixture', lk.fit(rec, 'anderson', 'mixture')))
    return [dict(model=m, k=f['k'], gain=base['aicc'] - f['aicc'], coef=f.get('coef'), f=f['f'], w=f.get('w')) for m, f in rows]


def cassini_revised_shift(fl=None):
    """Largest change of the gains of Table 9 when Cassini enters at the revised value, for the law models (rules,
    power law, mixture) and for the Anderson rows separately."""
    fl = fl or astg.load_flybys()
    a = {r['model']: r['gain'] for r in table9(lk.Record(fl))}
    b = {r['model']: r['gain'] for r in table9(lk.Record(fl, override={'Cassini': CASSINI_REVISED}))}
    law_rows = [k for k in a if not k.startswith('Anderson')]
    and_rows = [k for k in a if k.startswith('Anderson')]
    return max(abs(a[k] - b[k]) for k in law_rows), max(abs(a[k] - b[k]) for k in and_rows)


def since_2015(fl=None):
    with open(SINCE_2015, newline='') as fh:
        rows = [dict(r, hp_km=float(r['hp_km']), Vinf_km_s=float(r['Vinf_km_s']), delta_in_deg=float(r['delta_in_deg']),
                     delta_out_deg=float(r['delta_out_deg'])) for r in csv.DictReader(fh)]
    pw = lk.fit_power(lk.Record(fl))
    for r in rows:
        d = astg.derived(r)
        r['law'], r['s_law'] = law.predict(r)
        r['anderson'] = astg.anderson_dvp(r)
        r['power'] = pw['K'] * d['dcos'] * (d['vinf'] / 8e3)**pw['beta'] * (d['rp'] / 7e6)**(-pw['alpha']) / d['vp'] * 1e3
    return rows, pw


if __name__ == '__main__':
    fl = astg.load_flybys()
    print('Table 7. The twelve Earth flybys')
    for r in table7(fl):
        print(f"  {r['spacecraft']:12s} {r['date']}  {r['hp']:8.1f}  {r['din']:+7.2f} {r['dout']:+7.2f}  S {r['S']:+.3f}  {r['observed']}")
    print('\nTable 8. Rules: class size, exceptions, p (5 of 12), p (3 of 10)')
    for r in table8(fl):
        print(f"  {LABELS[r['rule']]:28s} {r['size']}  {', '.join(r['exceptions']) or 'None':24s} {r['p12']:.4f}  {r['p10']:.4f}"
              f"  (exceptions with three: {', '.join(r['exceptions10']) or 'None'})")
    for k, v in look_elsewhere(fl).items():
        print(f"  look-elsewhere, {k}: {v['classes']} classes, {v['hits']} of {v['sets']} sets, p = {v['p']:.4f}; date class contains them: {v['date_contains']}")
    rows, chi = table_nulls(fl)
    print('\nTable nulls (sigma): alone, date, hemispheric, altitude, S < 0')
    for r in rows:
        print(f"  {r['spacecraft']:12s} " + '  '.join(f"{r[k]:.2f}" for k in ['alone'] + RULES))
    print('  chi^2 ' + '  '.join(f"{chi[k]:.1f}" for k in ['alone'] + RULES))
    print('\nTable 9. AICc improvement over the law alone')
    for r in table9():
        c = '' if r['coef'] is None else (f"L = {r['coef']:.1f} m" if r['model'].startswith('Law') else f"kappa = {r['coef'] * 1e6:.2f}e-6")
        print(f"  {r['model']:46s} k = {r['k']}  {r['gain']:+6.1f}  {c:16s} f = {r['f']:.3f}" + (f"  w = {r['w']:.2f}" if r['w'] else ''))
    sl, sa = cassini_revised_shift(fl)
    print(f"  revised Cassini value changes the gains of the law models by at most {sl:.2f}, of the Anderson rows by up to {sa:.2f}")
    rec = lk.Record(fl); pw = lk.fit_power(rec)
    j = pw['pred'][rec.names.index('Juno')]
    print(f"\nSection 6.2: power law at Juno {j:+.2f} mm/s, {abs(j) / np.hypot(0.2, pw['f'] * j):.1f} sigma from the null")
    e3, s3 = law.predict(fl['EPOXI III'])
    print(f"  EPOXI III: law {e3:+.2f} mm/s, {law.deviation(0, 0.1, e3):.1f} sigma with the scatter, {law.deviation(0, 0.1, e3, f=0.0):.1f} without")
    rows15, _ = since_2015(fl)
    low = [r for r in rows15 if r['hp_km'] < 2000]
    print(f"  five later flybys below 2000 km: law {min(abs(r['law']) for r in low):.1f} to {max(abs(r['law']) for r in low):.1f} mm/s, "
          f"power law {min(abs(r['power']) for r in low):.1f} to {max(abs(r['power']) for r in low):.1f}")
    h = rows15[0]
    print(f"  {h['encounter']}: {h['hp_km']:.0f} km, declinations {h['delta_in_deg']:.1f} and {h['delta_out_deg']:.1f}; law {h['law']:+.2f} +- {h['s_law']:.2f}, "
          f"Anderson {h['anderson']:+.2f} mm/s")
