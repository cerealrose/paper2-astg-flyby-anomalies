# A Drag Model for the Low-Perigee Galileo II Encounter and the Manoeuvre-Affected and Null Earth Gravity Assists

P. A. Nesvinga<sup>1,2</sup>, B. C. Jones<sup>3</sup> and G. G. Nyambuya<sup>1,2</sup>

<sup>1</sup> Fundamental Theoretical Physics Group, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>2</sup> Department of Applied Physics, National University of Science and Technology, Bulawayo, Zimbabwe<br>
<sup>3</sup> Department of Applied Mathematics, National University of Science and Technology, Bulawayo, Zimbabwe

Data and code for the second paper of the series. Preprint: [doi:10.5281/zenodo.24695225](https://doi.org/10.5281/zenodo.24695225)
(Zenodo, 30 November 2026), to be submitted to *Advances in Space Research*.
Code archived with the release [`v2.0`](https://github.com/cerealrose/paper2-astg-flyby-anomalies/releases/tag/v2.0) (commit `006694b`):
[doi:10.5281/zenodo.24698542](https://doi.org/10.5281/zenodo.24698542) (Zenodo, 30 November 2026).

The paper treats the three Earth flybys left outside the clean determination of the length of the phenomenological law
ΔV<sub>p</sub>/V<sub>p</sub> = (L/p<sub>s</sub>) Δcos δ of the first paper (L = 17.3 ± 2.6 m, intrinsic scatter 58%):
Galileo II, whose drag impulse is built forward from the spacecraft and the NRLMSISE-00 atmosphere (−6.81 ± 2.24 mm/s at
perigee, leaving a residual of +1.76 ± 2.33 mm/s); Cassini, whose closest approach was accompanied by thrusting; and
Juno, the null the law predicts least well. It then compares four selection rules that separate the non-zero anomalies
from the nulls and refits the length with the corrected encounters, L = 16.9 m (68% interval 10.1 to 23.0 m) by
maximum likelihood.

## What the paper says is here

Appendix D of the paper reads:

> The projected-area model of Table 1, the drag integration of Eq. (4) for Galileo II and Juno, the Cassini refit, the covariance analysis of Section 4.1, the shadow calculation of Section 5.3, the regressions of Sections 5.1 and 7, the selection rules and likelihoods of Section 6 and the code producing Figures 1–3 are available at https://github.com/cerealrose.

| Item in the paper | Where it is |
|---|---|
| Projected-area model, Table 1 and Eq. (3) | `data/galileo_area_components.csv`, `scripts/galileo_projected_area.py` |
| Drag integral of Eq. (4), shared by Galileo II and Juno | `scripts/drag_model.py` |
| Galileo II drag impulse and residual, Sections 2.1 to 2.4, Table 2, the density-error table and Appendix C | `scripts/galileo_drag.py` |
| Cassini refit, Section 3 and Table 3 | `scripts/cassini_refit.py` |
| Juno prediction, Section 4, Table 4 and Appendix A | `scripts/juno_prediction.py` |
| Covariance analysis, Section 4.1 and Table 5 | `scripts/juno_covariance.py` |
| Additional angular term, Section 5.1, Eq. (6) | `scripts/two_term_fit.py` |
| Shadow calculation, thermal recoil and solar pressure lost in the shadow, Section 5.3 | `scripts/juno_shadow.py` |
| Juno drag impulse, Section 5.5 | `scripts/juno_drag.py` |
| Candidate mechanisms, Sections 5.2 to 5.7 and Table 6 | `scripts/juno_candidates.py` |
| Selection rules, Fisher tests and the correction for the search, Section 6.1 and Tables 7, 8 and nulls | `scripts/selection_rules.py` |
| Likelihood comparison, Section 6.2 and Table 9 | `scripts/selection_rules.py`, with the likelihood models in `scripts/likelihood.py` |
| Refit with the corrected encounters, Section 7, Eq. (8) and Tables 10 and 11 | `scripts/refit.py` |
| Figures 1 to 3 | `scripts/figures.py`, written to `figures/` |
| Every number against the printed value | `scripts/check_against_paper.py` |

`scripts/law.py` holds the length, its uncertainty and the intrinsic scatter of the first paper, recomputed from
`data/earth_flybys.csv`; every prediction of the law carries both.

## Running it

Python 3.9 or later with the packages in `requirements.txt`:

```
pip install -r requirements.txt
cd scripts
python check_against_paper.py
```

`check_against_paper.py` recomputes the numbers of the text, Tables 1 to 11 and Appendices A and C, compares each with
the value printed in the paper at the printed precision and prints one PASS or FAIL line per number (401 in all, in
about half a minute). Seven NOTE lines concern the Juno shadow of Section 5.3: propagating the Horizons perigee state on
a two-body arc through a conical shadow, with the Sun from the Astronomical Almanac formulae (0.004° from Horizons), gives
1.9 min before to 17.8 min after perigee (1182 s, at 712 and 8662 km) against the 1.9 to 17.9 min (1185 s, 708 and
8706 km) printed, and a solar-pressure effect of −0.086 to −0.128 mm/s against −0.087 to −0.129 mm/s; the factors by
which these fall short of the required suppression are unchanged. One INFO line reports that the revised Cassini value
moves the Anderson rows of Table 9 by up to 3.0 in AICc; the law rows, to which the sentence in Section 6.2 refers, move
by at most 0.2.

Everything runs offline. `juno_covariance.py --horizons` fetches the Juno perigee state again from the JPL Horizons API
instead of reading it from `data/horizons_states.csv`.

## Data

| File | Contents |
|---|---|
| `data/earth_flybys.csv` | The twelve documented Earth flybys of the first paper: anomaly, uncertainty and geometry (columns described in the [first repository](https://github.com/cerealrose/paper1-astg-flyby-foundation)) |
| `data/galileo_area_components.csv` | Axial and broadside area ranges of the Galileo orbiter by component, Table 1 |
| `data/space_weather.csv` | F10.7 of the previous day, its 81-day centred mean and the daily A<sub>p</sub> for Galileo II and Juno, from the GFZ Potsdam record |
| `data/horizons_states.csv` | JPL Horizons geocentric ICRF states (TDB) of Galileo near its second perigee and of Juno near and at perigee |
| `data/flybys_since_2015.csv` | Geometry of the ten Earth flybys since 2015, as printed in Table 6 of the third paper (used in Section 6.2) |

Inputs and settings of the scripts:

* NRLMSISE-00 through `pymsis` (`version=0`), with the daily A<sub>p</sub> in all seven A<sub>p</sub> inputs.
* Galileo II: closest-approach point 33.76° S, 354.42° E, 303.108 km at 1992-12-08 15:09:24.9 UTC (Antreasian and Guinn
  1998); spin axis on the Sun; C<sub>D</sub> from 2.0 to 2.4; mass 2497 kg; integration on 40 001 points in true anomaly up to
  1200 km.
* Juno: perigee point from the Horizons state; a 60 m<sup>2</sup> array broadside to the flow, C<sub>D</sub> = 2.2, and 2873 kg, the launch
  mass of 3625 kg less the 752 kg used in the deep-space manoeuvres of 2012; integration up to 2000 km.
* The atmosphere co-rotates rigidly with the Earth.
* Covariance: two-way range rate every 60 s, 0.1 mm/s noise, 10° elevation mask, DSN Goldstone, Canberra and Madrid and
  ESA New Norcia and Malargüe, ±3 days around perigee, partials from the two-body variational equations.

## Companion papers

| Paper | Preprint | Code | Repository |
|---|---|---|---|
| Application of the ASTG-Model to Earth Flyby Encounters: Plausible Origins and Velocity Anomalies | [10.5281/zenodo.24694754](https://doi.org/10.5281/zenodo.24694754) | [10.5281/zenodo.24698495](https://doi.org/10.5281/zenodo.24698495) | [paper1-astg-flyby-foundation](https://github.com/cerealrose/paper1-astg-flyby-foundation) |
| Application of the ASTG-Model to Earth Flyby Encounters: On a Pre-Flyby Predictive Test of the ASTG | [10.5281/zenodo.24695460](https://doi.org/10.5281/zenodo.24695460) | [10.5281/zenodo.24698003](https://doi.org/10.5281/zenodo.24698003) | [paper3-astg-flyby-prediction](https://github.com/cerealrose/paper3-astg-flyby-prediction) |

## Earlier versions

The code of the October 2026 draft, which worked with the ASTG coupling λ<sub>1</sub> and a single hemispheric rule, is at
commit [`6dd2091`](https://github.com/cerealrose/paper2-astg-flyby-anomalies/tree/6dd2091); the scripts of an earlier
version of the manuscript are at commit [`f0d0bb4`](https://github.com/cerealrose/paper2-astg-flyby-anomalies/tree/f0d0bb4).

## Licence and citation

Code is under the MIT licence and the data files and figures under CC BY 4.0; see `LICENSE`. Citation details are in `CITATION.cff`.

Contact: P. A. Nesvinga, praise.nesvinga@nust.ac.zw
