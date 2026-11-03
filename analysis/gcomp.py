"""Absolute risks and risk differences by g-computation (standardisation) from the primary model.
Exposure set to 0, 2, 4 and 8 hours with MAP <65 mmHg; 1,000 bootstrap samples (hospital-clustered in eICU-CRD).
Per database, plus a one-stage model with database fixed effects standardised to the combined cohort."""
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('def meta(')])  # COV, clean_formula, fitm
P = pd.read_pickle('final_primary_cohort.pkl')
H = [0, 2, 4, 8]; B = 1000; rng = np.random.default_rng(2026)
DBS = ['MIMIC-IV', 'eICU', 'SICdb']


def std_risks(d, formula):
    m = smf.logit(formula, d).fit(disp=0, maxiter=200)
    out = []
    for h in H:
        x = d.copy(); x['hrs65'] = h; out.append(m.predict(x).mean())
    return np.array(out)


def resample(d, cluster=None):
    if cluster is None:
        return d.iloc[rng.integers(0, len(d), len(d))]
    ids = d[cluster].unique(); pick = rng.choice(ids, len(ids))
    return pd.concat([d[d[cluster] == i] for i in pick], ignore_index=True)


print('hours MAP<65 >=8 / >=12 by database:',
      {db: (round((P[P.db == db].hrs65 >= 8).mean() * 100, 1), round((P[P.db == db].hrs65 >= 12).mean() * 100, 1)) for db in DBS})
rows = []
for db in DBS + ['Combined (one-stage)']:
    if db.startswith('Combined'):
        d = P.copy(); f = clean_formula(f'y ~ hrs65 + {COV} + C(db)', d)
    else:
        d = P[P.db == db].copy(); f = clean_formula(f'y ~ hrs65 + {COV}', d)
    est = std_risks(d, f)
    boots = []
    for b in range(B):
        if db.startswith('Combined'):  # resample within database; hospitals within eICU-CRD
            bd = pd.concat([resample(d[d.db == k], 'hospitalid' if k == 'eICU' else None) for k in DBS], ignore_index=True)
        else:
            bd = resample(d, 'hospitalid' if db == 'eICU' else None)
        try:
            boots.append(std_risks(bd, f))
        except Exception:
            continue
    boots = np.array(boots)
    for j, h in enumerate(H):
        r_lo, r_hi = np.percentile(boots[:, j], [2.5, 97.5]) * 100
        rd = boots[:, j] - boots[:, 0]; d_lo, d_hi = np.percentile(rd, [2.5, 97.5]) * 100
        rows.append(dict(database=db, hours=h, risk=f'{est[j]*100:.1f} ({r_lo:.1f}-{r_hi:.1f})',
                         risk_difference='reference' if h == 0 else f'{(est[j]-est[0])*100:.1f} ({d_lo:.1f}-{d_hi:.1f})', n_boot=len(boots)))
    print(db, 'done', flush=True)
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv('gcomp_results.csv', index=False, encoding='utf-8-sig')
