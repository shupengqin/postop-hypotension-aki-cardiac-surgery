"""Reviewer #2: outcome ascertainment. Creatinine measurement density 24 h-7 d by exposure group,
adjustment for measurement count, and AKI 24-72 h restricted to patients with daily creatinine on days 2 and 3."""
import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('EST = []')])  # COV, clean_formula, fitm, meta
P = pd.read_pickle('final_primary_cohort.pkl')

# creatinine series per database (hours from ICU admission)
mco = pd.read_pickle('mimic_co.pkl')
m = pd.read_pickle('mimic_cr.pkl')[['stay_id', 't', 'cr']].rename(columns={'stay_id': 'id'}).assign(db='MIMIC-IV')
e = pd.read_pickle('eicu_lab.pkl'); e = e[e.labname == 'creatinine'].rename(columns={'patientunitstayid': 'id', 'v': 'cr'})[['id', 't', 'cr']].assign(db='eICU')
c = pd.read_pickle('sic_cases.pkl').set_index('CaseID'); t0 = c.ICUOffset.fillna(0)
s = pd.read_pickle('sic_lab_hs.pkl'); s = s[s.LaboratoryID.isin([367, 368, 369])].copy()
s = pd.DataFrame({'id': s.CaseID, 't': (s.Offset - s.CaseID.map(t0)) / 3600, 'cr': s.LaboratoryValue, 'db': 'SICdb'})
CR = pd.concat([m, e, s]); CR = CR[CR.cr.between(0.1, 20)]
CR = CR.merge(P[['db', 'id', 'base_cr']], on=['db', 'id'])

w = CR[(CR.t > 24) & (CR.t <= 168)]
P = P.merge(w.groupby(['db', 'id']).size().rename('n_cr').reset_index(), on=['db', 'id'], how='left'); P['n_cr'] = P.n_cr.fillna(0)
P['log_ncr'] = np.log1p(P.n_cr)
# AKI 24-72 h (same KDIGO rules as primary: ratio >=1.5, or +0.3 within 48 h of admission)
x = CR[(CR.t > 24) & (CR.t <= 72)].copy()
x['ev'] = ((x.cr / x.base_cr >= 1.5) | ((x.t <= 48) & (x.cr - x.base_cr >= 0.3))).astype(int)
P = P.merge(x.groupby(['db', 'id']).ev.max().rename('y72').reset_index(), on=['db', 'id'], how='left')
d2 = CR[(CR.t > 24) & (CR.t <= 48)].groupby(['db', 'id']).size().rename('n_d2').reset_index()
d3 = CR[(CR.t > 48) & (CR.t <= 72)].groupby(['db', 'id']).size().rename('n_d3').reset_index()
P = P.merge(d2, on=['db', 'id'], how='left').merge(d3, on=['db', 'id'], how='left')
P['daily'] = (P.n_d2.fillna(0) > 0) & (P.n_d3.fillna(0) > 0)

print('Creatinine measurements 24 h-7 d, median (IQR) by hypotension category:')
for db in ['MIMIC-IV', 'eICU', 'SICdb']:
    g = P[P.db == db]
    print(' ', db, {k: f"{v.median():.0f} ({v.quantile(.25):.0f}-{v.quantile(.75):.0f})" for k, v in g.groupby('hrs65_cat').n_cr})
    print('    daily Cr on days 2-3: ', f'{g.daily.mean():.1%}')


def pooled(data, outcome, extra=''):
    bs, ses = [], []
    for db in ['MIMIC-IV', 'eICU', 'SICdb']:
        mm = fitm(data[data.db == db], f'{outcome} ~ hrs65 + {COV}{extra}'); bs.append(mm.params['hrs65']); ses.append(mm.bse['hrs65'])
    b, se, I2 = meta(bs, ses)
    return f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f}), I2 {I2:.0f}%', [f'{np.exp(bb):.2f}' for bb in bs]


print('Primary, adjusted for log number of creatinine measurements 24 h-7 d:', pooled(P, 'y', ' + log_ncr'))
dd = P[P.daily].copy(); dd['y72'] = dd.y72.fillna(0).astype(int)
print('AKI 24-72 h, patients with creatinine on both day 2 and day 3: n =', len(dd), 'events =', int(dd.y72.sum()), pooled(dd, 'y72'))
P[['db', 'id', 'n_cr', 'daily', 'y72']].to_pickle('cr_density.pkl')
