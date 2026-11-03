"""Round-5 review: pre-exposure-only model, eICU-CRD hospital distribution and excluded early-transfer patients,
MIMIC-IV timing of surgery relative to ICU admission."""
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from db import conn
warnings.filterwarnings('ignore')
src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('EST = []')])  # COV, clean_formula, fitm, meta
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
P = pd.read_pickle('final_primary_cohort.pkl')


def orci(b, se): return f'{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f})'


def pooled(data, cov, outcome='y'):
    bs, ses, per = [], [], []
    for db in DBS:
        m = fitm(data[data.db == db], f'{outcome} ~ hrs65 + {cov}'); bs.append(m.params['hrs65']); ses.append(m.bse['hrs65']); per.append(orci(bs[-1], ses[-1]))
    b, se, I2 = meta(bs, ses); return f'{orci(b, se)}, I2 {I2:.0f}% | ' + '; '.join(f'{d} {o}' for d, o in zip(DBS, per))


# 1. pre-exposure covariates only (drop vasoactive agents, lactate, haemoglobin measured during 0-24 h)
PRE = 'age + female + weight + C(surg) + base_cr + dm + ckd + htn + weight_miss'
print('Pre-exposure model:', pooled(P, PRE))

# 2. eICU-CRD hospitals and excluded early-transfer patients
e = P[P.db == 'eICU']; n = e.groupby('hospitalid').size()
print(f'eICU hospitals: {len(n)}; patients per hospital median {n.median():.0f} (IQR {n.quantile(.25):.0f}-{n.quantile(.75):.0f}; range {n.min()}-{n.max()})')
raw = pd.read_pickle('analytic_raw.pkl').reset_index(); eco = pd.read_pickle('eicu_co.pkl').set_index('patientunitstayid')
g = raw[(raw.db == 'eICU') & (raw.surg != 'other') & (raw.esrd != 1) & raw.base_cr.notna() & (raw.base_cr < 4) & (raw.n_map_hr >= 6)].copy()
g['los_h'] = g.id.map(eco.unitdischargeoffset / 60)
exc = g[g.aki_late.isna() & (g.los_h < 24)]
inc = g[g.id.isin(e.id)]
aps = pd.read_sql(f"""select patientunitstayid id, max(apachescore) aps from apachepatientresult
 where patientunitstayid in {tuple(int(x) for x in pd.concat([exc.id, inc.id]))} and apachescore > 0 group by 1""", conn('eicu')).set_index('id').aps
for d in (exc, inc):
    d['apache'] = d.id.map(aps); d['cabg'] = (d.surg == 'CABG').astype(int); d['any65'] = (d.hrs65 > 0).astype(int)


def smd(a, b):
    a, b = a.dropna(), b.dropna(); return (a.mean() - b.mean()) / np.sqrt((a.var() + b.var()) / 2)


rows = []
for lab, c, kind in [('Age, y', 'age', 'q'), ('Female, %', 'female', 'p'), ('CABG only, %', 'cabg', 'p'), ('Baseline creatinine, mg/dL', 'base_cr', 'q'),
                     ('APACHE IV score', 'apache', 'q'), ('Hours with MAP <65 mmHg', 'hrs65', 'q'), ('Any hour MAP <65 mmHg, %', 'any65', 'p'),
                     ('Vasoactive agent 0-24 h, %', 'vaso24', 'p'), ('ICU length of stay, h', 'los_h', 'q')]:
    f = (lambda s: f'{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})') if kind == 'q' else (lambda s: f'{100 * s.mean():.1f}')
    inc_los = inc.id.map(eco.unitdischargeoffset / 60) if c == 'los_h' else inc[c]
    rows.append([lab, f(exc[c]), f(inc_los), f'{smd(exc[c], inc_los):.2f}'])
T = pd.DataFrame(rows, columns=['Characteristic', f'Excluded early transfers (n={len(exc)})', f'Included (n={len(inc)})', 'SMD'])
print(T.to_string(index=False)); T.to_csv('eicu_excluded_compare.csv', index=False, encoding='utf-8-sig')

# 3. MIMIC-IV: days between the qualifying cardiac surgery procedure and ICU admission
c = conn('mimiciv31'); m = P[P.db == 'MIMIC-IV']
mco = pd.read_pickle('mimic_co.pkl').set_index('stay_id')
hids = tuple(int(x) for x in m.id.map(mco.hadm_id))
pr = pd.read_sql(f"""select hadm_id, min(chartdate) d from mimiciv_hosp.procedures_icd where hadm_id in {hids} and (
 (icd_version=9 and (icd_code like '361%' or icd_code like '351%' or icd_code like '352%')) or
 (icd_version=10 and (substr(icd_code,1,4) in ('0210','0211','0212','0213') or (substr(icd_code,1,4) in ('02RF','02RG','02RH','02RJ','02QF','02QG','02QH','02QJ') and substr(icd_code,5,1) in ('0','4')))))
 group by 1""", c).set_index('hadm_id').d
m = m.assign(surg_date=pd.to_datetime(m.id.map(mco.hadm_id).map(pr)), icu_date=pd.to_datetime(m.id.map(mco.intime)).dt.normalize())
m['gap'] = (m.icu_date - m.surg_date).dt.days
print('MIMIC-IV surgery date available:', m.surg_date.notna().sum(), 'of', len(m))
print('gap (ICU date - surgery date) distribution:', m.gap.value_counts().sort_index().head(10).to_dict())
ok = m.gap.between(0, 1)
print(f'ICU admission on day of surgery or next day: {ok.sum()} ({ok.mean():.1%})')
P2 = P[~((P.db == 'MIMIC-IV') & P.id.isin(m[~ok].id))]
print('Excluding MIMIC-IV patients with other gaps:', len(P2), pooled(P2, COV))
