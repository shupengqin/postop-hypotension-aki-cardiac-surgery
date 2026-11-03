"""Database-specific estimates for the sensitivity analyses added in revision (rows appended to Additional file 1: Table S5)."""
import warnings
import numpy as np, pandas as pd
from scipy import stats
import statsmodels.formula.api as smf
from db import conn
warnings.filterwarnings('ignore')
src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('EST = []')])  # COV, clean_formula, fitm, meta
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
P = pd.read_pickle('final_primary_cohort.pkl'); S = pd.read_pickle('final_secondary_cohort.pkl')
PRE = 'age + female + weight + C(surg) + base_cr + dm + ckd + htn + weight_miss'


def ci(b, se): return f'{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f})'


rows = []


def add(label, data, outcome='y', cov=COV):
    bs, ses, r = [], [], {'analysis': label}
    for db in DBS:
        m = fitm(data[(data.db == db) & data[outcome].notna()], f'{outcome} ~ hrs65 + {cov}')
        bs.append(m.params['hrs65']); ses.append(m.bse['hrs65']); r[db] = ci(bs[-1], ses[-1])
    b, se, I2 = meta(bs, ses)
    r.update({'Pooled': ci(b, se), 'I2': f'{I2:.0f}', 'p': 2 * stats.norm.sf(abs(b / se))}); rows.append(r)


add('Pre-exposure covariates only', P, cov=PRE)
cd = pd.read_pickle('cr_density.pkl')
D = P.merge(cd, on=['db', 'id']); D['log_ncr'] = np.log1p(D.n_cr)
add('Adjusted for number of creatinine measurements 24 h-7 d', D, cov=COV + ' + log_ncr')
dd = D[D.daily].copy(); dd['y72'] = dd.y72.fillna(0).astype(int)
add('AKI 24-72 h, creatinine on days 2 and 3', dd, outcome='y72')
# renal replacement therapy counted as AKI
m = P[P.db == 'MIMIC-IV']; ids = tuple(int(x) for x in m.id)
rrt = pd.read_sql(f"""select r.stay_id id, min(extract(epoch from r.charttime-i.intime)/3600) t from mimiciv_derived.rrt r
 join mimiciv_icu.icustays i using(stay_id) where r.stay_id in {ids} and r.dialysis_active=1 group by 1""", conn('mimiciv31')).set_index('id').t
cases = pd.read_pickle('sic_cases.pkl').set_index('CaseID')
R = P.copy(); R['t_rrt'] = np.where(R.db == 'MIMIC-IV', R.id.map(rrt), np.nan)
R = R[~((R.db == 'MIMIC-IV') & (R.t_rrt <= 24))].copy()
R.loc[(R.db == 'MIMIC-IV') & (R.t_rrt > 24) & (R.t_rrt <= 168), 'y'] = 1
R.loc[(R.db == 'SICdb') & (R.id.map(cases.HoursOfCRRT).fillna(0) > 0), 'y'] = 1
add('Renal replacement therapy counted as AKI', R)
# MIMIC-IV surgery-to-ICU timing
mco = pd.read_pickle('mimic_co.pkl').set_index('stay_id'); hids = tuple(int(x) for x in m.id.map(mco.hadm_id))
pr = pd.read_sql(f"""select hadm_id, min(chartdate) d from mimiciv_hosp.procedures_icd where hadm_id in {hids} and (
 (icd_version=9 and (icd_code like '361%' or icd_code like '351%' or icd_code like '352%')) or
 (icd_version=10 and (substr(icd_code,1,4) in ('0210','0211','0212','0213') or (substr(icd_code,1,4) in ('02RF','02RG','02RH','02RJ','02QF','02QG','02QH','02QJ') and substr(icd_code,5,1) in ('0','4')))))
 group by 1""", conn('mimiciv31')).set_index('hadm_id').d
gap = (pd.to_datetime(m.id.map(mco.intime)).dt.normalize() - pd.to_datetime(m.id.map(mco.hadm_id).map(pr))).dt.days
print('MIMIC gaps: before surgery', int((gap < 0).sum()), '| >1 day', int((gap > 1).sum()), '| missing date', int(gap.isna().sum()))
add('Excluding MIMIC-IV patients not admitted to the ICU on the day of or after surgery', P[~((P.db == 'MIMIC-IV') & P.id.isin(m.id[~gap.between(0, 1)]))])
S['early'] = (S.aki_early.fillna(0) >= 1).astype(int)
add('Early AKI within 24 h (eligible cohort; exposure and outcome overlap)', S, outcome='early')
X = pd.DataFrame(rows); print(X.to_string(index=False)); X.to_pickle('extra_s5.pkl')
