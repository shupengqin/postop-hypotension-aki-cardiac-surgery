"""Additional sensitivity analyses added during revision (Additional file 1: Table S6 and Results).
Run after final.py, msm.py and cr_density.py."""
import warnings
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from db import conn
warnings.filterwarnings('ignore')

src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('EST = []')])  # COV, clean_formula, fitm, meta
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
P = pd.read_pickle('final_primary_cohort.pkl'); S = pd.read_pickle('final_secondary_cohort.pkl')


def orci(b, se): return f'{np.exp(b):.2f} ({np.exp(b - 1.96 * se):.2f}-{np.exp(b + 1.96 * se):.2f})'


def pooled(data, outcome, expo='hrs65', extra=''):
    bs, ses = [], []
    for db in DBS:
        d = data[(data.db == db) & data[outcome].notna()]
        m = fitm(d, f'{outcome} ~ {expo} + {COV}{extra}'); bs.append(m.params[expo]); ses.append(m.bse[expo])
    b, se, I2 = meta(bs, ses)
    return f'{orci(b, se)}, I2 {I2:.0f}%'


# 1. monitored-hours checks
P['prop65'] = P.hrs65 / P.n_map_hr * 10
print('Adjusted for monitored hours:', pooled(P, 'y', extra=' + n_map_hr'))
print('>=20 monitored hours:', pooled(P[P.n_map_hr >= 20], 'y'))
print('Proportion of hours <65 (per 10%):', pooled(P, 'y', expo='prop65'))

# 2. renal replacement therapy counted as AKI
m = P[P.db == 'MIMIC-IV']; ids = tuple(int(x) for x in m.id)
rrt = pd.read_sql(f"""select r.stay_id id, min(extract(epoch from r.charttime-i.intime)/3600) t from mimiciv_derived.rrt r
 join mimiciv_icu.icustays i using(stay_id) where r.stay_id in {ids} and r.dialysis_active=1 group by 1""", conn('mimiciv31')).set_index('id').t
cases = pd.read_pickle('sic_cases.pkl').set_index('CaseID')
R = P.copy(); R['t_rrt'] = np.where(R.db == 'MIMIC-IV', R.id.map(rrt), np.nan)
R = R[~((R.db == 'MIMIC-IV') & (R.t_rrt <= 24))].copy()      # RRT within the exposure window = early AKI
R.loc[(R.db == 'MIMIC-IV') & (R.t_rrt > 24) & (R.t_rrt <= 168), 'y'] = 1
R.loc[(R.db == 'SICdb') & (R.id.map(cases.HoursOfCRRT).fillna(0) > 0), 'y'] = 1
print('RRT counted as AKI: n', len(R), 'events', int(R.y.sum()), pooled(R, 'y'))

# 3. small-sample pooling (Hartung-Knapp-Sidik-Jonkman) and one-stage model
E = pd.read_pickle('final_estimates.pkl')


def hksj(b, se):
    b, se = np.asarray(b), np.asarray(se); k = len(b); w = 1 / se**2
    bf = (w * b).sum() / w.sum(); Q = (w * (b - bf)**2).sum(); tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (se**2 + tau2); br = (wr * b).sum() / wr.sum()
    s = max(np.sqrt((wr * (b - br)**2).sum() / (k - 1) / wr.sum()), np.sqrt(1 / wr.sum()))  # no narrower than DerSimonian-Laird
    t = stats.t.ppf(.975, k - 1)
    return f'{np.exp(br):.2f} ({np.exp(br - t * s):.2f}-{np.exp(br + t * s):.2f})'


for an in ['Per 1 h MAP<65', '>=3 h vs 0 h MAP<65', 'Per 1 h MAP<60', 'Per 1 h MAP<55']:
    e = E[(E.analysis == an) & (E.db != 'Pooled')]; print('HKSJ', an, hksj(e.b, e.se))
msm = pd.read_pickle('msm_allres.pkl')['Primary: 6-h intervals, MAP<65']
print('HKSJ MSM per interval', hksj([r['msm_b'] for r in msm], [r['msm_se'] for r in msm]))
m1 = smf.logit(f'y ~ hrs65 + {COV} + C(db)', P).fit(disp=0)
print('One-stage model (database fixed effect):', orci(m1.params['hrs65'], m1.bse['hrs65']))

# 4. early AKI (excluded from the primary analysis)
S['early'] = (S.aki_early.fillna(0) >= 1).astype(int)
print('Early AKI:', int(S.early.sum()), f'of {len(S)}', pooled(S, 'early'))

# 5. hospital mortality in both cohorts (exploratory)
print('Mortality, eligible cohort:', int(S.death.sum()), 'deaths', pooled(S, 'death'))
print('Mortality, primary cohort:', int(P.death.sum()), 'deaths', pooled(P, 'death'))

# 6. MIMIC-IV: mean perfusion pressure (MAP - CVP) and adjustment for central venous pressure
cvp = pd.read_sql(f"""select c.stay_id id, floor(extract(epoch from c.charttime-i.intime)/3600)::int hr, avg(c.valuenum) cvp
 from mimiciv_icu.chartevents c join mimiciv_icu.icustays i using(stay_id)
 where c.stay_id in {ids} and c.itemid=220074 and c.valuenum between 0 and 40
 and c.charttime>=i.intime and c.charttime<i.intime+interval '24 hour' group by 1,2""", conn('mimiciv31'))
H = pd.read_pickle('hourly_map.pkl'); H = H[H.db == 'MIMIC-IV'].merge(cvp, on=['id', 'hr']); H['mpp'] = H['map'] - H.cvp
f = H.groupby('id').agg(n_mpp=('mpp', 'size'), hrs_mpp60=('mpp', lambda s: (s < 60).sum()), mean_cvp=('cvp', 'mean')).reset_index()
d = m.merge(f, on='id'); d = d[d.n_mpp >= 6]
for lab, form, term in [('per 1 h MPP<60', f'y ~ hrs_mpp60 + n_mpp + {COV}', 'hrs_mpp60'),
                        ('per 1 h MAP<65 + mean CVP', f'y ~ hrs65 + mean_cvp + {COV}', 'hrs65'),
                        ('mean CVP per 1 mmHg', f'y ~ hrs65 + mean_cvp + {COV}', 'mean_cvp')]:
    mm = fitm(d, form); print(f'MIMIC-IV (n={len(d)}) {lab}:', orci(mm.params[term], mm.bse[term]))

# 7. MSM: intervals without MAP recordings, and restriction to fully monitored patients
exec(open('msm.py', encoding='utf-8').read().split('if __name__')[0])
mco = pd.read_pickle('mimic_co.pkl').set_index('stay_id'); eco = pd.read_pickle('eicu_co.pkl').set_index('patientunitstayid')
los = {'MIMIC-IV': mco.los * 24, 'eICU': eco.unitdischargeoffset / 60, 'SICdb': (cases.TimeOfStay - cases.ICUOffset.fillna(0)) / 3600}
keep = []
for db in DBS:
    g, p, K = panel(db, 6, 65)
    un = g[g.monitored == 0].copy(); after = un.id.map(los[db]) < un.k * 6
    print(f'{db}: {len(un)} of {len(g)} intervals without MAP ({un.id.nunique()} patients); after ICU transfer {int(after.sum())}, during ICU stay {int((~after).sum())}')
    keep += [(db, i) for i in p.id if i not in set(un.id)]
P = P.merge(pd.DataFrame(keep, columns=['db', 'id']), on=['db', 'id'])  # msm.panel reads the global P
res = [fit_msm(db) for db in DBS]
b, se, I2 = meta([r['msm_b'] for r in res], [r['msm_se'] for r in res])
print('MSM, fully monitored patients: n', sum(r['n'] for r in res), orci(b, se), f'I2 {I2:.0f}%')
