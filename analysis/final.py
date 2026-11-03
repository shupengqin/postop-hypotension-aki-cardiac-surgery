"""Final analysis: early post-cardiac-surgery hypotension and AKI, MIMIC-IV / eICU-CRD / SICdb.
Primary outcome: KDIGO-creatinine AKI 24 h-7 d in patients without AKI in the first 24 h (exposure window)."""
import pandas as pd, numpy as np, warnings, patsy
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.experimental import enable_iterative_imputer  # noqa
from sklearn.impute import IterativeImputer
warnings.filterwarnings('ignore')
pd.set_option('display.width', 250)
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
DBLAB = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'SICdb': 'SICdb'}

raw = pd.read_pickle('analytic_raw.pkl').reset_index()
cases = pd.read_pickle('sic_cases.pkl').set_index('CaseID')

# ---------------- cohort flow
flow = {}
steps = []
for db in DBS:
    g = raw[raw.db == db]; f = [('First ICU stay after cardiac surgery, age >=18 y', len(g))]
    g = g[g.surg != 'other']; f.append(('Other cardiac surgery (not CABG/valve)', len(g)))
    g = g[g.esrd != 1]; f.append(('End-stage kidney disease', len(g)))
    g = g[g.base_cr.notna() & (g.base_cr < 4)]; f.append(('No baseline creatinine or baseline >=4 mg/dL', len(g)))
    g = g[g.n_map_hr >= 6]; f.append(('<6 hourly MAP values in first 24 h', len(g)))
    g = g[g.aki_late.notna()]; f.append(('No creatinine measured 24 h-7 d', len(g)))
    S_db = g.copy()  # secondary cohort (any AKI 0-7 d)
    g = g[g.aki_early.fillna(0) == 0]; f.append(('AKI within first 24 h', len(g)))
    flow[db] = f
    steps.append((S_db, g))
S = pd.concat([s for s, _ in steps]); P = pd.concat([p for _, p in steps])
print({db: f for db, f in flow.items()})


def prep(A):
    A = A.copy()
    A['y'] = (A.aki_late >= 1).astype(int)            # primary
    A['y23'] = (A.aki_late >= 2).astype(int)           # late AKI stage 2-3
    A['aki_any'] = (A.aki_stage >= 1).astype(int)      # any AKI 0-7 d
    A['y_roll'] = (A.aki_late_roll >= 1).astype(int)   # sensitivity: KDIGO 48-h rolling window
    A['hrs65_cat'] = pd.cut(A.hrs65, [-1, 0, 2, 100], labels=['0 h', '1-2 h', '>=3 h'])
    A['b_lt55'] = A.hrs55; A['b55_59'] = A.hrs60 - A.hrs55; A['b60_64'] = A.hrs65 - A.hrs60
    A['b70_74'] = A.hrs75 - A.hrs70; A['b_ge75'] = A.n_map_hr - A.hrs75
    for v in ['weight', 'lact_max', 'hb_min']:
        A[v + '_miss'] = A[v].isna().astype(int)
        A[v + '_raw'] = A[v]
        A[v] = A.groupby('db')[v].transform(lambda s: s.fillna(s.median()))
    A['lact_max'] = A.lact_max.clip(upper=15)
    return A


P = prep(P); S = prep(S)
COV = 'age + female + weight + C(surg) + base_cr + dm + ckd + htn + vaso24 + lact_max + hb_min + lact_max_miss + hb_min_miss + weight_miss'


def clean_formula(f, d):
    for v in ['lact_max_miss', 'hb_min_miss', 'weight_miss', 'dm', 'ckd', 'htn', 'vaso24', 'female']:
        if v in d and f' + {v}' in f and min((d[v] == 1).sum(), (d[v] == 0).sum()) < 20:
            f = f.replace(f' + {v}', '')
    if 'C(surg)' in f and d.surg.nunique() < 2: f = f.replace(' + C(surg)', '')
    return f


def fitm(d, f, **kw):
    return smf.logit(clean_formula(f, d), d).fit(disp=0, maxiter=300, **kw)


def meta(bs, ses):
    bs, ses = np.array(bs), np.array(ses); w = 1 / ses**2
    bf = (w * bs).sum() / w.sum(); Q = (w * (bs - bf)**2).sum(); k = len(bs)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (ses**2 + tau2); br = (wr * bs).sum() / wr.sum(); ser = np.sqrt(1 / wr.sum())
    return br, ser, (max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0)


EST = []  # long-format estimates: analysis, db, b, se


def est(label, outcome, term, expo, data, cov=COV, dbs=DBS, pool=True, group='main'):
    bs, ses = [], []
    for db in dbs:
        d = data[data.db == db]
        if outcome == 'death': d = d[d.death.notna()]
        m = fitm(d, f'{outcome} ~ {expo} + {cov}')
        b, se = m.params[term], m.bse[term]
        bs.append(b); ses.append(se)
        EST.append(dict(group=group, analysis=label, db=db, b=b, se=se, n=len(d), events=int(d[outcome].sum())))
    if pool and len(bs) > 1:
        br, ser, I2 = meta(bs, ses)
        EST.append(dict(group=group, analysis=label, db='Pooled', b=br, se=ser, I2=I2,
                        n=int(sum(e['n'] for e in EST if e['analysis'] == label and e['db'] != 'Pooled')),
                        events=int(sum(e['events'] for e in EST if e['analysis'] == label and e['db'] != 'Pooled'))))


# ---------------- primary and secondary
est('Per 1 h MAP<65', 'y', 'hrs65', 'hrs65', P)
est('1-2 h vs 0 h MAP<65', 'y', 'C(hrs65_cat)[T.1-2 h]', 'C(hrs65_cat)', P)
est('>=3 h vs 0 h MAP<65', 'y', 'C(hrs65_cat)[T.>=3 h]', 'C(hrs65_cat)', P)
est('TWA-MAP<65, per 1 mmHg', 'y', 'twa65', 'twa65', P)
for t in [55, 60, 65, 70, 75]:
    est(f'Per 1 h MAP<{t}', 'y', f'hrs{t}', f'hrs{t}', P, group='threshold')
BANDS = ['b_lt55', 'b55_59', 'b60_64', 'b70_74', 'b_ge75']
for b in BANDS:
    est(f'band:{b}', 'y', b, ' + '.join(BANDS) + ' + n_map_hr', P, group='band')
est('Late AKI stage 2-3', 'y23', 'hrs65', 'hrs65', P, group='secondary')
est('Any AKI 0-7 d (incl. early AKI)', 'aki_any', 'hrs65', 'hrs65', S, group='secondary')
est('Hospital mortality', 'death', 'hrs65', 'hrs65', S, group='secondary')

# ---------------- sensitivity
allsurg = []
for db in DBS:
    g = raw[raw.db == db]
    g = g[(g.esrd != 1) & g.base_cr.notna() & (g.base_cr < 4) & (g.n_map_hr >= 6) & g.aki_late.notna() & (g.aki_early.fillna(0) == 0)]
    allsurg.append(g)
AS = prep(pd.concat(allsurg))
est('Including other cardiac surgery', 'y', 'hrs65', 'hrs65', AS, group='sens')
est('KDIGO 48-h rolling-window AKI definition', 'y_roll', 'hrs65', 'hrs65', P[P.aki_early_roll.fillna(0) == 0], group='sens')
est('Pre-operative baseline creatinine only', 'y', 'hrs65', 'hrs65', P[P.base_pre == 1], group='sens')
est('Not adjusted for vasoactive agents', 'y', 'hrs65', 'hrs65', P, cov=COV.replace(' + vaso24', ''), group='sens')
est('Lactate removed from model', 'y', 'hrs65', 'hrs65', P, cov=COV.replace(' + lact_max', '').replace(' + lact_max_miss', ''), group='sens')
est('Minimal model (age, sex, surgery, baseline Cr)', 'y', 'hrs65', 'hrs65', P, cov='age + female + C(surg) + base_cr', group='sens')
# multiple imputation
mi_cols = ['age', 'female', 'weight_raw', 'base_cr', 'dm', 'ckd', 'htn', 'vaso24', 'lact_max_raw', 'hb_min_raw', 'hrs65', 'y']
bs, ses = [], []
for db in DBS:
    d = P[P.db == db].copy(); qs, us = [], []
    for m in range(10):
        dd = d.copy(); dd[mi_cols] = IterativeImputer(random_state=m, sample_posterior=True, max_iter=10).fit_transform(d[mi_cols])
        dd['lact_max_raw'] = dd.lact_max_raw.clip(0.3, 15)
        mm = smf.logit('y ~ hrs65 + age + female + weight_raw + C(surg) + base_cr + dm + ckd + htn + vaso24 + lact_max_raw + hb_min_raw', dd).fit(disp=0)
        qs.append(mm.params['hrs65']); us.append(mm.bse['hrs65']**2)
    b = np.mean(qs); se = np.sqrt(np.mean(us) + 1.1 * np.var(qs, ddof=1))
    EST.append(dict(group='sens', analysis='Multiple imputation (MICE, m=10)', db=db, b=b, se=se, n=len(d), events=int(d.y.sum()))); bs.append(b); ses.append(se)
br, ser, I2 = meta(bs, ses); EST.append(dict(group='sens', analysis='Multiple imputation (MICE, m=10)', db='Pooled', b=br, se=ser, I2=I2, n=len(P), events=int(P.y.sum())))
# eICU hospital-clustered SE
d = P[P.db == 'eICU']; m = fitm(d, f'y ~ hrs65 + {COV}', cov_type='cluster', cov_kwds={'groups': d.hospitalid.astype(int)})
EST.append(dict(group='sens', analysis='eICU, hospital-clustered SE', db='eICU', b=m.params['hrs65'], se=m.bse['hrs65'], n=len(d), events=int(d.y.sum())))
# SICdb surgery-specific adjustment
s = P[P.db == 'SICdb'].copy(); s['cpb'] = s.id.map(cases.HeartSurgeryCPBTime); s['xcl'] = s.id.map(cases.HeartSurgeryCrossClampTime); s['saps3'] = s.id.map(cases.saps3)
ss = s[s.cpb.notna() & s.xcl.notna() & s.nyha.notna()]
for lab, f in [('SICdb subset, base model', f'y ~ hrs65 + {COV}'), ('SICdb + CPB, cross-clamp time, NYHA', f'y ~ hrs65 + cpb + xcl + C(nyha) + {COV}'),
               ('SICdb + CPB, cross-clamp, NYHA, SAPS3', f'y ~ hrs65 + cpb + xcl + C(nyha) + saps3 + {COV}')]:
    m = fitm(ss, f); EST.append(dict(group='sens', analysis=lab, db='SICdb', b=m.params['hrs65'], se=m.bse['hrs65'], n=len(ss), events=int(ss.y.sum())))
# MIMIC vasopressor intensity
ne = pd.read_pickle('mimic_ne.pkl').set_index('stay_id').ned
mi = P[P.db == 'MIMIC-IV'].copy(); mi['ned'] = mi.id.map(ne).fillna(0)
mi['ne_grp'] = pd.cut(mi.ned, [-1, 0, 0.1, 100], labels=['none', 'le0.1', 'gt0.1'])
c2 = COV.replace(' + vaso24', '')
for gname, lab in [('none', 'no norepinephrine-eq'), ('le0.1', 'NE-eq <=0.1 ug/kg/min'), ('gt0.1', 'NE-eq >0.1 ug/kg/min')]:
    d = mi[mi.ne_grp == gname]; m = fitm(d, f'y ~ hrs65 + {c2}')
    EST.append(dict(group='ne', analysis=f'MIMIC-IV, {lab}', db='MIMIC-IV', b=m.params['hrs65'], se=m.bse['hrs65'], n=len(d), events=int(d.y.sum())))
p_ne = stats.chi2.sf(2 * (fitm(mi, f'y ~ hrs65 * C(ne_grp) + {c2}').llf - fitm(mi, f'y ~ hrs65 + C(ne_grp) + {c2}').llf), 2)

# ---------------- subgroups (pooled; interaction p from DB-stratified pooled model)
SUB = [('Age', 'age_g', {'<70 y': lambda d: d.age < 70, '>=70 y': lambda d: d.age >= 70}),
       ('Sex', 'sex_g', {'Male': lambda d: d.female == 0, 'Female': lambda d: d.female == 1}),
       ('Surgery', 'surg_g', {'CABG': lambda d: d.surg == 'CABG', 'Valve': lambda d: d.surg == 'valve', 'CABG+valve': lambda d: d.surg == 'CABG+valve'}),
       ('Kidney function', 'kid_g', {'CKD or Cr>=1.2': lambda d: (d.ckd == 1) | (d.base_cr >= 1.2), 'No CKD, Cr<1.2': lambda d: ~((d.ckd == 1) | (d.base_cr >= 1.2))}),
       ('Diabetes', 'dm_g', {'Yes': lambda d: d.dm == 1, 'No': lambda d: d.dm == 0}),
       ('Hypertension', 'htn_g', {'Yes': lambda d: d.htn == 1, 'No': lambda d: d.htn == 0}),
       ('Vasoactive agent 0-24 h', 'vaso_g', {'Yes': lambda d: d.vaso24 == 1, 'No': lambda d: d.vaso24 == 0})]
pint = {}
for name, var, levels in SUB:
    P[var] = np.select([fn(P) for fn in levels.values()], list(levels.keys()), default='NA')
    for lev, fn in levels.items():
        dd = P[fn(P)]
        dbs = [db for db in DBS if (dd.db == db).sum() >= 100 and dd[dd.db == db].y.sum() >= 15]
        cov = COV
        if name == 'Surgery': cov = cov.replace(' + C(surg)', '')
        if name == 'Vasoactive agent 0-24 h': cov = cov.replace(' + vaso24', '')
        est(f'{name}|{lev}', 'y', 'hrs65', 'hrs65', dd, cov=cov, dbs=dbs, pool=len(dbs) > 1, group='subgroup')
        if len(dbs) == 1: EST[-1] = {**EST[-1]}  # single-database subgroup keeps DB estimate
    sub = P[P[var] != 'NA']
    drop = {'Sex': ' + female', 'Surgery': ' + C(surg)', 'Diabetes': ' + dm', 'Hypertension': ' + htn', 'Vasoactive agent 0-24 h': ' + vaso24'}
    cov = COV.replace(drop[name], '') if name in drop else COV
    m1 = smf.logit(f'y ~ hrs65 * C({var}) + C(db) + {cov}', sub).fit(disp=0, maxiter=300)
    m0 = smf.logit(f'y ~ hrs65 + C({var}) + C(db) + {cov}', sub).fit(disp=0, maxiter=300)
    pint[name] = stats.chi2.sf(2 * (m1.llf - m0.llf), len(levels) - 1)

E = pd.DataFrame(EST)
E['OR'] = np.exp(E.b); E['lo'] = np.exp(E.b - 1.96 * E.se); E['hi'] = np.exp(E.b + 1.96 * E.se)
E['p'] = 2 * stats.norm.sf(np.abs(E.b / E.se))
E.to_pickle('final_estimates.pkl')
E['OR (95% CI)'] = E.apply(lambda r: f'{r.OR:.2f} ({r.lo:.2f}-{r.hi:.2f})', axis=1)
wide = E.pivot_table(index=['group', 'analysis'], columns='db', values='OR (95% CI)', aggfunc='first', sort=False)
wide['I2 (%)'] = E[E.db == 'Pooled'].set_index(['group', 'analysis']).I2.round(0)
wide['pooled p'] = E[E.db == 'Pooled'].set_index(['group', 'analysis']).p.map(lambda x: f'{x:.2g}')
wide = wide[[c for c in ['MIMIC-IV', 'eICU', 'SICdb', 'Pooled', 'I2 (%)', 'pooled p'] if c in wide]]
print(wide.to_string()); wide.to_csv('final_results.csv', encoding='utf-8-sig')
print('p interaction (subgroups):', {k: round(v, 3) for k, v in pint.items()}, '| MIMIC NE-dose interaction p =', round(p_ne, 3))
pd.to_pickle({'pint': pint, 'p_ne': p_ne, 'flow': flow}, 'final_meta.pkl')


def evalue(orr):
    rr = np.sqrt(orr); rr = 1 / rr if rr < 1 else rr
    return rr + np.sqrt(rr * (rr - 1))
for lab in ['>=3 h vs 0 h MAP<65', 'Per 1 h MAP<55', 'Per 1 h MAP<65']:
    r = E[(E.analysis == lab) & (E.db == 'Pooled')].iloc[0]
    print(f'E-value {lab}: OR {r.OR:.2f} -> {evalue(r.OR):.2f}; CI limit {r.lo:.2f} -> {evalue(r.lo) if r.lo > 1 else 1:.2f}')

# ---------------- RCS (pooled, DB fixed effect), OR relative to mean MAP 75 mmHg
rcs = {}
for db in DBS + ['Pooled']:
    d = P if db == 'Pooled' else P[P.db == db]
    extra = ' + C(db)' if db == 'Pooled' else ''
    # constraints='center' removes the collinearity between the natural-spline basis and the intercept
    f = clean_formula(f'y ~ cr(map_mean, df={4 if db == "Pooled" else 3}, constraints="center") + {COV}{extra}', d)
    m = smf.logit(f, d).fit(disp=0, maxiter=300)
    xs = np.linspace(np.percentile(d.map_mean, 1), np.percentile(d.map_mean, 99), 100)
    nd = pd.concat([d.iloc[[0]]] * (len(xs) + 1), ignore_index=True); nd['map_mean'] = list(xs) + [75.0]
    X = patsy.build_design_matrices([m.model.data.design_info], nd, return_type='dataframe')[0]
    cols = [c for c in X.columns if c.startswith('cr(')]
    D = X[cols].values[:-1] - X[cols].values[-1]
    b = m.params[cols].values; V = m.cov_params().loc[cols, cols].values
    lp = D @ b; se = np.sqrt(np.einsum('ij,jk,ik->i', D, V, D))
    m0 = smf.logit(clean_formula(f'y ~ map_mean + {COV}{extra}', d), d).fit(disp=0)
    rcs[db] = dict(x=xs, OR=np.exp(lp), lo=np.exp(lp - 1.96 * se), hi=np.exp(lp + 1.96 * se),
                   p_nonlin=stats.chi2.sf(2 * (m.llf - m0.llf), len(cols) - 1), p_overall=stats.chi2.sf(2 * (m.llf - m.llnull), 1))
    print(db, 'RCS p-nonlinear', f"{rcs[db]['p_nonlin']:.3g}")
pd.to_pickle(rcs, 'final_rcs.pkl')

# ---------------- Table 1 by exposure category within database
def q(s): return f'{s.median():.1f} ({s.quantile(.25):.1f}-{s.quantile(.75):.1f})'
def pc(s): return f'{int(s.sum())} ({100*s.mean():.1f})'
T = {}; pv = {}
for db in DBS:
    for cat in ['0 h', '1-2 h', '>=3 h']:
        g = P[(P.db == db) & (P.hrs65_cat == cat)]
        T[(DBLAB[db], cat)] = {
            'N': f'{len(g)}', 'Age, y': q(g.age), 'Female, n (%)': pc(g.female), 'Weight, kg': q(g.weight_raw.dropna()),
            'CABG only, n (%)': pc(g.surg == 'CABG'), 'Valve only, n (%)': pc(g.surg == 'valve'), 'CABG + valve, n (%)': pc(g.surg == 'CABG+valve'),
            'Hypertension, n (%)': pc(g.htn), 'Diabetes, n (%)': pc(g.dm), 'Chronic kidney disease, n (%)': pc(g.ckd),
            'Baseline creatinine, mg/dL': q(g.base_cr), 'Vasoactive agent 0-24 h, n (%)': pc(g.vaso24),
            'Max lactate 0-24 h, mmol/L': q(g.lact_max_raw.dropna()), 'Min hemoglobin 0-24 h, g/dL': q(g.hb_min_raw.dropna()),
            'Mean MAP 0-24 h, mmHg': q(g.map_mean), 'Lowest hourly MAP, mmHg': q(g.map_min), 'Hours with MAP<65': q(g.hrs65),
            'AKI 24 h-7 d, n (%)': pc(g.y), 'AKI stage 2-3, n (%)': pc(g.y23), 'Hospital mortality, n (%)': pc(g.death.fillna(0))}
T1 = pd.DataFrame(T); T1.to_csv('final_table1.csv', encoding='utf-8-sig'); print(T1.iloc[:, :3].to_string())

# ---------------- Table 2: crude incidence and adjusted ORs by exposure category
P.to_pickle('final_primary_cohort.pkl'); S.to_pickle('final_secondary_cohort.pkl')
