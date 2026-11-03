"""Supplementary: SICdb minute-level MAP exposure, final primary cohort and outcome (AKI 24 h-7 d)."""
import pandas as pd, numpy as np, warnings
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
src = open('final.py', encoding='utf-8').read()
exec(src[src.index('COV = '):src.index('def meta(')])  # COV, clean_formula, fitm

P = pd.read_pickle('final_primary_cohort.pkl'); s = P[P.db == 'SICdb'].copy()
S = pd.read_pickle('sic_minute.pkl'); meta_, M = S['meta'], S['min']
c = pd.read_pickle('sic_cases.pkl').set_index('CaseID'); t0 = c.ICUOffset.fillna(0)
mins = (meta_.Offset.values[:, None] - meta_.CaseID.map(t0).values[:, None] + 60 * np.arange(60)[None, :]) // 60
L = pd.DataFrame({'id': np.repeat(meta_.CaseID.values, 60), 'src': np.repeat(meta_.DataID.values, 60), 'm': mins.ravel(), 'map': M.ravel()})
L = L[(L.m >= 0) & (L.m < 1440) & L['map'].between(20, 200) & L.id.isin(s.id)]
L = L.sort_values(['id', 'src', 'm'])
L['med5'] = L.groupby(['id', 'src'])['map'].transform(lambda x: x.rolling(5, center=True, min_periods=3).median())
L = L[(L['map'] - L.med5).abs() <= 30].sort_values('src').drop_duplicates(['id', 'm'])  # arterial line preferred
F = pd.DataFrame({'n_min': L.groupby('id').size()})
for t in [55, 60, 65]:
    F[f'min{t}'] = (L['map'] < t).groupby(L.id).sum()
F['twa65_min'] = (65 - L['map']).clip(lower=0).groupby(L.id).mean()
s = s.merge(F, left_on='id', right_index=True); s = s[s.n_min >= 360]

rows = [('Patients (minute data >=6 h)', f'{len(s)}', ''),
        ('Median recorded minutes, 0-24 h', f'{s.n_min.median():.0f}', ''),
        ('Any MAP<65 detected - hourly means', f'{(s.hrs65 > 0).mean():.1%}', ''),
        ('Any MAP<65 detected - minute data', f'{(s.min65 > 0).mean():.1%}', ''),
        ('Minutes <65 in patients with 0 hourly-mean hours <65, median (IQR)',
         f"{s.loc[s.hrs65 == 0, 'min65'].median():.0f} ({s.loc[s.hrs65 == 0, 'min65'].quantile(.25):.0f}-{s.loc[s.hrs65 == 0, 'min65'].quantile(.75):.0f})", ''),
        ('Spearman correlation, hourly hours<65 vs minutes<65', f"{s[['hrs65', 'min65']].corr('spearman').iloc[0, 1]:.2f}", '')]
for t in [55, 60, 65]:
    s[f'p30_{t}'] = s[f'min{t}'] / 30
    m = fitm(s, f'y ~ p30_{t} + {COV}'); b, se = m.params[f'p30_{t}'], m.bse[f'p30_{t}']
    rows.append((f'Adjusted OR per 30 min MAP<{t} (minute data)', f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})', f'{2*__import__("scipy").stats.norm.sf(abs(b/se)):.3g}'))
m = fitm(s, f'y ~ twa65_min + {COV}'); b, se = m.params['twa65_min'], m.bse['twa65_min']
rows.append(('Adjusted OR per 1 mmHg TWA-MAP<65 (minute data)', f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})', f'{2*__import__("scipy").stats.norm.sf(abs(b/se)):.3g}'))
m = fitm(s, f'y ~ hrs65 + {COV}'); b, se = m.params['hrs65'], m.bse['hrs65']
rows.append(('Same patients, hourly data: OR per 1 h MAP<65', f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})', f'{2*__import__("scipy").stats.norm.sf(abs(b/se)):.3g}'))
R = pd.DataFrame(rows, columns=['Item', 'Value', 'P']); print(R.to_string(index=False))
R.to_csv('supp_sic_minute.csv', index=False, encoding='utf-8-sig')
