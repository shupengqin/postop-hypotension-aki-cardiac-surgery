"""MSM weight diagnostics: effective sample size and outcome models with no truncation,
1st-99th (primary) and 5th-95th percentile truncation of the cumulative stabilised weights."""
import warnings
import numpy as np, pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
warnings.filterwarnings('ignore')
exec(open('msm.py', encoding='utf-8').read().split('if __name__')[0])  # panel, drop_sparse, meta, orci, BASE, DBS


def weights(db):
    g, p, K = panel(db, 6, 65)
    den_f = drop_sparse(f'A ~ C(k) + A_prev + cr(map_prev, df=4) + cr(hr_prev, df=3) + vaso_prev + lact_last + hb_last + map_prev_m + hr_prev_m + lact_last_m + hb_last_m + {BASE}', g)
    gm = g[g.monitored == 1]
    den = smf.logit(den_f, gm).fit(disp=0, maxiter=300); num = smf.logit(f'A ~ C(k) + A_prev + {BASE}', gm).fit(disp=0, maxiter=300)
    pd_ = den.predict(g).clip(1e-3, 1 - 1e-3); pn = num.predict(g).clip(1e-3, 1 - 1e-3)
    g['ratio'] = np.where(g.monitored == 0, 1.0, np.where(g.A == 1, pn / pd_, (1 - pn) / (1 - pd_)))
    sw = g.groupby('id').ratio.prod()
    d = p.set_index('id').join(g.groupby('id').A.sum().rename('cumA')).join(sw.rename('sw_raw')).reset_index()
    d['weight'] = d.weight.fillna(d.weight.median())
    return d


rows, est = [], {k: ([], []) for k in ['none', '1-99', '5-95']}
for db in DBS:
    d = weights(db)
    for lab, q in [('none', None), ('1-99', (.01, .99)), ('5-95', (.05, .95))]:
        w = d.sw_raw if q is None else d.sw_raw.clip(*d.sw_raw.quantile(list(q)))
        ess = w.sum()**2 / (w**2).sum()
        m = smf.glm(drop_sparse(f'y ~ cumA + {BASE}', d), d, family=sm.families.Binomial(), var_weights=w).fit(cov_type='HC0')
        b, se = m.params['cumA'], m.bse['cumA']; est[lab][0].append(b); est[lab][1].append(se)
        rows.append(dict(database=db, truncation=lab, mean_w=round(w.mean(), 2), max_w=round(w.max(), 1), ESS=int(round(ess)),
                         ESS_pct=round(100 * ess / len(d), 1), OR=orci(b, se)))
for lab, (bs, ses) in est.items():
    b, se, I2 = meta(bs, ses); rows.append(dict(database='Pooled', truncation=lab, OR=orci(b, se)))
R = pd.DataFrame(rows); print(R.to_string(index=False)); R.to_csv('msm_weight_diag.csv', index=False, encoding='utf-8-sig')
