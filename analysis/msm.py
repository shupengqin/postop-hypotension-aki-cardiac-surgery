"""Marginal structural model for time-varying postoperative hypotension (first 24 ICU hours) and AKI 24 h-7 d.
The 24-h window is split into intervals. Exposure A_k = any hour with MAP below the threshold in interval k.
Time-varying confounders L_k are measured before interval k: mean MAP and heart rate in the previous interval,
vasoactive support in the previous interval, and the last lactate and haemoglobin.
Stabilised inverse-probability-of-treatment weights are truncated at the 1st/99th percentiles."""
import pandas as pd, numpy as np, warnings, sys
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
warnings.filterwarnings('ignore')
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
P = pd.read_pickle('final_primary_cohort.pkl')
H = pd.read_pickle('hourly_map.pkl'); TV = pd.read_pickle('tv_raw.pkl')
BASE = 'age + female + weight + C(surg) + base_cr + dm + ckd + htn'


def panel(db, width, thr):
    p = P[P.db == db][['id', 'y', 'age', 'female', 'weight', 'surg', 'base_cr', 'dm', 'ckd', 'htn', 'n_map_hr']].copy()
    K = 24 // width
    grid = pd.MultiIndex.from_product([p.id, range(K)], names=['id', 'k']).to_frame(index=False)
    h = H[H.db == db].copy(); h['k'] = h.hr // width
    a = h.groupby(['id', 'k']).agg(A=('map', lambda s: int((s < thr).any())), mapm=('map', 'mean'), nmon=('map', 'size')).reset_index()
    r = TV['hr'][TV['hr'].db == db].copy(); r['k'] = r.hr // width
    r = r.groupby(['id', 'k']).hrate.mean().reset_index()
    v = TV['vaso'][TV['vaso'].db == db].copy(); v['k'] = v.hr // width
    v = v.groupby(['id', 'k']).size().gt(0).astype(int).rename('vaso').reset_index()
    g = grid.merge(a, on=['id', 'k'], how='left').merge(r, on=['id', 'k'], how='left').merge(v, on=['id', 'k'], how='left')
    g['A'] = g.A.fillna(0).astype(int); g['vaso'] = g.vaso.fillna(0).astype(int); g['monitored'] = g.nmon.notna().astype(int)
    g = g.sort_values(['id', 'k'])
    grp = g.groupby('id')
    g['A_prev'] = grp.A.shift(1).fillna(0)
    g['map_prev'] = grp.mapm.shift(1); g['hr_prev'] = grp.hrate.shift(1); g['vaso_prev'] = grp.vaso.shift(1).fillna(0)
    g['map_prev'] = g.groupby('id').map_prev.ffill(); g['hr_prev'] = g.groupby('id').hr_prev.ffill()
    # last lab value before the start of interval k (pre-ICU values from 12 h before admission included)
    lab = TV['lab'][TV['lab'].db == db]
    for nm in ['lact', 'hb']:
        l = lab[lab.lab == nm].sort_values('t')
        vals = []
        for k in range(K):
            vals.append(l[l.t < k * width].groupby('id').v.last().rename(k))
        lv = pd.concat(vals, axis=1).stack().rename(nm + '_last').reset_index().rename(columns={'level_1': 'k'})
        g = g.merge(lv, on=['id', 'k'], how='left')
    for c in ['map_prev', 'hr_prev', 'lact_last', 'hb_last']:
        g[c + '_m'] = g[c].isna().astype(int); g[c] = g[c].fillna(g[c].median() if g[c].notna().any() else 0)
    g['lact_last'] = g.lact_last.clip(upper=15)
    g['map_prev'] = g.map_prev.clip(45, 110); g['hr_prev'] = g.hr_prev.clip(40, 160)
    g = g.merge(p, on='id')
    g['weight'] = g.weight.fillna(g.weight.median())
    return g, p, K


def drop_sparse(f, d):
    for v in ['map_prev_m', 'hr_prev_m', 'lact_last_m', 'hb_last_m', 'vaso_prev', 'dm', 'ckd', 'htn', 'female']:
        if f' + {v}' in f and min((d[v] == 1).sum(), (d[v] == 0).sum()) < 20: f = f.replace(f' + {v}', '')
    return f


def fit_msm(db, width=6, thr=65, restrict20=False):
    g, p, K = panel(db, width, thr)
    if restrict20:
        keep = p[p.n_map_hr >= 20].id; g = g[g.id.isin(keep)]; p = p[p.id.isin(keep)]
    den_f = drop_sparse(f'A ~ C(k) + A_prev + cr(map_prev, df=4) + cr(hr_prev, df=3) + vaso_prev + lact_last + hb_last + map_prev_m + hr_prev_m + lact_last_m + hb_last_m + {BASE}', g)
    num_f = f'A ~ C(k) + A_prev + {BASE}'
    gm = g[g.monitored == 1]  # unmonitored intervals (after ICU discharge) have A=0 by definition and contribute weight 1
    den = smf.logit(den_f, gm).fit(disp=0, maxiter=300); num = smf.logit(num_f, gm).fit(disp=0, maxiter=300)
    pd_ = den.predict(g).clip(1e-3, 1 - 1e-3); pn = num.predict(g).clip(1e-3, 1 - 1e-3)
    g['ratio'] = np.where(g.monitored == 0, 1.0, np.where(g.A == 1, pn / pd_, (1 - pn) / (1 - pd_)))
    sw = g.groupby('id').ratio.prod()
    lo, hi = sw.quantile([.01, .99]); swt = sw.clip(lo, hi)
    d = p.set_index('id').join(g.groupby('id').A.sum().rename('cumA')).join(swt.rename('sw')).reset_index()
    d['weight'] = d.weight.fillna(d.weight.median())
    d['cum_cat'] = pd.cut(d.cumA, [-1, 0, 1, 2, K], labels=['0', '1', '2', '3+'])
    out = {'db': db, 'n': len(d), 'sw_mean': sw.mean(), 'sw_sd': sw.std(), 'sw_min': sw.min(), 'sw_max': sw.max(), 'sw_p99': hi, 'K': K}
    f = drop_sparse(f'y ~ cumA + {BASE}', d)
    m_unw = smf.glm(f, d, family=sm.families.Binomial()).fit(cov_type='HC0')
    m_msm = smf.glm(f, d, family=sm.families.Binomial(), var_weights=d.sw).fit(cov_type='HC0')
    m_cat = smf.glm(drop_sparse(f'y ~ C(cum_cat) + {BASE}', d), d, family=sm.families.Binomial(), var_weights=d.sw).fit(cov_type='HC0')
    for nm, m, t in [('unweighted', m_unw, 'cumA'), ('msm', m_msm, 'cumA')]:
        out[nm + '_b'] = m.params[t]; out[nm + '_se'] = m.bse[t]
    for lev in ['1', '2', '3+']:
        t = f'C(cum_cat)[T.{lev}]'; out[f'cat{lev}_b'] = m_cat.params[t]; out[f'cat{lev}_se'] = m_cat.bse[t]
    out['dist'] = d.cum_cat.value_counts().sort_index().to_dict()
    # covariate balance of time-varying confounders: standardised mean difference by A_k, before vs after weighting
    g = g.merge(swt.rename('sw'), left_on='id', right_index=True)
    bal = {}
    for c in ['map_prev', 'hr_prev', 'vaso_prev', 'lact_last', 'hb_last']:
        sub = g[(g.k > 0) & (g.monitored == 1)]
        def _unused(w):
            a, b = sub[sub.A == 1], sub[sub.A == 0]; wa, wb = w[sub.A == 1], w[sub.A == 0]
            ma, mb = np.average(a[c], weights=wa), np.average(b[c], weights=wb)
            va = np.average((a[c] - ma)**2, weights=wa); vb = np.average((b[c] - mb)**2, weights=wb)
            return (ma - mb) / np.sqrt((va + vb) / 2)
        # per-interval weight up to k (cumulative product) for balance at interval k
        sub = sub.assign(cw=sub.groupby('id').ratio.cumprod().clip(lo, hi).values)
        res_ = []
        for ap in [0, 1]:
            ss = sub[sub.A_prev == ap]
            if ss.A.nunique() < 2: continue
            a, b = ss[ss.A == 1], ss[ss.A == 0]
            def sm_(wa, wb):
                ma, mb = np.average(a[c], weights=wa), np.average(b[c], weights=wb)
                va = np.average((a[c] - ma)**2, weights=wa); vb = np.average((b[c] - mb)**2, weights=wb)
                return (ma - mb) / np.sqrt((va + vb) / 2 + 1e-12)
            res_.append((len(ss), sm_(np.ones(len(a)), np.ones(len(b))), sm_(a.cw, b.cw)))
        n_ = sum(r[0] for r in res_)
        bal[c] = (sum(r[0] * r[1] for r in res_) / n_, sum(r[0] * r[2] for r in res_) / n_)
    out['balance'] = bal
    return out


def meta(bs, ses):
    bs, ses = np.array(bs), np.array(ses); w = 1 / ses**2
    bf = (w * bs).sum() / w.sum(); Q = (w * (bs - bf)**2).sum(); k = len(bs)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (ses**2 + tau2); br = (wr * bs).sum() / wr.sum()
    return br, np.sqrt(1 / wr.sum()), (max(0, (Q - (k - 1)) / Q) * 100 if Q > 0 else 0)


def orci(b, se): return f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})'


if __name__ == '__main__':
    specs = [('Primary: 6-h intervals, MAP<65', dict(width=6, thr=65)),
             ('6-h intervals, MAP<60', dict(width=6, thr=60)),
             ('6-h intervals, MAP<55', dict(width=6, thr=55)),
             ('3-h intervals, MAP<65', dict(width=3, thr=65)),
             ('6-h intervals, MAP<65, >=20 monitored h', dict(width=6, thr=65, restrict20=True))]
    rows, allres = [], {}
    for lab, kw in specs:
        res = [fit_msm(db, **kw) for db in DBS]; allres[lab] = res
        row = {'analysis': lab}
        for key, nm in [('unweighted', 'Baseline-adjusted (per interval)'), ('msm', 'MSM-IPTW (per interval)')]:
            for r in res: row[f'{nm} {r["db"]}'] = orci(r[key + '_b'], r[key + '_se'])
            b, se, I2 = meta([r[key + '_b'] for r in res], [r[key + '_se'] for r in res])
            row[f'{nm} pooled'] = orci(b, se); row[f'{nm} I2'] = round(I2); row[f'{nm} p'] = f'{2*stats.norm.sf(abs(b/se)):.2g}'
        for lev in ['1', '2', '3+']:
            if any(abs(r[f'cat{lev}_b']) > 5 for r in res): row[f'MSM {lev} vs 0 intervals pooled'] = 'sparse'; continue
            b, se, I2 = meta([r[f'cat{lev}_b'] for r in res], [r[f'cat{lev}_se'] for r in res])
            row[f'MSM {lev} vs 0 intervals pooled'] = orci(b, se)
        rows.append(row)
        print(lab, '| untruncated SW:', '; '.join(f"{r['db']} mean {r['sw_mean']:.2f} sd {r['sw_sd']:.2f} max {r['sw_max']:.1f} p99 {r['sw_p99']:.1f}" for r in res), flush=True)
    R = pd.DataFrame(rows).set_index('analysis').T
    pd.set_option('display.width', 250); pd.set_option('display.max_colwidth', 40)
    print(R.to_string())
    R.to_csv('msm_results.csv', encoding='utf-8-sig'); pd.to_pickle(allres, 'msm_allres.pkl')
    for r in allres['Primary: 6-h intervals, MAP<65']:
        print(r['db'], 'exposure intervals:', r['dist'])
        print('  SMD before -> after weighting:', {k: f'{v[0]:.2f}->{v[1]:.2f}' for k, v in r['balance'].items()})
