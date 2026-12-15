"""Additional file 1 as a Word document: Tables S1-S6, landscape A4, one table per section."""
import pandas as pd, numpy as np
from docx import Document
from docx.shared import Pt, Cm
from docx.enum.section import WD_ORIENT
from docx.oxml.ns import qn

DBL = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'SICdb': 'SICdb', 'Pooled': 'Pooled'}
doc = Document()
st = doc.styles['Normal']; st.font.name = 'Times New Roman'; st.font.size = Pt(10)
st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman'); st.paragraph_format.space_after = Pt(3)
s = doc.sections[0]; s.orientation = WD_ORIENT.LANDSCAPE; s.page_width, s.page_height = Cm(29.7), Cm(21)
for m in ['left_margin', 'right_margin', 'top_margin', 'bottom_margin']: setattr(s, m, Cm(2))


def title(text):
    p = doc.add_paragraph(); r = p.add_run(text); r.bold = True; r.font.size = Pt(11)


def note(text):
    p = doc.add_paragraph(); r = p.add_run(text); r.font.size = Pt(8.5)


def table(df, widths=None, size=8.5, bold_rows=()):
    t = doc.add_table(rows=1, cols=len(df.columns)); t.style = 'Table Grid'
    for c, h in zip(t.rows[0].cells, df.columns):
        c.text = ''; r = c.paragraphs[0].add_run(str(h)); r.bold = True; r.font.size = Pt(size)
    for i, row in enumerate(df.itertuples(index=False)):
        cells = t.add_row().cells
        for c, v in zip(cells, row):
            r = c.paragraphs[0].add_run('' if (v is None or (isinstance(v, float) and np.isnan(v))) else str(v))
            r.font.size = Pt(size); r.bold = i in bold_rows
    if widths:
        for row in t.rows:
            for c, w in zip(row.cells, widths): c.width = Cm(w)
    return t


def clean(s):
    return (str(s).replace('>=', '≥').replace('<=', '≤').replace('ug/kg', 'µg/kg'))


p = doc.add_paragraph(); r = p.add_run('Additional file 1'); r.bold = True; r.font.size = Pt(14)
doc.add_paragraph('Early postoperative hypotension burden and acute kidney injury after cardiac surgery: an international multicentre cohort study. '
                  'Supplementary Tables S1-S7 and Figure S1.')

# ---- S1 definitions
title('Table S1. Variable definitions and source fields in each database')
d = pd.read_csv('supp_definitions.csv')
table(d.map(clean), widths=[3.2, 8.2, 7.2, 7.0], size=8)
note('CABG, coronary artery bypass grafting; ICD, International Classification of Diseases; KDIGO, Kidney Disease: Improving Global Outcomes; '
     'MAP, mean arterial pressure; RRT, renal replacement therapy; TAVR, transcatheter aortic valve replacement.')
doc.add_page_break()

# ---- S2 missing data
title('Table S2. Missing data and data availability in the primary analytic cohort')
d = pd.read_csv('supp_missing.csv').rename(columns={'Unnamed: 0': 'Variable', 'eICU': 'eICU-CRD'})
for c in ['MIMIC-IV', 'eICU-CRD', 'SICdb']:
    d[c] = [f'{v:.0f}' if lab in ('N', 'Hourly MAP values recorded (0-24 h), median', 'Creatinine measurements 0-24 h, median') else f'{v:.1f}'
            for lab, v in zip(d.Variable, d[c])]
table(d, widths=[9, 4, 4, 4])
note('Missing weight, lactate and haemoglobin values were imputed with the database-specific median plus a missing-value indicator in the primary models; '
     'multiple imputation and a model without lactate were used as sensitivity analyses.')
doc.add_page_break()

# ---- S6 eICU excluded early transfers
title('Table S3. eICU-CRD patients excluded for lack of follow-up creatinine after early ICU transfer, compared with included patients')
e = pd.read_csv('eicu_excluded_compare.csv'); e['SMD'] = e.SMD.map(lambda v: f'{v:.2f}'.replace('-0.00', '0.00'))
table(e, widths=[7, 6, 6, 2.5])
note('Excluded patients were transferred out of the ICU within 24 hours and had no creatinine measured between 24 hours and 7 days, because eICU-CRD captures '
     'laboratory values after ICU discharge for some patients only. Values are median (IQR) or %. SMD, standardised mean difference.')
doc.add_page_break()

# ---- S3 SICdb minute data
title('Table S4. Minute-level MAP exposure and AKI in SICdb')
d = pd.read_csv('supp_sic_minute.csv').fillna('')
d['P'] = d.P.map(lambda v: '' if v == '' else (f'{float(v):.3f}'))
table(d.map(clean), widths=[14, 5, 3])
note('Minute values were derived from the serialised minute data in SICdb after excluding values outside 20-200 mmHg and values deviating by more than 30 mmHg '
     'from the 5-minute rolling median. Models were adjusted for the same covariates as the primary analysis. AKI, acute kidney injury between 24 hours and 7 days; '
     'MAP, mean arterial pressure; TWA, time-weighted average.')
doc.add_page_break()

# ---- S4 all estimates
title('Table S5. Database-specific and pooled estimates for all conventional analyses')
d = pd.read_csv('final_results.csv')
grp = {'main': 'Primary exposure metrics', 'threshold': 'Hours below MAP thresholds', 'band': 'MAP bands (reference 65-69 mmHg)',
       'secondary': 'Secondary outcomes', 'sens': 'Sensitivity analyses', 'ne': 'MIMIC-IV, by maximum norepinephrine-equivalent dose (0-24 h)',
       'subgroup': 'Subgroups'}
band = {'band:b_lt55': 'Per 1 h <55 vs 65-69 mmHg', 'band:b55_59': 'Per 1 h 55-59 vs 65-69 mmHg', 'band:b60_64': 'Per 1 h 60-64 vs 65-69 mmHg',
        'band:b70_74': 'Per 1 h 70-74 vs 65-69 mmHg', 'band:b_ge75': 'Per 1 h ≥75 vs 65-69 mmHg'}
d['group'] = d.group.ffill()
d = d[~((d.group == 'threshold') & (d.analysis == 'Per 1 h MAP<65'))]  # duplicate of primary row
x = pd.read_pickle('extra_s5.pkl')  # revision analyses (extra_s5.py), placed at the end of the sensitivity block
x2 = pd.DataFrame({'group': 'sens', 'analysis': x.analysis, 'MIMIC-IV': x['MIMIC-IV'], 'eICU': x['eICU'], 'SICdb': x['SICdb'],
                   'Pooled': x['Pooled'], 'I2 (%)': x['I2'].astype(float), 'pooled p': x['p']})
last = d.index[d.group == 'sens'][-1]; pos = d.index.get_loc(last) + 1
d = pd.concat([d.iloc[:pos], x2, d.iloc[pos:]], ignore_index=True)
rows, bold = [], []
for g, sub in d.groupby('group', sort=False):
    bold.append(len(rows)); rows.append([grp.get(g, g), '', '', '', '', '', ''])
    for r in sub.itertuples(index=False):
        lab = band.get(r.analysis, r.analysis).replace('|', ': ')
        p = '' if pd.isna(r[7]) else (f'{float(r[7]):.3f}' if float(r[7]) >= 0.001 else '<0.001')
        i2 = '' if pd.isna(r[6]) else f'{float(r[6]):.0f}'
        rows.append([clean(lab)] + ['' if pd.isna(x) else x for x in r[2:6]] + [i2, p])
T = pd.DataFrame(rows, columns=['Analysis', 'MIMIC-IV OR (95% CI)', 'eICU-CRD OR (95% CI)', 'SICdb OR (95% CI)', 'Pooled OR (95% CI)', 'I², %', 'Pooled P'])
table(T, widths=[7.5, 3.6, 3.6, 3.6, 3.6, 1.6, 2.0], size=8, bold_rows=bold)
note('Unless stated otherwise, the outcome is AKI between 24 hours and 7 days, the exposure is hours with MAP <65 mmHg in the first 24 ICU hours, and the population is the primary cohort (15075 patients). '
     'Any AKI 0-7 d and hospital mortality were analysed in the eligible cohort before exclusion of early AKI (16528 patients; mortality status known for 16504, with 253 deaths); in the primary cohort the mortality estimate was 1.03 (0.99-1.08) with 166 deaths. Hospital mortality is exploratory. '
     'Models were adjusted for age, sex, weight, surgery type, baseline creatinine, diabetes, chronic kidney disease, hypertension, vasoactive agents (0-24 h), '
     'maximum lactate and minimum haemoglobin (0-24 h). Pooled estimates are from DerSimonian-Laird random-effects meta-analysis. Blank cells: not estimable or not applicable. '
     'CPB, cardiopulmonary bypass; MICE, multiple imputation by chained equations; NE-eq, norepinephrine equivalent; NYHA, New York Heart Association; SE, standard error.')
doc.add_page_break()

# ---- S7 MSM weight diagnostics
title('Table S6. Marginal structural model: weight truncation and effective sample size')
w = pd.read_csv('msm_weight_diag.csv')
w['database'] = w.database.replace({'eICU': 'eICU-CRD'}); w['truncation'] = w.truncation.replace({'none': 'None', '1-99': '1st-99th percentile (primary)', '5-95': '5th-95th percentile'})
w = w.rename(columns={'database': 'Database', 'truncation': 'Truncation', 'mean_w': 'Mean weight', 'max_w': 'Maximum weight', 'ESS': 'Effective sample size',
                      'ESS_pct': 'ESS, % of cohort', 'OR': 'OR per 6-h interval (95% CI)'})
for c, fmt in [('Mean weight', '{:.2f}'), ('Maximum weight', '{:.1f}'), ('ESS, % of cohort', '{:.1f}')]:
    w[c] = w[c].map(lambda v, fmt=fmt: '' if pd.isna(v) else fmt.format(v))
w['Effective sample size'] = w['Effective sample size'].map(lambda v: '' if pd.isna(v) else f'{v:.0f}')
table(w, widths=[3, 5, 2.5, 2.5, 3, 2.5, 5])
note('Cumulative stabilised weights per patient (primary specification: 6-hour intervals, MAP <65 mmHg). Effective sample size = (sum of weights)^2 / sum of squared weights. '
     'Pooled rows: random-effects estimates across databases.')
doc.add_page_break()

# ---- S5 MSM
title('Table S7. Marginal structural models: estimates and weight diagnostics')
d = pd.read_csv('msm_results.csv').rename(columns={'Unnamed: 0': 'Estimate'}).set_index('Estimate')
keep = [k for k in d.index if not k.endswith(' p')]
d = d.loc[keep]
d.index = [k.replace('Baseline-adjusted (per interval)', 'Baseline-adjusted, per interval:').replace('MSM-IPTW (per interval)', 'MSM-IPTW, per interval:')
            .replace('eICU', 'eICU-CRD').replace(' I2', ' I², %').replace('MSM ', 'MSM, ').replace(' intervals pooled', ' intervals (pooled)') for k in d.index]
d.columns = [clean(c).replace('Primary: ', 'Primary: ') for c in d.columns]
d = d.reset_index().rename(columns={'index': 'Estimate'})
table(d.map(clean), widths=[7.0, 3.8, 3.8, 3.8, 3.8, 4.2], size=8)
R = pd.read_pickle('msm_allres.pkl')['Primary: 6-h intervals, MAP<65']
diag = []
for r in R:
    b = r['balance']
    diag.append([DBL[r['db']], f"{r['sw_mean']:.2f}", f"{r['sw_sd']:.2f}", f"{r['sw_p99']:.1f}", f"{r['sw_max']:.1f}",
                 *[f"{abs(b[k][0]):.2f} / {abs(b[k][1]):.2f}" for k in ['map_prev', 'hr_prev', 'vaso_prev', 'lact_last', 'hb_last']]])
doc.add_paragraph()
title('Weight diagnostics and covariate balance (primary specification: 6-hour intervals, MAP <65 mmHg)')
table(pd.DataFrame(diag, columns=['Database', 'Mean SW', 'SD of SW', '99th percentile SW', 'Maximum SW', 'MAP prior 6 h', 'Heart rate prior 6 h',
                                  'Vasoactive prior 6 h', 'Last lactate', 'Last haemoglobin']), size=8)
note('Estimates for MAP <55 mmHg by number of hypotensive intervals are unstable because of sparse data. '
     'Odds ratios are per 6-hour interval with any hour of mean MAP below the threshold (3-hour intervals: per 3-hour interval), or for the number of hypotensive '
     'intervals versus none. Stabilised weights (SW) were truncated at the 1st and 99th percentiles; untruncated values are shown. Balance columns show absolute '
     'standardised mean differences unweighted / weighted, within strata of prior exposure. IPTW, inverse probability of treatment weighting; MSM, marginal structural model.')
doc.add_page_break()

# ---- Figure S1 DAG
title('Figure S1. Directed acyclic graph of the assumed relations between exposure, outcome and covariates')
doc.add_picture('Figure_S1_DAG.png', width=Cm(22))
note('Post-exposure variables (vasoactive support, lactate, haemoglobin) may act as both confounders and mediators: the primary model adjusts for them, the '
     'pre-exposure model does not, and the marginal structural model handles them as time-varying confounders. Dashed boxes and arrows denote factors not measured in all databases; central venous pressure was measured and analysed only in MIMIC-IV.')

doc.save('Additional_file_1.docx'); print('ok')
