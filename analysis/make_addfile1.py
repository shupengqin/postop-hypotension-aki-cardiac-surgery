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
doc.add_paragraph('Early postoperative hypotension and acute kidney injury after cardiac surgery: an international three-database cohort study. '
                  'Supplementary Tables S1-S9 and Figure S1.')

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

# ---- S3 SICdb minute data
title('Table S3. Minute-level MAP exposure and AKI in SICdb')
d = pd.read_csv('supp_sic_minute.csv').fillna('')
d['P'] = d.P.map(lambda v: '' if v == '' else (f'{float(v):.3f}'))
table(d.map(clean), widths=[14, 5, 3])
note('Minute values were derived from the serialised minute data in SICdb after excluding values outside 20-200 mmHg and values deviating by more than 30 mmHg '
     'from the 5-minute rolling median. Models were adjusted for the same covariates as the primary analysis. AKI, acute kidney injury between 24 hours and 7 days; '
     'MAP, mean arterial pressure; TWA, time-weighted average.')
doc.add_page_break()

# ---- S4 all estimates
title('Table S4. Database-specific and pooled estimates for all conventional analyses')
d = pd.read_csv('final_results.csv')
grp = {'main': 'Primary exposure metrics', 'threshold': 'Hours below MAP thresholds', 'band': 'MAP bands (reference 65-69 mmHg)',
       'secondary': 'Secondary outcomes', 'sens': 'Sensitivity analyses', 'ne': 'MIMIC-IV, by maximum norepinephrine-equivalent dose (0-24 h)',
       'subgroup': 'Subgroups'}
band = {'band:b_lt55': 'Per 1 h <55 vs 65-69 mmHg', 'band:b55_59': 'Per 1 h 55-59 vs 65-69 mmHg', 'band:b60_64': 'Per 1 h 60-64 vs 65-69 mmHg',
        'band:b70_74': 'Per 1 h 70-74 vs 65-69 mmHg', 'band:b_ge75': 'Per 1 h ≥75 vs 65-69 mmHg'}
d['group'] = d.group.ffill()
d = d[~((d.group == 'threshold') & (d.analysis == 'Per 1 h MAP<65'))]  # duplicate of primary row
rows, bold = [], []
for g, sub in d.groupby('group', sort=False):
    bold.append(len(rows)); rows.append([grp.get(g, g), '', '', '', '', '', ''])
    for r in sub.itertuples(index=False):
        lab = band.get(r.analysis, r.analysis).replace('|', ': ')
        p = '' if pd.isna(r[7]) else (f'{float(r[7]):.2g}' if float(r[7]) >= 0.001 else '<0.001')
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

# ---- S5 MSM
title('Table S5. Marginal structural models: estimates and weight diagnostics')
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
note('Odds ratios are per 6-hour interval with any hour of mean MAP below the threshold (3-hour intervals: per 3-hour interval), or for the number of hypotensive '
     'intervals versus none. Stabilised weights (SW) were truncated at the 1st and 99th percentiles; untruncated values are shown. Balance columns show absolute '
     'standardised mean differences unweighted / weighted, within strata of prior exposure. IPTW, inverse probability of treatment weighting; MSM, marginal structural model.')
doc.add_page_break()

# ---- S6 extra sensitivity
title('Table S6. Additional sensitivity analyses')
S6 = pd.DataFrame([
    ['Primary outcome with renal replacement therapy counted as AKI (MIMIC-IV timed; SICdb any continuous RRT)', '15068 patients (7 MIMIC-IV patients who started renal replacement therapy within 24 h were reclassified as early AKI and excluded); 2817 events', 'Pooled OR per 1 h MAP <65 mmHg 1.03 (1.02-1.04); I² 0%'],
    ['Creatinine measurements 24 h-7 d, median (IQR) by hours with MAP <65 mmHg (0 / 1-2 / ≥3 h)', 'Primary cohort', 'MIMIC-IV 4 (3-6) / 4 (3-6) / 5 (3-7); eICU-CRD 4 (2-5) / 4 (2-5) / 4 (2-5); SICdb 3 (2-4) / 3 (2-5) / 4 (3-5)'],
    ['Primary analysis adjusted for log number of creatinine measurements 24 h-7 d', '15075 patients', 'Pooled OR 1.03 (1.01-1.04); I² 24%'],
    ['AKI 24-72 h in patients with creatinine measured on both day 2 and day 3', '12982 patients; 2353 events', 'Pooled OR 1.03 (1.02-1.04); I² 0%'],
    ['Hartung-Knapp-Sidik-Jonkman pooling', '15075 patients', 'Per 1 h MAP <65: 1.03 (1.02-1.04); <60: 1.05 (1.01-1.09); <55: 1.09 (1.00-1.19); ≥3 vs 0 h: 1.24 (0.98-1.58); MSM per 6-h interval: 1.09 (1.00-1.18)'],
    ['One-stage logistic model with database fixed effect', '15075 patients', 'OR per 1 h MAP <65: 1.03 (1.02-1.04)'],
    ['Early AKI (within 24 h; excluded from primary analysis)', '1453 of 16528 eligible patients (8.8%)', 'Pooled OR per 1 h MAP <65: 1.07 (1.06-1.08); exposure and outcome overlap in time'],
    ['MSM restricted to patients with every 6-hour interval monitored', '14415 patients', 'Pooled OR per 6-h interval 1.09 (1.05-1.13); I² 0%. 1 vs 0 intervals 1.14 (0.99-1.31); 2 vs 0 1.21 (1.04-1.41); 3-4 vs 0 1.34 (1.17-1.54)'],
    ['MIMIC-IV: hours with mean perfusion pressure (MAP minus central venous pressure) <60 mmHg', '7597 patients with >=6 paired hourly MAP and CVP values; 1701 events', 'OR per 1 h 1.05 (1.03-1.06)'],
    ['MIMIC-IV: primary model additionally adjusted for mean central venous pressure', '7597 patients', 'OR per 1 h MAP <65 1.03 (1.02-1.05); mean CVP OR 1.08 per mmHg (1.06-1.10)'],
    ['Model adjusted for pre-exposure covariates only (no vasoactive agents, lactate or haemoglobin from 0-24 h)', '15075 patients', 'Pooled OR per 1 h MAP <65 1.04 (1.03-1.05); I² 25%'],
    ['Excluding MIMIC-IV patients whose ICU admission was not on the day of surgery or the following day', '14635 patients (440 excluded: 428 with ICU admission before surgery, 12 with a gap >1 day)', 'Pooled OR per 1 h MAP <65 1.03 (1.02-1.04); I² 0%'],
    ['6-hour intervals without MAP recordings: MIMIC-IV', '494 patients (6.2%)', '506 of 31968 intervals (1.6%): 478 during the ICU stay (charting gaps), 28 after ICU transfer'],
    ['6-hour intervals without MAP recordings: eICU-CRD', '161 patients (3.0%)', '192 of 21736 intervals (0.9%): 89 during the ICU stay, 103 after ICU transfer'],
    ['6-hour intervals without MAP recordings: SICdb', '5 patients (0.3%)', '8 of 6596 intervals (0.1%): 4 during the ICU stay, 4 after ICU transfer'],
], columns=['Analysis', 'Population', 'Result'])
table(S6, widths=[10, 5, 10.5])
note('MSM, marginal structural model; RRT, renal replacement therapy.')


# ---- S7 eICU excluded early transfers
doc.add_page_break()
title('Table S7. eICU-CRD patients excluded for lack of follow-up creatinine after early ICU transfer, compared with included patients')
table(pd.read_csv('eicu_excluded_compare.csv'), widths=[7, 6, 6, 2.5])
note('Excluded patients were transferred out of the ICU within 24 hours and had no creatinine measured between 24 hours and 7 days, because eICU-CRD records '
     'laboratory values only during the ICU stay. Values are median (IQR) or %. SMD, standardised mean difference.')

# ---- S8 absolute risks (g-computation)
doc.add_page_break()
title('Table S8. Standardised risks of AKI and risk differences by hours with MAP <65 mmHg (g-computation)')
g = pd.read_csv('gcomp_results.csv')
g['database'] = g.database.replace({'eICU': 'eICU-CRD'})
g = g.rename(columns={'database': 'Database', 'hours': 'Hours with MAP <65 mmHg', 'risk': 'Standardised AKI risk, % (95% CI)',
                      'risk_difference': 'Risk difference vs 0 h, percentage points (95% CI)'}).drop(columns=['n_boot'])
table(g, widths=[5, 4, 6, 7.5])
note('Predicted risks from the primary model (same covariates) were averaged over all patients with the exposure set to each value. 95% CIs from 1000 bootstrap '
     'samples (hospital-clustered in eICU-CRD). Combined estimates use a one-stage model with database fixed effects standardised to the combined cohort; '
     'database-specific risks differ mainly because baseline AKI incidence differed between databases.')

# ---- S9 MSM weight diagnostics
doc.add_page_break()
title('Table S9. Marginal structural model: weight truncation and effective sample size')
w = pd.read_csv('msm_weight_diag.csv')
w['database'] = w.database.replace({'eICU': 'eICU-CRD'}); w['truncation'] = w.truncation.replace({'none': 'None', '1-99': '1st-99th percentile (primary)', '5-95': '5th-95th percentile'})
w = w.rename(columns={'database': 'Database', 'truncation': 'Truncation', 'mean_w': 'Mean weight', 'max_w': 'Maximum weight', 'ESS': 'Effective sample size',
                      'ESS_pct': 'ESS, % of cohort', 'OR': 'OR per 6-h interval (95% CI)'})
for c in ['Mean weight', 'Maximum weight', 'ESS, % of cohort']:
    w[c] = w[c].map(lambda v: '' if pd.isna(v) else f'{v:g}')
w['Effective sample size'] = w['Effective sample size'].map(lambda v: '' if pd.isna(v) else f'{v:.0f}')
table(w, widths=[3, 5, 2.5, 2.5, 3, 2.5, 5])
note('Cumulative stabilised weights per patient (primary specification: 6-hour intervals, MAP <65 mmHg). Effective sample size = (sum of weights)^2 / sum of squared weights. '
     'Pooled rows: random-effects estimates across databases.')

# ---- Figure S1 DAG
doc.add_page_break()
title('Figure S1. Directed acyclic graph of the assumed relations between exposure, outcome and covariates')
doc.add_picture('Figure_S1_DAG.png', width=Cm(22))
note('Post-exposure variables (vasoactive support, lactate, haemoglobin) may act as both confounders and mediators: the primary model adjusts for them, the '
     'pre-exposure model does not, and the marginal structural model handles them as time-varying confounders. Dashed boxes and arrows denote unmeasured factors.')

doc.save('Additional_file_1.docx'); print('ok')
