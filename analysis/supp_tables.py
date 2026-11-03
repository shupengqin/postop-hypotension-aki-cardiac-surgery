import pandas as pd
P = pd.read_pickle('final_primary_cohort.pkl')
DBS = ['MIMIC-IV', 'eICU', 'SICdb']

# ---- Supplementary Table: missing data
rows = {}
for db in DBS:
    g = P[P.db == db]
    rows[db] = {'N': len(g),
                'Weight missing, %': round(100 * g.weight_raw.isna().mean(), 1),
                'Maximum lactate (0-24 h) missing, %': round(100 * g.lact_max_raw.isna().mean(), 1),
                'Minimum haemoglobin (0-24 h) missing, %': round(100 * g.hb_min_raw.isna().mean(), 1),
                'Pre-operative creatinine available, %': round(100 * g.base_pre.mean(), 1),
                'Hourly MAP values recorded (0-24 h), median': g.n_map_hr.median(),
                'Creatinine measurements 0-24 h, median': g.n_cr24.median()}
pd.DataFrame(rows).to_csv('supp_missing.csv', encoding='utf-8-sig'); print(pd.DataFrame(rows).to_string())

# ---- Supplementary Table: variable definitions per database
D = [
 ('Cardiac surgery cohort', "First ICU stay with first care unit 'Cardiac Vascular Intensive Care Unit (CVICU)' and a same-admission procedure code for CABG (ICD-9 36.1x; ICD-10-PCS 0210-0213) and/or valve surgery (ICD-9 35.1x-35.2x; ICD-10-PCS 02R[F-J], 02Q[F-J], open or percutaneous-endoscopic approach)",
  "patient.apacheadmissiondx: 'CABG...' and/or valve replacement/repair diagnoses (percutaneous/TAVR excluded); 'CABG with other operation' classified as other",
  "cases.SurgicalSite: Herz: CABG (2227), Herz: Klappe (2240), Herz: Klappe mit CABG (2237); Herz: Andere (2241) = other"),
 ('Time zero', 'icustays.intime', 'Unit admission (offset 0)', 'cases.ICUOffset'),
 ('Mean arterial pressure', 'mimiciv_derived.vitalsign.mbp (invasive or non-invasive), averaged per hour', 'vitalperiodic.systemicmean (invasive, preferred) or vitalaperiodic.noninvasivemean, averaged per hour', 'data_float_h DataID 703 (arterial, preferred) or 706 (non-invasive) hourly value; minute values from rawdata for supplementary analysis'),
 ('Creatinine', 'hosp.labevents itemid 50912', "lab.labname = 'creatinine'", 'laboratory LaboratoryID 367/368/369 (mg/dL)'),
 ('Baseline creatinine', 'Last value within 7 days before ICU admission; otherwise first value within 6 h after admission', 'Same', 'Same'),
 ('AKI (primary outcome)', 'KDIGO creatinine criteria only: >=1.5x baseline at any measurement within 7 days, or >=0.3 mg/dL above baseline at any measurement within 48 h of ICU admission; stage 2 >=2.0x; stage 3 >=3.0x or >=4.0 mg/dL with an acute rise. Renal replacement therapy not used', 'Same', 'Same'),
 ('AKI timing (landmark)', 'Classified by the time of the creatinine measurement meeting the criteria: <=24 h after ICU admission = early AKI (excluded from the primary analysis); >24 h to 7 days = outcome', 'Same', 'Same'),
 ('Any AKI 0-7 d (secondary outcome)', 'Creatinine criteria as above, plus renal replacement therapy (mimiciv_derived.rrt, dialysis_active = 1) classified as stage 3', 'Creatinine criteria only (renal replacement therapy rarely recorded)', 'Creatinine criteria plus continuous renal replacement therapy (cases.HoursOfCRRT > 0) classified as stage 3'),
 ('AKI with renal replacement therapy (sensitivity)', 'Primary definition plus renal replacement therapy started >24 h to 7 days; therapy started <=24 h treated as early AKI', 'Not applicable', 'Primary definition plus any continuous renal replacement therapy (start time unavailable)'),
 ('AKI, rolling window (sensitivity)', 'As primary, but the 0.3 mg/dL criterion is assessed against the lowest creatinine in the preceding 48 h', 'Same', 'Same'),
 ('Vasoactive agents 0-24 h', 'mimiciv_derived.vasoactive_agent (norepinephrine, epinephrine, vasopressin, phenylephrine, dopamine, dobutamine, milrinone)', 'infusiondrug.drugname matching the same agents with rate >0', 'medication DrugID 1562, 1502, 1550, 1593, 1559, 1560, 1548'),
 ('Norepinephrine-equivalent dose', 'mimiciv_derived.norepinephrine_equivalent_dose (maximum 0-24 h)', 'Not used', 'Not used'),
 ('Lactate', 'labevents itemid 50813', "lab.labname = 'lactate'", 'LaboratoryID 657/454/465'),
 ('Haemoglobin', 'labevents itemid 51222, 50811', "lab.labname = 'Hgb'", 'LaboratoryID 658/288/289'),
 ('Diabetes', 'ICD-9 250.x; ICD-10 E10, E11, E13, E14', 'apachepredvar.diabetes', 'data_ref PreconditionDiabetes'),
 ('Chronic kidney disease', 'ICD-9 585.x; ICD-10 N18.x', "pasthistory path 'Renal Insufficiency' / 'renal failure'", 'data_ref PreconditionRenalDysfunction'),
 ('End-stage kidney disease', 'ICD-9 585.6; ICD-10 N18.6', "pasthistory path containing 'dialysis'", 'Not recorded'),
 ('Hypertension', 'ICD-9 401.x; ICD-10 I10', "pasthistory 'Hypertension Requiring Treatment'", 'data_ref PreconditionArtHypertension'),
 ('Hospital mortality', 'admissions.hospital_expire_flag', "patient.hospitaldischargestatus = 'Expired'", 'cases.HospitalDischargeType = Sterbefall (3130)'),
 ('SICdb-only covariates', '-', '-', 'cases.HeartSurgeryCPBTime, HeartSurgeryCrossClampTime, saps3; data_ref NYHA'),
]
pd.DataFrame(D, columns=['Variable', 'MIMIC-IV v3.1', 'eICU-CRD v2.0', 'SICdb v1.0.8']).to_csv('supp_definitions.csv', index=False, encoding='utf-8-sig')
print('definitions written')
