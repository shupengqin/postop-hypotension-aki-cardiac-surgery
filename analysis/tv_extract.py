"""Time-varying data for the marginal structural model: hourly heart rate, hourly vasoactive exposure,
and timed lactate / haemoglobin in the first 24 ICU hours (final primary cohort only)."""
import pandas as pd, numpy as np, warnings
from db import conn
warnings.filterwarnings('ignore')
P = pd.read_pickle('final_primary_cohort.pkl')

# ---------------- MIMIC-IV
c = conn('mimiciv31'); ids = tuple(int(x) for x in P[P.db == 'MIMIC-IV'].id)
hr = pd.read_sql(f"""select v.stay_id id, floor(extract(epoch from v.charttime-i.intime)/3600)::int hr, avg(v.heart_rate) hrate
 from mimiciv_derived.vitalsign v join mimiciv_icu.icustays i using(stay_id)
 where v.stay_id in {ids} and v.heart_rate between 20 and 250 and v.charttime>=i.intime and v.charttime<i.intime+interval '24 hour' group by 1,2""", c)
va = pd.read_sql(f"""select va.stay_id id, extract(epoch from va.starttime-i.intime)/3600 s, extract(epoch from coalesce(va.endtime,va.starttime)-i.intime)/3600 e
 from mimiciv_derived.vasoactive_agent va join mimiciv_icu.icustays i using(stay_id)
 where va.stay_id in {ids} and va.starttime<i.intime+interval '24 hour' and coalesce(va.endtime,va.starttime)>=i.intime
 and coalesce(norepinephrine,epinephrine,vasopressin,phenylephrine,dopamine,dobutamine,milrinone) is not null""", c)
rows = [(r.id, h) for r in va.itertuples() for h in range(max(0, int(np.floor(r.s))), min(24, int(np.ceil(max(r.e, r.s + 1e-6)))))]
mv = pd.DataFrame(rows, columns=['id', 'hr']).drop_duplicates()
lab = pd.read_sql(f"""select i.stay_id id, case when l.itemid=50813 then 'lact' else 'hb' end lab, extract(epoch from l.charttime-i.intime)/3600 t, l.valuenum v
 from mimiciv_hosp.labevents l join mimiciv_icu.icustays i on i.hadm_id=l.hadm_id
 where i.stay_id in {ids} and l.itemid in (50813,51222,50811) and l.valuenum is not null
 and l.charttime between i.intime-interval '12 hour' and i.intime+interval '24 hour'""", c)
M = dict(hr=hr.assign(db='MIMIC-IV'), vaso=mv.assign(db='MIMIC-IV'), lab=lab.assign(db='MIMIC-IV'))
print('MIMIC', len(hr), len(mv), len(lab))

# ---------------- eICU
c = conn('eicu'); ids = tuple(int(x) for x in P[P.db == 'eICU'].id)
hr = pd.read_sql(f"""select patientunitstayid id, floor(observationoffset/60.0)::int hr, avg(heartrate) hrate from vitalperiodic
 where patientunitstayid in {ids} and observationoffset>=0 and observationoffset<1440 and heartrate between 20 and 250 group by 1,2""", c)
ev = pd.read_sql(f"""select distinct patientunitstayid id, floor(infusionoffset/60.0)::int hr from infusiondrug where patientunitstayid in {ids}
 and infusionoffset between 0 and 1439 and drugname ~* '(norepi|levophed|epinephrine|vasopressin|phenylephrine|neosynephrine|dopamine|dobutamine|milrinone)'
 and drugrate ~ '^[0-9.]+$' and drugrate::float>0""", c)
el = pd.read_pickle('eicu_lab.pkl'); el = el[el.labname.isin(['lactate', 'Hgb']) & (el.t >= -12) & (el.t <= 24) & el.patientunitstayid.isin(ids)]
el = el.rename(columns={'patientunitstayid': 'id'}).assign(lab=lambda d: np.where(d.labname == 'lactate', 'lact', 'hb'))[['id', 'lab', 't', 'v']]
E = dict(hr=hr.assign(db='eICU'), vaso=ev.assign(db='eICU'), lab=el.assign(db='eICU'))
print('eICU', len(hr), len(ev), len(el))

# ---------------- SICdb
cs = pd.read_pickle('sic_cases.pkl').set_index('CaseID'); t0 = cs.ICUOffset.fillna(0)
sid = set(P[P.db == 'SICdb'].id)
f = pd.read_pickle('sic_float_hs.pkl'); f = f[f.CaseID.isin(sid) & (f.DataID == 707) & f.Val.between(20, 250)].copy()
f['hr'] = ((f.Offset - f.CaseID.map(t0)) // 3600).astype(int); f = f[(f.hr >= 0) & (f.hr < 24)]
hr = f.groupby(['CaseID', 'hr']).Val.mean().reset_index().rename(columns={'CaseID': 'id', 'Val': 'hrate'})
m = pd.read_pickle('sic_med_hs.pkl'); m = m[m.CaseID.isin(sid) & m.DrugID.isin([1562, 1502, 1550, 1593, 1559, 1560, 1548])]
s = (m.Offset - m.CaseID.map(t0)) / 3600; e = (m.OffsetDrugEnd - m.CaseID.map(t0)) / 3600
rows = [(i, h) for i, a, b in zip(m.CaseID, s, e) for h in range(max(0, int(np.floor(a))), min(24, int(np.ceil(max(b, a + 1e-6)))))]
sv = pd.DataFrame(rows, columns=['id', 'hr']).drop_duplicates()
L = pd.read_pickle('sic_lab_hs.pkl'); L = L[L.CaseID.isin(sid) & L.LaboratoryID.isin([657, 454, 465, 658, 288, 289])].copy()
L['t'] = (L.Offset - L.CaseID.map(t0)) / 3600; L = L[(L.t >= -12) & (L.t <= 24)]
sl = pd.DataFrame({'id': L.CaseID, 'lab': np.where(L.LaboratoryID.isin([657, 454, 465]), 'lact', 'hb'), 't': L.t, 'v': L.LaboratoryValue})
S = dict(hr=hr.assign(db='SICdb'), vaso=sv.assign(db='SICdb'), lab=sl.assign(db='SICdb'))
print('SICdb', len(hr), len(sv), len(sl))

pd.to_pickle({k: pd.concat([M[k], E[k], S[k]], ignore_index=True) for k in ['hr', 'vaso', 'lab']}, 'tv_raw.pkl')
