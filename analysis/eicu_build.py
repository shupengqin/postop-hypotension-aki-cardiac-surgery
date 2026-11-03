import pandas as pd, warnings; warnings.filterwarnings('ignore')
from db import conn
c=conn('eicu')
co=pd.read_sql("""
select * from (
 select p.patientunitstayid, p.patienthealthsystemstayid, p.uniquepid, p.hospitalid, p.age, p.gender, p.admissionweight, p.apacheadmissiondx dx,
  p.hospitaldischargestatus, p.unitdischargeoffset, p.hospitaladmitoffset,
  row_number() over(partition by p.uniquepid order by p.hospitaldischargeyear, p.patienthealthsystemstayid, p.unitvisitnumber) rn
 from patient p
 where p.apacheadmissiondx ilike any(array['CABG%','%valve replacement%','%valve repair%','Aortic and Mitral valve%','Tricuspid valve surgery%'])
   and p.apacheadmissiondx not ilike '%percutaneous%' and p.apacheadmissiondx not ilike '%TAVR%'
) x where rn=1""",c)
co=co[co.age.ne('')]; co['age']=co.age.replace('> 89','90').astype(float); co=co[co.age>=18]
print('cohort',len(co), co.dx.value_counts().to_dict())
ids=tuple(co.patientunitstayid)
mp=pd.read_sql(f"""select patientunitstayid, floor(observationoffset/60.0)::int hr, avg(systemicmean) map, 'ia' src from vitalperiodic
 where patientunitstayid in {ids} and observationoffset>=0 and observationoffset<1440 and systemicmean between 20 and 200 group by 1,2
 union all
 select patientunitstayid, floor(observationoffset/60.0)::int hr, avg(noninvasivemean), 'ni' from vitalaperiodic
 where patientunitstayid in {ids} and observationoffset>=0 and observationoffset<1440 and noninvasivemean between 20 and 200 group by 1,2""",c)
lab=pd.read_sql(f"""select patientunitstayid, labname, labresultoffset/60.0 t, labresult v from lab
 where patientunitstayid in {ids} and labname in ('creatinine','lactate','Hgb') and labresult is not null
 and labresultoffset between -10080 and 10080""",c)
vaso=pd.read_sql(f"""select distinct patientunitstayid from infusiondrug where patientunitstayid in {ids}
 and infusionoffset between 0 and 1440 and drugname ~* '(norepi|levophed|epinephrine|vasopressin|phenylephrine|neosynephrine|dopamine|dobutamine|milrinone)'
 and drugrate ~ '^[0-9.]+$' and drugrate::float>0""",c)
ph=pd.read_sql(f"""select a.patientunitstayid, max(a.diabetes) dm from apachepredvar a where a.patientunitstayid in {ids} group by 1""",c)
hx=pd.read_sql(f"""select patientunitstayid,
 max(case when pasthistorypath ilike '%Renal%Insufficiency%' or pasthistorypath ilike '%renal failure%' then 1 else 0 end) ckd,
 max(case when pasthistorypath ilike '%dialysis%' then 1 else 0 end) esrd,
 max(case when pasthistorypath ilike '%Hypertension Requiring Treatment%' then 1 else 0 end) htn,
 max(case when pasthistorypath ilike '%Congestive Heart Failure%' then 1 else 0 end) hf
 from pasthistory where patientunitstayid in {ids} group by 1""",c)
dxt=pd.read_sql(f"""select distinct patientunitstayid from diagnosis where patientunitstayid in {ids} and (diagnosisstring ilike '%dialysis%' or diagnosisstring ilike '%renal replacement%') and diagnosisoffset<10080""",c)
for n,d in dict(co=co,mp=mp,lab=lab,vaso=vaso,ph=ph,hx=hx,rrt=dxt).items(): d.to_pickle(f'eicu_{n}.pkl'); print(n,len(d))
