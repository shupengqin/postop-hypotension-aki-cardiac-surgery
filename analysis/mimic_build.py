import pandas as pd
from db import conn
c=conn('mimiciv31')
sql_cohort="""
with px as (
 select hadm_id,
  max(case when (icd_version=9 and icd_code like '361%') or (icd_version=10 and substr(icd_code,1,4) in ('0210','0211','0212','0213')) then 1 else 0 end) cabg,
  max(case when (icd_version=9 and (icd_code like '351%' or icd_code like '352%')) or (icd_version=10 and substr(icd_code,1,4) in ('02RF','02RG','02RH','02RJ','02QF','02QG','02QH','02QJ') and substr(icd_code,5,1) in ('0','4')) then 1 else 0 end) valve
 from mimiciv_hosp.procedures_icd group by hadm_id),
st as (
 select i.subject_id,i.hadm_id,i.stay_id,i.intime,i.outtime,i.los,p.cabg,p.valve,
  row_number() over(partition by i.subject_id order by i.intime) rn
 from mimiciv_icu.icustays i join px p using(hadm_id)
 where i.first_careunit like 'Cardiac Vascular%' and (p.cabg=1 or p.valve=1))
select st.*, a.age, pt.gender, ad.hospital_expire_flag, ad.deathtime, ad.admittime, ad.dischtime
from st join mimiciv_derived.age a using(hadm_id) join mimiciv_hosp.patients pt on pt.subject_id=st.subject_id
join mimiciv_hosp.admissions ad on ad.hadm_id=st.hadm_id
where rn=1 and a.age>=18"""
co=pd.read_sql(sql_cohort,c); print('cohort',len(co))
co.to_sql if False else None
ids=tuple(co.stay_id); hids=tuple(co.hadm_id); sids=tuple(co.subject_id)
# MAP hourly first 24h
mp=pd.read_sql(f"""select v.stay_id, floor(extract(epoch from v.charttime-i.intime)/3600)::int hr, avg(v.mbp) map
 from mimiciv_derived.vitalsign v join mimiciv_icu.icustays i using(stay_id)
 where v.stay_id in {ids} and v.mbp between 20 and 200 and v.charttime>=i.intime and v.charttime<i.intime+interval '24 hour'
 group by 1,2""",c)
# creatinine (hosp labevents) -7d .. +7d
cr=pd.read_sql(f"""select l.hadm_id, extract(epoch from l.charttime-i.intime)/3600 t, l.valuenum cr
 from mimiciv_hosp.labevents l join mimiciv_icu.icustays i on i.hadm_id=l.hadm_id
 where i.stay_id in {ids} and l.itemid=50912 and l.valuenum between 0.1 and 20
 and l.charttime between i.intime-interval '7 day' and i.intime+interval '7 day'""",c)
cr=cr.merge(co[['hadm_id','stay_id']],on='hadm_id')
lab=pd.read_sql(f"""select l.hadm_id, l.itemid, l.valuenum v from mimiciv_hosp.labevents l join mimiciv_icu.icustays i on i.hadm_id=l.hadm_id
 where i.stay_id in {ids} and l.itemid in (50813,51222,50811) and l.valuenum is not null and l.charttime between i.intime and i.intime+interval '24 hour'""",c)
vaso=pd.read_sql(f"""select distinct va.stay_id from mimiciv_derived.vasoactive_agent va join mimiciv_icu.icustays i using(stay_id)
 where va.stay_id in {ids} and va.starttime<i.intime+interval '24 hour' and coalesce(va.endtime,va.starttime)>=i.intime
 and coalesce(norepinephrine,epinephrine,vasopressin,phenylephrine,dopamine,dobutamine,milrinone) is not null""",c)
ne=pd.read_sql(f"""select n.stay_id, max(n.norepinephrine_equivalent_dose) ned from mimiciv_derived.norepinephrine_equivalent_dose n join mimiciv_icu.icustays i using(stay_id)
 where n.stay_id in {ids} and n.starttime<i.intime+interval '24 hour' and n.endtime>=i.intime group by 1""",c)
dx=pd.read_sql(f"""select hadm_id,
 max(case when (icd_version=9 and icd_code like '250%') or (icd_version=10 and substr(icd_code,1,3) in ('E10','E11','E13','E14')) then 1 else 0 end) dm,
 max(case when (icd_version=9 and icd_code like '585%') or (icd_version=10 and icd_code like 'N18%') then 1 else 0 end) ckd,
 max(case when (icd_version=9 and icd_code in ('5856')) or (icd_version=10 and icd_code='N186') then 1 else 0 end) esrd,
 max(case when (icd_version=9 and icd_code like '401%') or (icd_version=10 and icd_code like 'I10%') then 1 else 0 end) htn,
 max(case when (icd_version=9 and icd_code like '428%') or (icd_version=10 and icd_code like 'I50%') then 1 else 0 end) hf
 from mimiciv_hosp.diagnoses_icd where hadm_id in {hids} group by 1""",c)
w=pd.read_sql(f"select stay_id, weight_admit from mimiciv_derived.first_day_weight where stay_id in {ids}",c)
rrt=pd.read_sql(f"""select distinct r.stay_id from mimiciv_derived.rrt r join mimiciv_icu.icustays i using(stay_id) where r.stay_id in {ids} and r.dialysis_active=1 and r.charttime<i.intime+interval '7 day'""",c)
for n,d in dict(co=co,mp=mp,cr=cr,lab=lab,vaso=vaso,ne=ne,dx=dx,w=w,rrt=rrt).items(): d.to_pickle(f'mimic_{n}.pkl'); print(n,len(d))
