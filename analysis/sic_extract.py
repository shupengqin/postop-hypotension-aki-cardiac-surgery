"""SICdb (v1.0.8) extraction from the PhysioNet CSV files: cases, reference table, processed fields,
laboratory values and medications for adult cardiac surgery admissions."""
import os
import pandas as pd

SICDB_DIR = os.environ.get('SICDB_DIR', 'sicdb')
f = lambda name: os.path.join(SICDB_DIR, f'{name}.csv.gz')

c = pd.read_csv(f('cases')); c.to_pickle('sic_cases.pkl')
pd.read_csv(f('d_references')).to_pickle('sic_ref.pkl')
hs = set(c[c.SurgicalSite.isin([2227, 2237, 2240, 2241])].CaseID)  # CABG, valve, CABG+valve, other cardiac

dr = pd.read_csv(f('data_ref')); dr[dr.CaseID.isin(hs)].to_pickle('sic_dataref_hs.pkl')
labs = {367, 368, 369, 454, 465, 657, 288, 289, 658, 453, 463, 685}  # creatinine, lactate, haemoglobin, potassium
L = [ch[ch.CaseID.isin(hs) & ch.LaboratoryID.isin(labs)] for ch in pd.read_csv(f('laboratory'), chunksize=5_000_000)]
pd.concat(L).to_pickle('sic_lab_hs.pkl')
M = [ch[ch.CaseID.isin(hs)] for ch in pd.read_csv(f('medication'), chunksize=5_000_000)]
pd.concat(M).to_pickle('sic_med_hs.pkl')
print('SICdb cardiac surgery cases:', len(hs))
