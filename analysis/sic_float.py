import os
SICDB_DIR = os.environ.get('SICDB_DIR', 'sicdb')
import pandas as pd, time
c=pd.read_pickle('sic_cases.pkl')
hs=c[c.SurgicalSite.isin([2227,2237,2240,2241])][['CaseID','ICUOffset']]
icu=dict(zip(hs.CaseID,hs.ICUOffset.fillna(0)))
keep={703,706,707}
out=[];t=time.time();n=0
for ch in pd.read_csv(os.path.join(SICDB_DIR, 'data_float_h.csv.gz'),usecols=['CaseID','DataID','Offset','Val','cnt'],chunksize=5_000_000):
    n+=len(ch)
    ch=ch[ch.DataID.isin(keep)&ch.CaseID.isin(icu.keys())]
    if len(ch):
        ch=ch[(ch.Offset>=ch.CaseID.map(icu)-3600)&(ch.Offset<=ch.CaseID.map(icu)+7*86400)]
        out.append(ch)
    print(n, round(time.time()-t), flush=True)
pd.concat(out).to_pickle('sic_float_hs.pkl'); print('done')
