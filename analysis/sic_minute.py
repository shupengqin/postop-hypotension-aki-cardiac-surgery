import os
SICDB_DIR = os.environ.get('SICDB_DIR', 'sicdb')
import pandas as pd, numpy as np, time
c=pd.read_pickle('sic_cases.pkl')
hs=c[c.SurgicalSite.isin([2227,2237,2240,2241])][['CaseID','ICUOffset']]
icu=dict(zip(hs.CaseID,hs.ICUOffset.fillna(0)))
out=[];t=time.time();n=0
for ch in pd.read_csv(os.path.join(SICDB_DIR, 'data_float_h.csv.gz'),usecols=['CaseID','DataID','Offset','Val','rawdata'],dtype={'CaseID':'int64','DataID':'int64','Offset':'int64','Val':'float64','rawdata':'str'},chunksize=2_000_000):
    n+=len(ch)
    ch=ch[ch.DataID.isin([703,706])&ch.CaseID.isin(icu.keys())]
    if len(ch):
        h=(ch.Offset-ch.CaseID.map(icu))//3600
        out.append(ch[(h>=-1)&(h<25)])
    print(n,round(time.time()-t),flush=True)
d=pd.concat(out)
def dec(s):
    if not isinstance(s,str) or not s.startswith('0x'): return np.full(60,np.nan)
    b=bytes.fromhex(s[2:].ljust(480,'0')[:480]); a=np.frombuffer(b,dtype='<f4').astype(float)
    raw=np.frombuffer(b,dtype='<u4'); a[raw==0]=np.nan; return a
M=np.vstack([dec(s) for s in d.rawdata])
d=d.drop(columns='rawdata').reset_index(drop=True)
pd.to_pickle({'meta':d,'min':M},'sic_minute.pkl'); print('done',M.shape)
