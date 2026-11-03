import pandas as pd, numpy as np
TH = [55, 60, 65, 70, 75]


def mapfeat(mp, idc):
    g = mp.groupby(idc)['map']
    out = pd.DataFrame({'n_map_hr': g.size(), 'map_mean': g.mean(), 'map_min': g.min()})
    for t in TH:
        out[f'hrs{t}'] = (mp['map'] < t).groupby(mp[idc]).sum()
        out[f'twa{t}'] = (t - mp['map']).clip(lower=0).groupby(mp[idc]).mean()
    return out


def value_stages(t, c, b, rolling):
    """KDIGO creatinine stage at each measurement (ratio to baseline within 7 days).
    rolling=False (primary, cardiac-surgery convention): absolute rise >=0.3 mg/dL above the
    pre-operative baseline within 48 h of ICU admission.
    rolling=True (sensitivity): rise >=0.3 mg/dL vs the lowest value in the preceding 48 h."""
    out = np.zeros(len(t), dtype=int)
    for i in range(len(t)):
        if rolling:
            prior = c[(t >= t[i] - 48) & (t < t[i])]
            rise = c[i] - prior.min() if len(prior) else 0.0
        else:
            rise = c[i] - b if 0 < t[i] <= 48 else 0.0
        r = c[i] / b
        s = 1 if (r >= 1.5 or rise >= 0.3) else 0
        if r >= 2: s = 2
        if r >= 3 or (c[i] >= 4 and (rise >= 0.3 or r >= 1.5)): s = 3
        out[i] = s
    return out


def aki(cr, idc, base):
    d = cr[(cr.t >= -168) & (cr.t <= 168)].copy(); d['b'] = d[idc].map(base); d = d.dropna(subset=['b'])
    d = d.sort_values([idc, 't'])
    d['stage'] = 0
    parts = []
    for k, g in d.groupby(idc, sort=False):
        g = g.copy()
        g['stage'] = value_stages(g.t.values, g.cr.values, g.b.iloc[0], rolling=False)
        g['stage_roll'] = value_stages(g.t.values, g.cr.values, g.b.iloc[0], rolling=True)
        parts.append(g)
    d = pd.concat(parts)
    d = d[d.t > 0]
    st = d.groupby(idc).stage.max()
    early = d[d.t <= 24].groupby(idc).stage.max()
    late = d[d.t > 24].groupby(idc).stage.max()
    early_r = d[d.t <= 24].groupby(idc).stage_roll.max()
    late_r = d[d.t > 24].groupby(idc).stage_roll.max()
    e = d[d.t <= 24]
    return pd.DataFrame({'aki_stage': st, 'aki_early': early, 'aki_late': late,
                         'aki_early_roll': early_r, 'aki_late_roll': late_r,
                         'cr24_max': e.groupby(idc).cr.max(),
                         'cr24_last': e.sort_values('t').groupby(idc).cr.last(),
                         'n_cr24': e.groupby(idc).size()})


def has_pre(cr, idc):
    return cr[(cr.t <= 0) & (cr.t >= -168)].groupby(idc).size() > 0


HOURLY = []


def baseline(cr, idc):
    pre = cr[(cr.t <= 0) & (cr.t >= -168)].sort_values('t').groupby(idc).cr.last()
    early = cr[(cr.t > 0) & (cr.t <= 6)].sort_values('t').groupby(idc).cr.first()
    return pre.combine_first(early)


# ---------------- MIMIC-IV
co = pd.read_pickle('mimic_co.pkl'); mp = pd.read_pickle('mimic_mp.pkl'); cr = pd.read_pickle('mimic_cr.pkl')
lab = pd.read_pickle('mimic_lab.pkl').merge(co[['hadm_id', 'stay_id']], on='hadm_id')
m = co.set_index('stay_id')
D = pd.DataFrame(index=m.index); D['db'] = 'MIMIC-IV'; D['age'] = m.age; D['female'] = (m.gender == 'F').astype(int)
D['surg'] = np.select([(m.cabg == 1) & (m.valve == 1), m.cabg == 1], ['CABG+valve', 'CABG'], 'valve')
dx = pd.read_pickle('mimic_dx.pkl').set_index('hadm_id')
for k in ['dm', 'ckd', 'esrd', 'htn', 'hf']:
    D[k] = m.hadm_id.map(dx[k]).fillna(0).astype(int).values
D['weight'] = pd.read_pickle('mimic_w.pkl').set_index('stay_id').weight_admit
D.loc[~D.weight.between(30, 250), 'weight'] = np.nan
D['vaso24'] = D.index.isin(pd.read_pickle('mimic_vaso.pkl').stay_id).astype(int)
D['lact_max'] = lab[lab.itemid == 50813].groupby('stay_id').v.max()
D['hb_min'] = lab[lab.itemid.isin([51222, 50811])].groupby('stay_id').v.min()
D['death'] = m.hospital_expire_flag
D['base_cr'] = baseline(cr, 'stay_id'); D['base_pre'] = has_pre(cr, 'stay_id'); HOURLY.append(mp.rename(columns={'stay_id': 'id'})[['id', 'hr', 'map']].assign(db='MIMIC-IV'))
D = D.join(aki(cr, 'stay_id', D.base_cr)).join(mapfeat(mp, 'stay_id'))
D.loc[D.index.isin(pd.read_pickle('mimic_rrt.pkl').stay_id) & D.aki_stage.notna(), 'aki_stage'] = 3
mim = D

# ---------------- eICU
co = pd.read_pickle('eicu_co.pkl').set_index('patientunitstayid'); mp = pd.read_pickle('eicu_mp.pkl')
mp = mp.sort_values('src').drop_duplicates(['patientunitstayid', 'hr'])  # invasive ('ia') preferred over 'ni'
lab = pd.read_pickle('eicu_lab.pkl')
D = pd.DataFrame(index=co.index); D['db'] = 'eICU'; D['age'] = co.age; D['female'] = (co.gender == 'Female').astype(int)
dx = co.dx
D['surg'] = np.select([dx.str.contains('CABG') & dx.str.contains('valve', case=False),
                       dx.str.contains('CABG') & dx.str.contains('other'), dx.str.contains('CABG')],
                      ['CABG+valve', 'other', 'CABG'], 'valve')
hx = pd.read_pickle('eicu_hx.pkl').set_index('patientunitstayid'); ph = pd.read_pickle('eicu_ph.pkl').set_index('patientunitstayid')
for k in ['ckd', 'esrd', 'htn', 'hf']:
    D[k] = hx[k].reindex(D.index).fillna(0).astype(int)
D['dm'] = ph.dm.reindex(D.index).fillna(0).astype(int)
D['weight'] = co.admissionweight.where(co.admissionweight.between(30, 250))
D['vaso24'] = D.index.isin(pd.read_pickle('eicu_vaso.pkl').patientunitstayid).astype(int)
l24 = lab[(lab.t >= 0) & (lab.t <= 24)]
D['lact_max'] = l24[l24.labname == 'lactate'].groupby('patientunitstayid').v.max()
D['hb_min'] = l24[l24.labname == 'Hgb'].groupby('patientunitstayid').v.min()
D['death'] = (co.hospitaldischargestatus == 'Expired').astype(float).where(co.hospitaldischargestatus.isin(['Expired', 'Alive']))
D['hospitalid'] = co.hospitalid
crr = lab[lab.labname == 'creatinine'].rename(columns={'v': 'cr'}); crr = crr[crr.cr.between(0.1, 20)]
D['base_cr'] = baseline(crr, 'patientunitstayid'); D['base_pre'] = has_pre(crr, 'patientunitstayid'); HOURLY.append(mp.rename(columns={'patientunitstayid': 'id'})[['id', 'hr', 'map']].assign(db='eICU'))
D = D.join(aki(crr, 'patientunitstayid', D.base_cr)).join(mapfeat(mp, 'patientunitstayid'))
eic = D

# ---------------- SICdb
c = pd.read_pickle('sic_cases.pkl')
c = c[c.SurgicalSite.isin([2227, 2237, 2240, 2241])].sort_values(['PatientID', 'OffsetAfterFirstAdmission']).drop_duplicates('PatientID').set_index('CaseID')
t0 = c.ICUOffset.fillna(0)
f = pd.read_pickle('sic_float_hs.pkl'); f = f[f.CaseID.isin(c.index)].drop(columns='id', errors='ignore').copy()
f['hr'] = ((f.Offset - f.CaseID.map(t0)) // 3600).astype(int)
f = f[(f.hr >= 0) & (f.hr < 24) & f.DataID.isin([703, 706]) & f.Val.between(20, 200)]
f = f.sort_values('DataID').drop_duplicates(['CaseID', 'hr']).rename(columns={'Val': 'map', 'CaseID': 'id'})  # arterial (703) preferred
L = pd.read_pickle('sic_lab_hs.pkl'); L = L[L.CaseID.isin(c.index)].copy(); L['t'] = (L.Offset - L.CaseID.map(t0)) / 3600
dr = pd.read_pickle('sic_dataref_hs.pkl')
r = pd.read_pickle('sic_ref.pkl').set_index('ReferenceGlobalID').ReferenceValue
D = pd.DataFrame(index=c.index); D['db'] = 'SICdb'; D['age'] = c.AgeOnAdmission; D['female'] = (c.Sex == 736).astype(int)
D['surg'] = c.SurgicalSite.map({2227: 'CABG', 2240: 'valve', 2237: 'CABG+valve', 2241: 'other'})
for k, fid in {'dm': 3097, 'ckd': 3104, 'htn': 3098}.items():
    v = dr[dr.FieldID == fid].drop_duplicates('CaseID').set_index('CaseID').RefID.map(r)
    D[k] = (v == 'Yes').reindex(D.index).fillna(False).astype(int)
D['esrd'] = 0; D['hf'] = np.nan
D['weight'] = c.WeightOnAdmission / 1000
M = pd.read_pickle('sic_med_hs.pkl'); M = M[M.CaseID.isin(c.index) & M.DrugID.isin([1562, 1502, 1550, 1593, 1559, 1560, 1548])]
M = M[(M.Offset < M.CaseID.map(t0) + 86400) & (M.OffsetDrugEnd >= M.CaseID.map(t0))]
D['vaso24'] = D.index.isin(M.CaseID).astype(int)
l24 = L[(L.t >= 0) & (L.t <= 24)]
D['lact_max'] = l24[l24.LaboratoryID.isin([657, 454, 465])].groupby('CaseID').LaboratoryValue.max()
D['hb_min'] = l24[l24.LaboratoryID.isin([658, 288, 289])].groupby('CaseID').LaboratoryValue.min()
D['death'] = (c.HospitalDischargeType == 3130).astype(int)
crr = L[L.LaboratoryID.isin([367, 368, 369])].drop(columns='id').rename(columns={'LaboratoryValue': 'cr', 'CaseID': 'id'})[['id', 't', 'cr']]
crr = crr[crr.cr.between(0.1, 20)]
D['base_cr'] = baseline(crr, 'id'); D['base_pre'] = has_pre(crr, 'id'); HOURLY.append(f[['id', 'hr', 'map']].assign(db='SICdb'))
ny = dr[dr.FieldID == 3111].drop_duplicates('CaseID').set_index('CaseID').RefID.map(r)
D['nyha'] = pd.to_numeric(ny, errors='coerce').reindex(D.index)
D = D.join(aki(crr, 'id', D.base_cr)).join(mapfeat(f, 'id'))
D.loc[(c.HoursOfCRRT.reindex(D.index).fillna(0) > 0) & D.aki_stage.notna(), 'aki_stage'] = 3
sic = D

A = pd.concat([mim, eic, sic]); A.index.name = 'id'
A['base_pre'] = A.base_pre.fillna(False).astype(int)
A.to_pickle('analytic_raw.pkl')
pd.concat(HOURLY).to_pickle('hourly_map.pkl')
for db, g in A.groupby('db', sort=False):
    s = [('all', len(g))]
    g = g[g.esrd != 1]; s.append(('no ESRD', len(g)))
    g = g[g.base_cr.notna() & (g.base_cr < 4)]; s.append(('baseline Cr<4', len(g)))
    g = g[g.n_map_hr >= 6]; s.append(('>=6 h MAP', len(g)))
    g = g[g.aki_stage.notna()]; s.append(('follow-up Cr', len(g)))
    print(db, s)
