import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.titleweight': 'bold',
                     'axes.titlesize': 9, 'legend.frameon': False})
DBS = ['MIMIC-IV', 'eICU', 'SICdb']
LAB = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'SICdb': 'SICdb', 'Pooled': 'Pooled'}
COL = {'MIMIC-IV': '#B03A2E', 'eICU': '#2E4FA3', 'SICdb': '#2E8B57', 'Pooled': '#222222'}
LIGHT = {'MIMIC-IV': '#F6DADA', 'eICU': '#DCE4F6', 'SICdb': '#D8EFE2'}
P = pd.read_pickle('final_primary_cohort.pkl'); E = pd.read_pickle('final_estimates.pkl')
meta = pd.read_pickle('final_meta.pkl'); flow = meta['flow']; rcs = pd.read_pickle('final_rcs.pkl')
H = pd.read_pickle('hourly_map.pkl')


def save(fig, name):
    fig.savefig(f'{name}.pdf'); fig.savefig(f'{name}.png', dpi=300); plt.close(fig)


def tag(ax, s, x=-0.12, y=1.06):
    ax.text(x, y, s, transform=ax.transAxes, fontsize=11, fontweight='bold', va='bottom')


# =============== Figure 1: flowchart + design timeline
fig = plt.figure(figsize=(7.2, 8.4))
ax = fig.add_axes([0, 0.3, 1, 0.7]); ax.set_xlim(0, 100); ax.set_ylim(0, 104); ax.axis('off')


def box(x, y, w, h, text, fc, ec='#333333', bold=False, fs=7.2, color='black'):
    ax.add_patch(FancyBboxPatch((x - w/2, y - h/2), w, h, boxstyle='round,pad=0.25,rounding_size=0.8', fc=fc, ec=ec, lw=0.8))
    ax.text(x, y, text, ha='center', va='center', fontsize=fs, fontweight='bold' if bold else 'normal', color=color, linespacing=1.25)


def arrow(x0, y0, x1, y1):
    ax.annotate('', xy=(x1, y1), xytext=(x0, y0), arrowprops=dict(arrowstyle='-|>', lw=0.8, color='#333333', mutation_scale=7))


tag(ax, 'A', x=0.005, y=0.955)
cx = {'MIMIC-IV': 17, 'eICU': 50, 'SICdb': 83}
reason = ['Other cardiac surgery', 'End-stage kidney disease', 'Missing or ≥4 mg/dL baseline creatinine', '<6 hourly MAP values (0-24 h)', 'No creatinine 24 h-7 d']
sub = {'MIMIC-IV': 'US, single centre, 2008-2022', 'eICU': 'US, 72 contributing hospitals, 2014-2015', 'SICdb': 'Austria, single centre, 2013-2021'}
for db, x in cx.items():
    f = dict(flow[db]); vals = [v for _, v in flow[db]]
    box(x, 95, 30, 5, f'{LAB[db]}', COL[db], ec=COL[db], bold=True, fs=8.5, color='white')
    ax.text(x, 90.6, sub[db], ha='center', fontsize=6.5, color='#555555', style='italic')
    box(x, 83, 25, 6.5, f'First ICU stay after cardiac\nsurgery, age ≥18 y\nn = {vals[0]:,}', LIGHT[db])
    exc = [vals[i] - vals[i + 1] for i in range(5)]
    txt = 'Excluded: n = {:,}\n'.format(sum(exc)) + '\n'.join(f'{r}: {n:,}' for r, n in zip(reason, exc))
    box(x, 66.5, 30, 15, txt, '#F4F4F4', fs=6.2)
    box(x, 50, 25, 5, f'Eligible cohort\nn = {vals[5]:,}', LIGHT[db])
    box(x, 40, 30, 5, f'Excluded: AKI within first 24 h\nn = {vals[5] - vals[6]:,}', '#F4F4F4', fs=6.4)
    box(x, 29.5, 25, 6, f'Primary analytic cohort\nn = {vals[6]:,}', LIGHT[db], bold=True)
    for (y0, y1) in [(79.6, 74.2), (58.8, 52.6), (47.4, 42.6), (37.4, 32.6)]:
        arrow(x, y0, x, y1)
    g = P[P.db == db]; cnt = g.hrs65_cat.value_counts(); ev = g.groupby('hrs65_cat').y.mean() * 100
    tx = '\n'.join(f'{c}: n = {cnt[c]:,}  (AKI {ev[c]:.1f}%)' for c in ['0 h', '1-2 h', '>=3 h']).replace('>=', '≥')
    box(x, 15, 30, 13, 'Hours with MAP <65 mmHg (0-24 h)\n' + tx, 'white', fs=6.4)
    arrow(x, 26.4, x, 21.6)
ax.text(50, 3, f'Total primary cohort: n = {len(P):,} patients; AKI 24 h-7 d: n = {int(P.y.sum()):,} ({100*P.y.mean():.1f}%)',
        ha='center', fontsize=7.5, fontweight='bold')

# panel B: timeline
bx = fig.add_axes([0.06, 0.04, 0.9, 0.22]); bx.set_xlim(-60, 175); bx.set_ylim(0, 10); bx.axis('off')
tag(bx, 'B', x=-0.04, y=0.95)
bx.annotate('', xy=(172, 5), xytext=(-55, 5), arrowprops=dict(arrowstyle='-|>', lw=1.2, color='#333333'))
bx.add_patch(Rectangle((0, 4.2), 24, 1.6, fc='#E8A33D', ec='none', alpha=.9))
bx.add_patch(Rectangle((24, 4.2), 144, 1.6, fc='#7FA7D9', ec='none', alpha=.9))
bx.add_patch(Rectangle((-48, 4.2), 48, 1.6, fc='#BBBBBB', ec='none', alpha=.6))
for x, l in [(-48, 'Up to 7 days\nbefore ICU'), (0, 'ICU admission\nafter surgery (0 h)'), (24, 'Landmark\n24 h'), (168, 'Day 7')]:
    bx.plot([x, x], [3.6, 6.4], color='#333333', lw=1); bx.text(x, 2.6, l, ha='center', va='top', fontsize=7)
bx.text(-24, 7.0, 'Baseline creatinine\n(pre-operative; else first\nvalue within 6 h)', ha='center', fontsize=6.8, va='bottom')
bx.text(12, 7.0, 'Exposure window\nhourly MAP; hours\nbelow 55-75 mmHg', ha='center', fontsize=6.8, va='bottom', color='#9A5B00', fontweight='bold')
bx.text(96, 7.0, 'Primary outcome window: KDIGO creatinine AKI (24 h-7 d)\nalso AKI stage 2-3 (24 h-7 d)', ha='center', fontsize=6.8, va='bottom', color='#1F4E8C', fontweight='bold')
bx.text(96, 0.9, 'Any AKI 0-7 d and hospital death: eligible cohort, not limited to this window', ha='center', fontsize=6.3, color='#1F4E8C', style='italic')
bx.text(57, -0.6, 'Covariates: age, sex, weight, surgery type, baseline creatinine, diabetes, CKD, hypertension,\nvasoactive agents (0-24 h), maximum lactate and minimum haemoglobin (0-24 h)',
        ha='center', fontsize=6.3, color='#555555')
save(fig, 'Figure_1')

# =============== Figure 2: exposure description and crude incidence
fig, axs = plt.subplots(2, 3, figsize=(7.4, 5.4)); fig.subplots_adjust(hspace=0.55, wspace=0.38, left=0.08, right=0.98, top=0.93, bottom=0.1)
for i, db in enumerate(DBS):
    ax = axs[0, i]; g = P[P.db == db][['id', 'y']]
    h = H[H.db == db].merge(g, on='id')
    for yv, ls, lab in [(0, '-', 'No AKI'), (1, '--', 'AKI 24 h-7 d')]:
        s = h[h.y == yv].groupby('hr')['map'].agg(['mean', 'sem'])
        ax.plot(s.index, s['mean'], ls, color=COL[db], lw=1.4, label=lab)
        ax.fill_between(s.index, s['mean'] - 1.96 * s['sem'], s['mean'] + 1.96 * s['sem'], color=COL[db], alpha=.18, lw=0)
    ax.axhline(65, color='grey', lw=.6, ls=':'); ax.set_ylim(64, 86); ax.set_xticks([0, 6, 12, 18, 23])
    ax.set_xlabel('Hours after ICU admission'); ax.set_title(LAB[db]); tag(ax, 'ABC'[i])
    if i == 0: ax.set_ylabel('Mean arterial pressure (mmHg)')
    ax.legend(fontsize=6.5, loc='upper right')
cats = [(-1, 0, '0'), (0, 2, '1-2'), (2, 5, '3-5'), (5, 11, '6-11'), (11, 30, '≥12')]
P['hcat'] = pd.cut(P.hrs65, [c[0] for c in cats] + [30], labels=[c[2] for c in cats])
ax = axs[1, 0]; w = 0.26
for j, db in enumerate(DBS):
    pr = P[P.db == db].hcat.value_counts(normalize=True).reindex([c[2] for c in cats]) * 100
    ax.bar(np.arange(5) + (j - 1) * w, pr.values, w, color=COL[db], label=LAB[db])
ax.set_xticks(range(5)); ax.set_xticklabels([c[2] for c in cats]); ax.set_xlabel('Hours with MAP <65 mmHg'); ax.set_ylabel('Patients (%)')
ax.set_title('Exposure distribution'); ax.legend(fontsize=6.5); tag(ax, 'D')
ax = axs[1, 1]
for db in DBS:
    g = P[P.db == db].groupby('hcat').y.agg(['mean', 'size'])
    se = np.sqrt(g['mean'] * (1 - g['mean']) / g['size'])
    ax.errorbar(np.arange(5), g['mean'] * 100, yerr=1.96 * se * 100, color=COL[db], marker='o', ms=3.5, lw=1.2, capsize=2, label=LAB[db])
ax.set_xticks(range(5)); ax.set_xticklabels([c[2] for c in cats]); ax.set_xlabel('Hours with MAP <65 mmHg'); ax.set_ylabel('Crude AKI incidence (%)')
ax.set_title('AKI by hypotension duration'); tag(ax, 'E')
ax = axs[1, 2]; bins = [0, 65, 70, 75, 80, 85, 200]; labs = ['<65', '65-70', '70-75', '75-80', '80-85', '≥85']
P['mcat'] = pd.cut(P.map_mean, bins, labels=labs, right=False)
for db in DBS:
    g = P[P.db == db].groupby('mcat').y.agg(['mean', 'size']); g = g[g['size'] >= 20]
    se = np.sqrt(g['mean'] * (1 - g['mean']) / g['size'])
    ax.errorbar([labs.index(c) for c in g.index], g['mean'] * 100, yerr=1.96 * se * 100, color=COL[db], marker='o', ms=3.5, lw=1.2, capsize=2)
ax.set_xticks(range(6)); ax.set_xticklabels(labs, rotation=30); ax.set_xlabel('Mean MAP 0-24 h (mmHg)'); ax.set_ylabel('Crude AKI incidence (%)')
ax.set_title('AKI by mean MAP'); tag(ax, 'F')
save(fig, 'Figure_2')


# =============== Figure 3: adjusted associations
def get(an, db): return E[(E.analysis == an) & (E.db == db)].iloc[0]


fig = plt.figure(figsize=(7.4, 6.2))
gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.55, left=0.09, right=0.97, top=0.94, bottom=0.08)
ax = fig.add_subplot(gs[0, 0])
r = rcs['Pooled']; ax.fill_between(r['x'], r['lo'], r['hi'], color='#999999', alpha=.3, lw=0)
ax.plot(r['x'], r['OR'], color='black', lw=1.8, label='Pooled')
for db in DBS:
    x = rcs[db]['x']; k = (x >= np.percentile(P[P.db == db].map_mean, 5)) & (x <= np.percentile(P[P.db == db].map_mean, 95))
    ax.plot(x[k], rcs[db]['OR'][k], '--', color=COL[db], lw=1.0, label=LAB[db])
ax.axhline(1, color='grey', lw=.6); ax.axvline(65, color='grey', lw=.6, ls=':')
ax.set_yscale('log'); ax.set_yticks([0.6, 0.8, 1, 1.5, 2, 3]); ax.set_yticklabels(['0.6', '0.8', '1', '1.5', '2', '3']); ax.set_ylim(0.5, 3.2)
ax.set_xlabel('Mean MAP 0-24 h (mmHg)'); ax.set_ylabel('Adjusted OR for AKI (ref. 75 mmHg)')
ax.set_title('Dose-response (restricted cubic spline)'); ax.legend(fontsize=6.3, loc='upper right')
ax.text(0.03, 0.04, f"Pooled P non-linearity = {rcs['Pooled']['p_nonlin']:.3f}", transform=ax.transAxes, fontsize=6.5); tag(ax, 'A')


def forest(ax, rows, title, xlab, xlim=None, ref=1):
    y = 0; yt, yl = [], []
    for lab, an in rows[::-1]:
        top = y
        for db in ['SICdb', 'eICU', 'MIMIC-IV', 'Pooled']:
            q = E[(E.analysis == an) & (E.db == db)]
            if not len(q): continue
            q = q.iloc[0]
            ax.errorbar(q.OR, y, xerr=[[q.OR - q.lo], [q.hi - q.OR]], fmt='D' if db == 'Pooled' else 'o', color=COL[db],
                        ms=5 if db == 'Pooled' else 3.3, capsize=1.8, lw=1.1 if db == 'Pooled' else 0.9)
            y += 1
        yt.append((top + y - 1) / 2); yl.append(lab); y += 0.9
    ax.axvline(ref, color='grey', lw=.7, ls='--'); ax.set_yticks(yt); ax.set_yticklabels(yl); ax.set_xlabel(xlab); ax.set_title(title)
    ax.tick_params(axis='y', length=0)
    if xlim: ax.set_xlim(*xlim)


ax = fig.add_subplot(gs[0, 1])
forest(ax, [('Per 1 h MAP<65', 'Per 1 h MAP<65'), ('1-2 h vs 0 h', '1-2 h vs 0 h MAP<65'), ('≥3 h vs 0 h', '>=3 h vs 0 h MAP<65'),
            ('TWA-MAP<65\nper 1 mmHg', 'TWA-MAP<65, per 1 mmHg')], 'Primary exposure metrics', 'Adjusted OR (95% CI)')
ax.set_xscale('log'); ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator()); ax.set_xticks([0.5, 0.75, 1, 1.5, 2]); ax.set_xticklabels(['0.5', '0.75', '1', '1.5', '2']); tag(ax, 'B', x=-0.4)
from matplotlib.lines import Line2D
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=COL[d], label=LAB[d]) for d in DBS] + [Line2D([], [], marker='D', ls='', color='black', label='Pooled (random effects)')],
          fontsize=6.2, loc='upper center', bbox_to_anchor=(0.45, -0.17), ncol=2)
ax = fig.add_subplot(gs[1, 0])
for k, t in enumerate([55, 60, 65, 70, 75]):
    for j, db in enumerate(DBS + ['Pooled']):
        q = get(f'Per 1 h MAP<{t}', db); off = (j - 1.5) * 0.17
        ax.errorbar(k + off, q.OR, yerr=[[q.OR - q.lo], [q.hi - q.OR]], fmt='D' if db == 'Pooled' else 'o', color=COL[db],
                    ms=5 if db == 'Pooled' else 3.3, capsize=1.8, lw=1.1 if db == 'Pooled' else .9)
ax.axhline(1, color='grey', lw=.7, ls='--'); ax.set_xticks(range(5)); ax.set_xticklabels(['<55', '<60', '<65', '<70', '<75'])
ax.set_xlabel('MAP threshold (mmHg)'); ax.set_ylabel('Adjusted OR per hour below threshold'); ax.set_title('Threshold analysis'); tag(ax, 'C')
ax = fig.add_subplot(gs[1, 1])
forest(ax, [('<55', 'band:b_lt55'), ('55-59', 'band:b55_59'), ('60-64', 'band:b60_64'), ('70-74', 'band:b70_74'), ('≥75', 'band:b_ge75')],
       'MAP bands vs 65-69 mmHg', 'Adjusted OR per hour in band (95% CI)')
ax.set_ylabel('MAP band (mmHg)'); tag(ax, 'D', x=-0.25)
save(fig, 'Figure_3')

# =============== Figure 4: secondary, sensitivity and subgroup analyses (pooled)
pint = meta['pint']
rows = [('Secondary outcomes', None)] + [(a, a) for a in ['Late AKI stage 2-3', 'Any AKI 0-7 d (incl. early AKI)', 'Hospital mortality']] + \
       [('Sensitivity analyses', None)] + [(a, a) for a in ['Including other cardiac surgery', 'KDIGO 48-h rolling-window AKI definition', 'Pre-operative baseline creatinine only',
        'Multiple imputation (MICE, m=10)', 'Not adjusted for vasoactive agents', 'Lactate removed from model', 'Minimal model (age, sex, surgery, baseline Cr)']] + \
       [('SICdb: + CPB, cross-clamp, NYHA', 'SICdb + CPB, cross-clamp time, NYHA'), ('SICdb: + CPB, cross-clamp, NYHA, SAPS3', 'SICdb + CPB, cross-clamp, NYHA, SAPS3'),
        ('eICU: hospital-clustered SE', 'eICU, hospital-clustered SE')]
srows = []
for name in ['Age', 'Sex', 'Surgery', 'Kidney function', 'Diabetes', 'Hypertension', 'Vasoactive agent 0-24 h']:
    srows.append((f'{name}  (P-int = {pint[name]:.2f})', None))
    for an in E[(E.group == 'subgroup') & E.analysis.str.startswith(name + '|')].analysis.unique():
        srows.append(('   ' + an.split('|')[1].replace('>=', '≥'), an))
fig, axs = plt.subplots(2, 1, figsize=(6.8, 9.6), gridspec_kw={'height_ratios': [len(rows), len(srows)]}); fig.subplots_adjust(left=0.40, right=0.78, hspace=0.18, top=0.96, bottom=0.06)


def table_forest(ax, rows, title):
    n = len(rows); ax.set_ylim(-0.8, n - 0.2)
    for i, (lab, an) in enumerate(rows):
        y = n - 1 - i
        if an is None:
            ax.text(-0.02, y, lab, transform=ax.get_yaxis_transform(), ha='right', va='center', fontweight='bold', fontsize=7); continue
        q = E[(E.analysis == an) & (E.db == 'Pooled')]
        q = q.iloc[0] if len(q) else E[E.analysis == an].iloc[0]
        c = 'black' if q.db == 'Pooled' else COL[q.db]
        ax.errorbar(q.OR, y, xerr=[[q.OR - q.lo], [q.hi - q.OR]], fmt='D' if q.db == 'Pooled' else 'o', color=c, ms=4, capsize=1.8, lw=1)
        ax.text(-0.02, y, '  ' + lab.strip() if not lab.startswith('   ') else '      ' + lab.strip(), transform=ax.get_yaxis_transform(), ha='right', va='center', fontsize=6.8)
        ax.text(1.02, y, f'{q.OR:.2f} ({q.lo:.2f}-{q.hi:.2f})', transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=6.3)
    ax.axvline(1, color='grey', ls='--', lw=.7); ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlabel('Adjusted OR per hour MAP <65 mmHg'); ax.set_title(title)


table_forest(axs[0], rows, 'Secondary outcomes and sensitivity analyses'); tag(axs[0], 'A', x=-0.75, y=1.0)
table_forest(axs[1], srows, 'Subgroup analyses (pooled random effects)'); tag(axs[1], 'B', x=-0.75, y=1.0)
axs[0].set_xlim(0.97, 1.11); axs[1].set_xlim(0.97, 1.11)
for a in axs: a.text(1.02, 0.995, 'OR (95% CI)', transform=a.transAxes, fontsize=6.8, fontweight='bold', va='top')
save(fig, 'Figure_4')
print('figures done')
