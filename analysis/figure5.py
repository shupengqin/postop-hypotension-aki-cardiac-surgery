import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.linewidth': 0.8, 'pdf.fonttype': 42, 'axes.titleweight': 'bold', 'axes.titlesize': 9, 'legend.frameon': False})
DBS = ['MIMIC-IV', 'eICU', 'SICdb']; LAB = {'MIMIC-IV': 'MIMIC-IV', 'eICU': 'eICU-CRD', 'SICdb': 'SICdb'}
COL = {'MIMIC-IV': '#B03A2E', 'eICU': '#2E4FA3', 'SICdb': '#2E8B57', 'Pooled': '#222222'}
R = pd.read_pickle('msm_allres.pkl')


def meta(bs, ses):
    bs, ses = np.array(bs), np.array(ses); w = 1 / ses**2
    bf = (w * bs).sum() / w.sum(); Q = (w * (bs - bf)**2).sum(); k = len(bs)
    tau2 = max(0, (Q - (k - 1)) / (w.sum() - (w**2).sum() / w.sum()))
    wr = 1 / (ses**2 + tau2); return (wr * bs).sum() / wr.sum(), np.sqrt(1 / wr.sum())


def tag(ax, s, x=-0.14): ax.text(x, 1.05, s, transform=ax.transAxes, fontsize=11, fontweight='bold')


fig = plt.figure(figsize=(7.4, 6.4))
gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.85, left=0.2, right=0.97, top=0.94, bottom=0.12)

# A: per-interval OR, baseline-adjusted vs MSM, three thresholds
ax = fig.add_subplot(gs[0, 0])
specs = [('MAP <65', 'Primary: 6-h intervals, MAP<65'), ('MAP <60', '6-h intervals, MAP<60'), ('MAP <55', '6-h intervals, MAP<55')]
for i, (lab, key) in enumerate(specs):
    res = R[key]
    for j, db in enumerate(DBS):
        r = res[j]; b, se = r['msm_b'], r['msm_se']; x = i + (j - 1.5) * 0.17
        ax.errorbar(x, np.exp(b), yerr=[[np.exp(b) - np.exp(b - 1.96 * se)], [np.exp(b + 1.96 * se) - np.exp(b)]], fmt='o', color=COL[db], ms=3.3, capsize=1.8, lw=.9)
    for key2, off, mk, fc in [('msm', 0.5, 'D', '#222222'), ('unweighted', 0.72, 's', 'white')]:
        b, se = meta([r[key2 + '_b'] for r in res], [r[key2 + '_se'] for r in res])
        ax.errorbar(i + (off - 0.5) * 0.17 + 0.17 * 1.5 - 0.17 * 1.5 + 0.085 + (0.17 if key2 == 'unweighted' else 0), np.exp(b),
                    yerr=[[np.exp(b) - np.exp(b - 1.96 * se)], [np.exp(b + 1.96 * se) - np.exp(b)]], fmt=mk, color='#222222', mfc=fc, ms=5, capsize=1.8, lw=1.1)
ax.axhline(1, color='grey', ls='--', lw=.7); ax.set_xticks(range(3)); ax.set_xticklabels([s[0] for s in specs])
ax.set_ylabel('OR per 6-h interval with hypotension'); ax.set_title('MSM: per-interval association'); tag(ax, 'A', x=-0.3)
ax.legend(handles=[Line2D([], [], marker='o', ls='', color=COL[d], label=f'{LAB[d]} (MSM)') for d in DBS] +
          [Line2D([], [], marker='D', ls='', color='#222222', label='Pooled MSM-IPTW'),
           Line2D([], [], marker='s', ls='', color='#222222', mfc='white', label='Pooled, baseline-adjusted only')],
          fontsize=6.2, loc='upper left')
ax.set_ylim(0.75, 2.4)

# B: cumulative number of hypotensive intervals (pooled MSM)
ax = fig.add_subplot(gs[0, 1])
for t, key, c, off in [('MAP <65', 'Primary: 6-h intervals, MAP<65', '#222222', -0.12), ('MAP <60', '6-h intervals, MAP<60', '#8E44AD', 0.12)]:
    res = R[key]; xs, ys, lo, hi = [0], [1], [1], [1]
    for i, lev in enumerate(['1', '2', '3+']):
        b, se = meta([r[f'cat{lev}_b'] for r in res], [r[f'cat{lev}_se'] for r in res])
        xs.append(i + 1); ys.append(np.exp(b)); lo.append(np.exp(b - 1.96 * se)); hi.append(np.exp(b + 1.96 * se))
    xs = np.array(xs) + off
    ax.errorbar(xs, ys, yerr=[np.array(ys) - np.array(lo), np.array(hi) - np.array(ys)], fmt='-o', color=c, ms=4, capsize=2, lw=1.2, label=t)
ax.axhline(1, color='grey', ls='--', lw=.7); ax.set_xticks(range(4)); ax.set_xticklabels(['0\n(ref.)', '1', '2', '3-4'])
ax.set_xlabel('Number of 6-h intervals with hypotension (0-24 h)'); ax.set_ylabel('Pooled MSM-IPTW OR for AKI')
ax.set_title('Cumulative exposure'); ax.legend(fontsize=6.8, loc='upper left'); tag(ax, 'B', x=-0.3)

# C: covariate balance (love plot), primary specification
ax = fig.add_subplot(gs[1, 0])
names = {'map_prev': 'MAP, prior 6 h', 'hr_prev': 'Heart rate, prior 6 h', 'vaso_prev': 'Vasoactive, prior 6 h',
         'lact_last': 'Last lactate', 'hb_last': 'Last haemoglobin'}
for j, r in enumerate(R['Primary: 6-h intervals, MAP<65']):
    for i, (k, nm) in enumerate(names.items()):
        b0, b1 = r['balance'][k]; y = len(names) - 1 - i + (j - 1) * 0.18
        ax.plot([abs(b0), abs(b1)], [y, y], color=COL[r['db']], lw=.6, alpha=.6)
        ax.plot(abs(b0), y, 'o', mfc='white', mec=COL[r['db']], ms=4); ax.plot(abs(b1), y, 'o', color=COL[r['db']], ms=4)
ax.axvline(0.1, color='grey', ls='--', lw=.7); ax.set_yticks(range(len(names))); ax.set_yticklabels(list(names.values())[::-1])
ax.set_xlabel('Absolute standardised mean difference'); ax.set_title('Confounder balance'); tag(ax, 'C', x=-0.55)
ax.legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='grey', label='Unweighted'), Line2D([], [], marker='o', ls='', color='grey', label='IPTW-weighted')],
          fontsize=6.5, loc='lower right')

# D: sensitivity of MSM estimate
ax = fig.add_subplot(gs[1, 1])
rows = [('Primary (6-h intervals)', 'Primary: 6-h intervals, MAP<65', 1), ('3-h intervals*', '3-h intervals, MAP<65', 1),
        ('≥20 monitored hours', '6-h intervals, MAP<65, >=20 monitored h', 1)]
for i, (lab, key, scale) in enumerate(rows[::-1]):
    res = R[key]; b, se = meta([r['msm_b'] for r in res], [r['msm_se'] for r in res]); b, se = b * scale, se * scale
    ax.errorbar(np.exp(b), i, xerr=[[np.exp(b) - np.exp(b - 1.96 * se)], [np.exp(b + 1.96 * se) - np.exp(b)]], fmt='D', color='#222222', ms=5, capsize=2)
    ax.text(0.70, i + 0.22, f'{np.exp(b):.2f} ({np.exp(b-1.96*se):.2f}-{np.exp(b+1.96*se):.2f})', transform=ax.get_yaxis_transform(), va='center', fontsize=6.6)
ax.axvline(1, color='grey', ls='--', lw=.7); ax.set_yticks(range(len(rows))); ax.set_yticklabels([r[0] for r in rows[::-1]])
ax.set_xlabel('Pooled OR per interval with MAP <65 mmHg'); ax.set_title('MSM sensitivity analyses'); tag(ax, 'D', x=-0.75)
ax.set_xlim(0.95, 1.25); ax.set_ylim(-0.6, len(rows) - 0.4)
fig.text(0.53, 0.02, '*Per 3-hour interval (not rescaled); other rows per 6-hour interval.', fontsize=6.3, color='#555555')
fig.savefig('Figure_5.pdf'); fig.savefig('Figure_5.png', dpi=300)
print('ok')
