"""Figure S1: directed acyclic graph of assumed relations between exposure, outcome and covariates."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({'font.family': 'Arial', 'font.size': 8, 'pdf.fonttype': 42})
fig, ax = plt.subplots(figsize=(7.2, 4.2)); ax.set_xlim(0, 100); ax.set_ylim(-4, 62); ax.axis('off')
N = {'base': (15, 30, 'Baseline covariates\nage, sex, weight, surgery type,\nbaseline creatinine, comorbidities', '#E8EEF8'),
     'expo': (46, 30, 'Hypotension\n(MAP <65 mmHg, 0-24 h)', '#F6DADA'),
     'post': (66, 50, 'Vasoactive support, lactate,\nhaemoglobin (0-24 h)', '#FFF3D6'),
     'aki': (88, 30, 'AKI\n(24 h-7 d)', '#DDEFE3'),
     'sev': (66, 8, 'Unmeasured severity\ncardiac output, bleeding,\nintraoperative hypotension;\nCVP (measured only in MIMIC-IV)', '#EEEEEE')}
W = {'base': 27, 'expo': 22, 'post': 24, 'aki': 13, 'sev': 30}; Hh = {'base': 11, 'expo': 8, 'post': 8, 'aki': 8, 'sev': 13}
for k, (x, y, t, c) in N.items():
    ax.add_patch(FancyBboxPatch((x - W[k] / 2, y - Hh[k] / 2), W[k], Hh[k], boxstyle='round,pad=0.3,rounding_size=1', fc=c,
                                ec='#555555', lw=0.8, ls='--' if k == 'sev' else '-'))
    ax.text(x, y, t, ha='center', va='center', fontsize=7.2, fontweight='bold' if k in ('expo', 'aki') else 'normal')


def edge(k, side):
    x, y = N[k][:2]; w, h = W[k] / 2 + 0.6, Hh[k] / 2 + 0.6
    return {'r': (x + w, y), 'l': (x - w, y), 't': (x, y + h), 'b': (x, y - h),
            'tr': (x + w * 0.6, y + h), 'tl': (x - w * 0.6, y + h), 'br': (x + w * 0.6, y - h), 'bl': (x - w * 0.6, y - h)}[side]


def arrow(a, sa, b, sb, rad=0.0, dashed=False):
    ax.annotate('', xy=edge(b, sb), xytext=edge(a, sa), arrowprops=dict(arrowstyle='-|>', lw=1.0, color='#333333', ls='--' if dashed else '-',
                shrinkA=0, shrinkB=0, connectionstyle=f'arc3,rad={rad}', mutation_scale=9))


arrow('base', 'r', 'expo', 'l'); arrow('base', 'br', 'aki', 'bl', rad=0.18); arrow('base', 't', 'post', 'l', rad=-0.25); arrow('expo', 'r', 'aki', 'l'); arrow('expo', 'tr', 'post', 'l')
arrow('post', 'r', 'aki', 't'); arrow('sev', 'l', 'expo', 'br', dashed=True); arrow('sev', 'r', 'aki', 'b', dashed=True); arrow('sev', 't', 'post', 'b', dashed=True)
ax.text(50, -2, 'Primary model: adjusts for baseline and 0-24 h variables (closer to a direct association).  Pre-exposure model: baseline only (total association).\n'
        'Marginal structural model: treats 0-24 h variables as time-varying confounders. Dashed: unmeasured.', ha='center', va='top', fontsize=6.6, color='#444444')
fig.savefig('Figure_S1_DAG.png', dpi=300, bbox_inches='tight'); fig.savefig('Figure_S1_DAG.pdf', bbox_inches='tight')
print('ok')
