"""ROC curves for the four models, internally and externally (Figure 4).

Internal curves use out-of-fold predictions from duplicate-aware stratified 5-fold cross-validation
(the first of the three repeats used in exp_main.py, seed 42), so every patient is predicted once by a
model that did not see them. The AUC of these pooled out-of-fold predictions can differ slightly from
the mean of the per-fold AUCs reported in Table 5. External curves use the saved predictions of models
trained on the whole source cohort (exp_main.py).

Usage: python3 -I src/exp_roc.py <jamalpur.csv> <dhaka.csv> <results_dir> <figs_dir>
"""
import sys, os, json, warnings
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_jamalpur, load_dhaka, make_model, duplicate_groups, FEATSETS, MODEL_NAMES, SEED

warnings.filterwarnings('ignore')
jam, dha, res, fig = sys.argv[1:5]
P = f'{res}/preds'; os.makedirs(P, exist_ok=True); os.makedirs(fig, exist_ok=True)
cols = FEATSETS['all8']
XJ, yJ, _ = load_jamalpur(jam)
XD, yD, _, _ = load_dhaka(dha)
COH = {'Jamalpur': (XJ[cols], yJ), 'Dhaka': (XD[cols], yD)}

# ---------------------------------------------------------------- internal out-of-fold predictions
oof_auc = {}
for c, (X, y) in COH.items():
    g = duplicate_groups(X)
    splits = list(StratifiedGroupKFold(5, shuffle=True, random_state=SEED).split(X, y, g))
    oof_auc[c] = {}
    for m in MODEL_NAMES:
        f = f'{P}/internal_oof_{c}_{m}.npy'
        if os.path.exists(f):
            p = np.load(f)
        else:
            p = np.zeros(len(y))
            for tr, te in splits:
                p[te] = make_model(m).fit(X.iloc[tr], y[tr]).predict_proba(X.iloc[te])[:, 1]
            np.save(f, p)
        oof_auc[c][m] = float(roc_auc_score(y, p))
        print('internal', c, m, round(oof_auc[c][m], 3), flush=True)
json.dump(oof_auc, open(f'{res}/roc_internal_oof_auc.json', 'w'), indent=1)

# ---------------------------------------------------------------- figure
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100']
MOD_C = {'LR': C[0], 'RF': C[1], 'GBM': C[2], 'Stacked': C[3]}
INK, INK2, GRID = '#0b0b0b', '#52514e', '#e4e3df'
plt.rcParams.update({'font.size': 10.5, 'axes.labelsize': 11, 'xtick.labelsize': 10, 'ytick.labelsize': 10,
                     'legend.fontsize': 9.5, 'axes.edgecolor': INK2, 'axes.labelcolor': INK, 'xtick.color': INK2,
                     'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'legend.frameon': False, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'font.family': 'DejaVu Sans'})

panels = [('(A) Internal: Jamalpur', 'int', 'Jamalpur', None),
          ('(B) Internal: Dhaka 2025', 'int', 'Dhaka', None),
          ('(C) External: Jamalpur → Dhaka 2025', 'ext', 'Jamalpur', 'Dhaka'),
          ('(D) External: Dhaka 2025 → Jamalpur', 'ext', 'Dhaka', 'Jamalpur')]
f, ax = plt.subplots(2, 2, figsize=(9.6, 9.2))
for a, (title, kind, src, tgt) in zip(ax.ravel(), panels):
    y = COH[src if kind == 'int' else tgt][1]
    for m in MODEL_NAMES:
        p = np.load(f'{P}/internal_oof_{src}_{m}.npy') if kind == 'int' else np.load(f'{P}/{src}_to_{tgt}_all8_{m}.npy')
        fpr, tpr, _ = roc_curve(y, p)
        a.plot(fpr, tpr, color=MOD_C[m], lw=2, label=f'{m} (AUC {roc_auc_score(y, p):.2f})')
    a.plot([0, 1], [0, 1], ls=':', color=INK2, lw=1.2, label='Chance (AUC 0.50)')
    a.set_xlim(0, 1); a.set_ylim(0, 1.01); a.set_aspect('equal')
    a.set_xlabel('1 − specificity (false-positive rate)'); a.set_ylabel('Sensitivity (true-positive rate)')
    a.text(0.5, -0.20, title, transform=a.transAxes, ha='center', va='top', fontsize=11, fontweight='bold', color=INK)
    a.legend(loc='lower right', fontsize=9)
f.tight_layout(h_pad=3.6, w_pad=2.0)
f.savefig(f'{fig}/fig4_roc.pdf'); f.savefig(f'{fig}/fig4_roc.png')
print('saved', flush=True)