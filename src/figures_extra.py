"""Additional manuscript figures (audit, transfer heatmap, sensitivity, dataset shift, published vs reproduced).

Usage:
  python3 -I src/figures_extra.py <data_dir> <results_dir> <interaction_dir> <out_dir>

<data_dir>        folder with jamalpur_2024.csv, dhaka_2025.csv, kalai_xrsbyjs24t.csv, multisite_fmkp6fwrrk.csv
<results_dir>     folder with main_results.json, sensitivity2_results.json, third_cohort_results.json,
                  shift_results.json and leakage_results.json (from exp_main, exp_sensitivity2,
                  exp_third_cohort, exp_shift and exp_leakage)
<interaction_dir> folder with interaction_results.json (from exp_interaction.py)
<out_dir>         where the PDFs are written

Writes fig_audit.pdf, fig_transfer.pdf, fig_sensitivity.pdf, fig_shift.pdf and fig_published.pdf,
each 5.15 in wide (the text width of the Springer Nature template), panels labelled (A), (B), (C) underneath.
"""
import os
import sys
import json

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.ticker import NullFormatter
from sklearn.impute import SimpleImputer
from imblearn.over_sampling import SMOTE
from imblearn.combine import SMOTEENN

DD, RES, INTER, OUT = sys.argv[1:5]
os.makedirs(OUT, exist_ok=True)

plt.rcParams.update({
    'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
    'xtick.direction': 'out', 'ytick.direction': 'out', 'legend.frameon': False,
    'axes.titleweight': 'normal', 'axes.titlelocation': 'left',
    'savefig.dpi': 400, 'savefig.bbox': 'tight', 'pdf.fonttype': 42, 'ps.fonttype': 42})

W = 5.15
POS, NEG, GREY, DARK = '#D1495B', '#2A78D6', '#9A9A9A', '#3D4A5C'
MODELS = ['LR', 'RF', 'GBM', 'Stacked']
MOD_C = {'LR': '#2a78d6', 'RF': '#eb6834', 'GBM': '#1baf7a', 'Stacked': '#eda100'}
MOD_M = {'LR': 'o', 'RF': 's', 'GBM': 'D', 'Stacked': '^'}
C3 = ['Jamalpur 2024', 'Dhaka 2025', 'Dhaka 2023']
COH = {'Jamalpur 2024': ('#6B5FB5', 'o'), 'Dhaka 2025': ('#A65E2E', 's'), 'Dhaka 2023': ('#4D4D4D', '^')}


def bottom_label(ax, text, y):
    ax.text(0.5, y, text, transform=ax.transAxes, ha='center', va='top', fontsize=9, fontweight='bold')


def jload(path):
    with open(path) as f:
        return json.load(f)


M = jload(f'{RES}/main_results.json')
S2 = jload(f'{RES}/sensitivity2_results.json')
T = jload(f'{RES}/third_cohort_results.json')
S = jload(f'{RES}/shift_results.json')
LK = jload(f'{RES}/leakage_results.json')['Jamalpur']['RF']
I = jload(f'{INTER}/interaction_results.json')

# ------------------------------------------------------------------ audit figure
k = pd.read_csv(f'{DD}/kalai_xrsbyjs24t.csv')
k = k[k['Final Output'].notna() & k['WBC Count'].notna()].copy()
kpos = (k['Final Output'].astype(float) == 1.0).values
wbc_k = k['WBC Count'].astype(float).values / 1000.0
acc_rule = float(((wbc_k < 3.8) == kpos).mean())

j = pd.read_csv(f'{DD}/jamalpur_2024.csv')
m = pd.read_csv(f'{DD}/multisite_fmkp6fwrrk.csv')
jcols = ['Gender', 'Age', 'Hemoglobin(g/dl)', 'Neutrophils(%)', 'Lymphocytes(%)', 'MCV(fl)', 'RDW-CV(%)',
         'Total Platelet Count(/cumm)', 'MPV(fl)', 'PDW(%)', 'PCT(%)', 'Total WBC count(/cumm)']
mcols = ['Sex', 'Age', 'Hemoglobin(Hb%)', 'Neutrophils', 'Lymphocytes', 'MCV(fl)', 'RDW-CV(%)', 'Platelet Count',
         'MPV(fl)', 'PDW(%)', 'PCT(%)', 'Total WBC count(/cumm)']


def keyf(df, cols):
    parts = [df[cols[0]].astype(str).str.strip().str.lower()] + [df[c].astype(float).round(4).astype(str) for c in cols[1:]]
    return pd.Series(['|'.join(t) for t in zip(*parts)], index=df.index)


jk, mk = keyf(j, jcols), keyf(m, mcols)
matched = mk.isin(set(jk))
n_match, n_ms = int(matched.sum()), len(m)
jlab = pd.Series(j['Result'].str.lower().values, index=jk.values)
same = sum(1 for idx in m.index[matched] if set(jlab[[mk[idx]]].values) == {str(m.loc[idx, 'Result']).lower()})
print(f'Kalai rule accuracy {acc_rule:.4f}; multi-site matched {n_match}/{n_ms}, same label {same}')

fig, ax = plt.subplots(1, 2, figsize=(W, 2.6), gridspec_kw=dict(width_ratios=[1.35, 1], wspace=0.45))
rng = np.random.default_rng(0)
for i, (mask, col) in enumerate([(~kpos, NEG), (kpos, POS)]):
    v = wbc_k[mask]
    ax[0].scatter(v, i + rng.uniform(-0.28, 0.28, len(v)), s=5, color=col, alpha=0.45, lw=0)
ax[0].axvline(3.8, color=DARK, lw=1.0, ls='--')
ax[0].text(4.1, 1.55, 'cut-off 3.8', fontsize=7, color=DARK, va='center', ha='left')
ax[0].set_yticks([0, 1]); ax[0].set_yticklabels(['Test-\nnegative', 'Test-\npositive']); ax[0].set_ylim(-0.6, 1.8)
ax[0].set_xscale('log'); ax[0].set_xticks([2, 4, 6, 10]); ax[0].set_xticklabels(['2', '4', '6', '10'])
ax[0].xaxis.set_minor_formatter(NullFormatter()); ax[0].set_xlim(1.5, 13)
ax[0].set_xlabel('WBC count (×10³/µL, log scale)')
ax[0].set_title(f'One cut-off reproduces {acc_rule*100:.1f}% of labels', fontsize=8)
bottom_label(ax[0], '(A) Kalai dataset', y=-0.34)
ax[1].bar([0], [n_match], color=POS, width=0.6); ax[1].bar([1], [n_ms - n_match], color=GREY, width=0.6)
ax[1].text(0, n_match + 40, f'{n_match:,}', ha='center', fontsize=8)
ax[1].text(1, n_ms - n_match + 40, f'{n_ms - n_match:,}', ha='center', fontsize=8)
ax[1].set_xticks([0, 1]); ax[1].set_xticklabels(['identical to a\nJamalpur record', 'no match'])
ax[1].set_ylabel('Multi-site records'); ax[1].set_ylim(0, 2200); ax[1].set_xlim(-0.6, 1.6)
ax[1].set_title(f'{same} of {n_match} carry the same label', fontsize=8)
bottom_label(ax[1], '(B) Multi-site vs. Jamalpur', y=-0.34)
fig.savefig(f'{OUT}/fig_audit.pdf'); plt.close(fig)

# ------------------------------------------------------------------ transfer heatmap
key = {'Jamalpur 2024': 'Jamalpur', 'Dhaka 2025': 'Dhaka2025', 'Dhaka 2023': 'Dhaka2023'}
ikey = {'Jamalpur 2024': 'Jamalpur', 'Dhaka 2025': 'Dhaka', 'Dhaka 2023': 'Riya'}


def mat(model):
    A = np.zeros((3, 3)); dag = np.zeros((3, 3), bool)
    for i, s_ in enumerate(C3):
        for jx, t_ in enumerate(C3):
            if s_ == t_:
                A[i, jx] = T['internal']['shared7'][ikey[s_]][model][0]
            else:
                A[i, jx] = S['E_harmonised'][f'{key[s_]}->{key[t_]}'][model]['none']
                dag[i, jx] = {s_, t_} == {'Jamalpur 2024', 'Dhaka 2025'}
    return A, dag


fig, ax = plt.subplots(1, 2, figsize=(4.75, 2.75), gridspec_kw=dict(wspace=0.1))
norm = TwoSlopeNorm(vmin=0.3, vcenter=0.5, vmax=1.0)
for a, mdl, lab in [(ax[0], 'RF', '(A) Random forest'), (ax[1], 'LR', '(B) Logistic regression')]:
    A, dag = mat(mdl)
    im = a.imshow(A, cmap='RdBu', norm=norm)
    for i in range(3):
        for jx in range(3):
            v = A[i, jx]
            a.text(jx, i, f'{v:.2f}' + ('†' if dag[i, jx] else ''), ha='center', va='center', fontsize=8,
                   color='white' if abs(v - 0.5) > 0.3 else 'black', fontweight='bold' if i == jx else 'normal')
    a.set_xticks(range(3)); a.set_xticklabels(['Jamalpur\n2024', 'Dhaka\n2025', 'Dhaka\n2023'])
    a.set_yticks(range(3)); a.set_yticklabels(C3 if a is ax[0] else [])
    a.tick_params(length=0)
    for sp in a.spines.values():
        sp.set_visible(False)
    a.set_xlabel('Tested on', fontsize=8)
    bottom_label(a, lab, y=-0.38)
ax[0].set_ylabel('Trained on', fontsize=8)
cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, ticks=[0.3, 0.5, 0.7, 0.9])
cb.set_label('AUC (0.5 = chance)', fontsize=7); cb.ax.tick_params(labelsize=7)
fig.savefig(f'{OUT}/fig_transfer.pdf'); plt.close(fig)

# ------------------------------------------------------------------ sensitivity dot plot
rows = [('Main analysis (8 features)', lambda d, mm: M['external'][f'all8|{d}'][mm]['auc']),
        ('Without RBC', lambda d, mm: M['external'][f'noRBC|{d}'][mm]['auc']),
        ('Ages 15–60', lambda d, mm: M['age_restricted'][f'all8|{d}'][mm]['auc']),
        ('Ages 15–60, without RBC', lambda d, mm: M['age_restricted'][f'noRBC|{d}'][mm]['auc']),
        ('Platelets + WBC only', lambda d, mm: M['external'][f'PLT+WBC|{d}'][mm]['auc']),
        ('Differential sum ≤ 100%', lambda d, mm: S2['diff_le100']['external'][d][mm]['auc']),
        ('Flagged Dhaka values kept', lambda d, mm: S2['raw_extremes']['external'][d][mm]['auc']),
        ('Without class weights', lambda d, mm: S2['unweighted']['external'][d][mm]['auc'])]
vals = {d: {r: {mm: g(d, mm) for mm in MODELS} for r, g in rows} for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']}
fig, ax = plt.subplots(1, 2, figsize=(4.7, 3.1), sharey=True, gridspec_kw=dict(wspace=0.08))
yy = np.arange(len(rows))[::-1]
for a, d, lab in [(ax[0], 'Jamalpur->Dhaka', '(A) Jamalpur → Dhaka'), (ax[1], 'Dhaka->Jamalpur', '(B) Dhaka → Jamalpur')]:
    for y, (r, _) in zip(yy, rows):
        a.axhline(y, color='#EEEEEE', lw=0.6, zorder=0)
        for mm in MODELS:
            a.scatter(vals[d][r][mm], y, color=MOD_C[mm], marker=MOD_M[mm], s=20, zorder=3, edgecolor='white',
                      linewidth=0.3, label=mm if (y == yy[0] and a is ax[0]) else None)
    a.axvline(0.5, color=GREY, ls=':', lw=1)
    a.set_xlim(0.4, 0.85); a.set_xticks([0.4, 0.6, 0.8]); a.set_xlabel('External AUC')
    bottom_label(a, lab, y=-0.2)
ax[0].set_yticks(yy); ax[0].set_yticklabels([r for r, _ in rows]); ax[0].set_ylim(-0.6, len(rows) - 0.4)
ax[1].tick_params(axis='y', length=0)
fig.legend(*ax[0].get_legend_handles_labels(), loc='upper center', ncol=4, fontsize=7, bbox_to_anchor=(0.6, 1.03),
           handletextpad=0.2, columnspacing=1.0)
fig.savefig(f'{OUT}/fig_sensitivity.pdf'); plt.close(fig)

# ------------------------------------------------------------------ dataset-shift figure
feats = ['PLT', 'Neut', 'RBC', 'HCT', 'Lymph', 'WBC', 'Age', 'Male']
LAB = {'PLT': 'Platelets', 'Neut': 'Neutrophils (%)', 'RBC': 'RBC', 'HCT': 'HCT', 'Lymph': 'Lymphocytes (%)',
       'WBC': 'WBC', 'Age': 'Age', 'Male': 'Male sex'}
d25 = pd.read_csv(f'{DD}/dhaka_2025.csv')
jp, jw = j['Total Platelet Count(/cumm)'] / 1000, j['Total WBC count(/cumm)'] / 1000
dp, dw = d25['PLT'].astype(float), d25['WBC'].astype(float)
keep = (dp >= 5) & (dw >= 1)
dp, dw = dp[keep], dw[keep]
jr = (jp.min(), jp.max(), jw.min(), jw.max())
dirs = [('Jamalpur->Dhaka2025', 'J → D25'), ('Jamalpur->Dhaka2023', 'J → D23'), ('Dhaka2025->Dhaka2023', 'D25 → D23'),
        ('Dhaka2023->Dhaka2025', 'D23 → D25'), ('Dhaka2025->Jamalpur', 'D25 → J'), ('Dhaka2023->Jamalpur', 'D23 → J')]
fig = plt.figure(figsize=(4.85, 6.1))
gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], width_ratios=[1.2, 1], hspace=0.7, wspace=0.62)
a0 = fig.add_subplot(gs[0, 0]); a1 = fig.add_subplot(gs[0, 1]); a2 = fig.add_subplot(gs[1, :])
ys = np.arange(len(feats))[::-1] + 1.6
for kk, c in enumerate(C3):
    for yi, f in zip(ys, feats):
        src = I['all3']['per_feature'].get(f) or I['JD']['per_feature'][f]
        if c not in src['OR_by_cohort']:
            continue
        est, lo, hi = src['OR_by_cohort'][c]
        y_ = yi + 0.24 - 0.24 * kk
        a0.plot([lo, hi], [y_, y_], color=COH[c][0], lw=1.0)
        a0.scatter([est], [y_], color=COH[c][0], marker=COH[c][1], s=16, zorder=3, label=c if f == 'PLT' else None)
a0.axvline(1, color=GREY, ls=':', lw=1)
a0.set_xscale('log'); a0.set_xticks([0.03, 0.1, 0.3, 1, 3]); a0.set_xticklabels(['0.03', '0.1', '0.3', '1', '3'])
a0.xaxis.set_minor_formatter(NullFormatter())
a0.set_yticks(ys); a0.set_yticklabels([LAB[f] for f in feats]); a0.set_ylim(-0.3, ys.max() + 0.6)
a0.set_xlabel('Odds ratio per SD (log)', fontsize=8)
a0.legend(fontsize=7, loc='lower left', ncol=2, handletextpad=0.15, columnspacing=0.5, borderaxespad=0.0,
          bbox_to_anchor=(-0.02, -0.01))
bottom_label(a0, '(A) Associations by cohort', y=-0.24)
a1.scatter(dp, dw, s=3, color=COH['Dhaka 2025'][0], alpha=0.35, lw=0, marker='s')
a1.scatter(jp, jw, s=3, color=COH['Jamalpur 2024'][0], alpha=0.35, lw=0)
a1.add_patch(plt.Rectangle((jr[0], jr[2]), jr[1] - jr[0], jr[3] - jr[2], fill=False, ec='black', lw=1.0, ls='--'))
a1.set_xscale('log'); a1.set_yscale('log')
a1.set_xticks([10, 100, 1000]); a1.set_xticklabels(['10', '100', '1k']); a1.xaxis.set_minor_formatter(NullFormatter())
a1.set_yticks([1, 3, 10, 30]); a1.set_yticklabels(['1', '3', '10', '30']); a1.yaxis.set_minor_formatter(NullFormatter())
a1.set_xlabel('Platelets (×10³/µL)', fontsize=8); a1.set_ylabel('WBC (×10³/µL)', fontsize=8)
a1.set_title('dashed box = Jamalpur range', fontsize=7)
bottom_label(a1, '(B) Value ranges', y=-0.24)
xs = np.arange(len(dirs))
for off, mdl, mkr in [(-0.12, 'RF', 'o'), (0.12, 'GBM', 'D')]:
    raw = [S['E_harmonised'][kd][mdl]['none'] for kd, _ in dirs]
    zs = [S['E_harmonised'][kd][mdl]['zscore'] for kd, _ in dirs]
    for x, r0, z0 in zip(xs + off, raw, zs):
        a2.plot([x, x], [r0, z0], color='#BBBBBB', lw=1.0, zorder=1)
    a2.scatter(xs + off, raw, color=DARK, marker=mkr, s=18, zorder=3, label=f'{mdl}, original values')
    a2.scatter(xs + off, zs, facecolor='white', edgecolor=DARK, marker=mkr, s=18, zorder=3, label=f'{mdl}, standardised')
a2.axhline(0.5, color=GREY, ls=':', lw=1)
a2.set_xticks(xs); a2.set_xticklabels([lab for _, lab in dirs])
a2.set_ylabel('External AUC', fontsize=8); a2.set_ylim(0.4, 1.0); a2.set_xlim(-0.5, len(dirs) - 0.5)
a2.legend(fontsize=7, ncol=4, loc='lower center', bbox_to_anchor=(0.5, 1.0), handletextpad=0.15, columnspacing=0.6)
bottom_label(a2, '(C) Transfer before and after within-cohort standardisation', y=-0.2)
fig.savefig(f'{OUT}/fig_shift.pdf'); plt.close(fig)

# ------------------------------------------------------------------ published vs reproduced
corr = [LK[kk]['acc'][0] * 100 for kk in ['correct_ros_split', 'correct_smote_split', 'correct_smoteenn']]
leak = [LK[kk]['acc'][0] * 100 for kk in ['leaky_ros_split', 'leaky_smote_split', 'leaky_smoteenn']]
yj = (j.Result == 'positive').astype(int).values
Xj = j.drop(columns='Result').copy(); Xj['Gender'] = (Xj.Gender == 'Male').astype(int)
Xi = SimpleImputer(strategy='median').fit_transform(Xj.astype(float))
_, ys_ = SMOTE(random_state=42).fit_resample(Xi, yj)
_, ye_ = SMOTEENN(random_state=42).fit_resample(Xi, yj)
stages = [('Original', int(yj.sum()), int((1 - yj).sum())), ('SMOTE', int(ys_.sum()), int((1 - ys_).sum())),
          ('SMOTE\n+ ENN', int(ye_.sum()), int((1 - ye_).sum()))]
published_j = [93.7, 96.4, 95.8, 84.5]      # Table 1: Tuhin et al. (CV and test), Tanvir et al., Hasan et al.
published_k = [99.89, 100.0, 99.49, 99.49]  # Table 1: Sarker et al., Das et al. (two values), Haque et al.
majority = 100 * yj.mean()
fig, ax = plt.subplots(1, 2, figsize=(W, 3.0), gridspec_kw=dict(width_ratios=[1.7, 1], wspace=0.42))
rlab = ['Published\n(Jamalpur)', 'Our leaky', 'Our correct', 'Published\n(Kalai)', 'One WBC\ncut-off']
y = {r: 4 - i for i, r in enumerate(rlab)}
ax[0].scatter(published_j, [y[rlab[0]]] * 4, s=26, color=DARK, zorder=3)
ax[0].scatter(leak, [y[rlab[1]]] * 3, s=26, color=POS, marker='s', zorder=3)
ax[0].scatter(corr, [y[rlab[2]]] * 3, s=26, color=NEG, marker='D', zorder=3)
ax[0].scatter(published_k, [y[rlab[3]]] * 4, s=26, color=DARK, zorder=3)
ax[0].scatter([acc_rule * 100], [y[rlab[4]]], s=40, color=POS, marker='*', zorder=3)
ax[0].axvline(majority, color=GREY, ls=':', lw=1)
ax[0].text(majority + 0.6, 0.0, 'always "positive"', fontsize=7, color='#6B6B6B', va='center')
ax[0].axhline(1.5, color='#DDDDDD', lw=0.8)
ax[0].set_yticks(range(5)); ax[0].set_yticklabels(rlab[::-1])
ax[0].set_xlim(64, 103.5); ax[0].set_ylim(-0.7, 4.7); ax[0].set_xlabel('Accuracy (%)')
ax[0].set_title('Leakage or one threshold reproduces\nthe published accuracies', fontsize=8)
bottom_label(ax[0], '(A) Published vs. reproduced', y=-0.25)
xb = np.arange(3)
ax[1].bar(xb, [s_[1] for s_ in stages], color=POS, width=0.62, label='positive')
ax[1].bar(xb, [s_[2] for s_ in stages], bottom=[s_[1] for s_ in stages], color=NEG, width=0.62, label='negative')
for i, (_, p, n) in enumerate(stages):
    ax[1].text(i, p + n + 50, f'{p + n:,}', ha='center', fontsize=7)
ax[1].set_xticks(xb); ax[1].set_xticklabels([s_[0] for s_ in stages])
ax[1].set_ylabel('Records'); ax[1].set_ylim(0, 2900)
ax[1].legend(fontsize=7, loc='upper left', ncol=2, bbox_to_anchor=(-0.02, 1.02), handlelength=1, columnspacing=0.8)
ax[1].set_title('Leaky SMOTEENN keeps\na smaller, easier subset', fontsize=8)
bottom_label(ax[1], '(B) Leaky SMOTEENN', y=-0.25)
fig.savefig(f'{OUT}/fig_published.pdf'); plt.close(fig)
print('saved 5 figures to', OUT)
