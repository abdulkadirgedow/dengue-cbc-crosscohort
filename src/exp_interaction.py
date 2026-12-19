"""Do blood-count associations with the recorded dengue result differ between cohorts?

Logistic regression with cohort x feature interaction terms (post hoc dataset-shift analysis).

  Main-effects model:  logit P(y=1) = cohort intercepts + sum_k beta_k x_k
  Interaction model:   main-effects model + cohort x x_k for every feature k

A likelihood-ratio test (LRT) of the interaction model against the main-effects model asks whether
any association differs between cohorts; adding one cohort x feature term at a time gives a test per
feature (Holm-adjusted). Cohort-specific odds ratios per pooled SD show the size and direction of each
association. Continuous features are standardised with the pooled mean and SD of the cohorts compared;
sex stays 0/1. Records with any missing value (the flagged values set to missing) are excluded.

Usage: python exp_interaction.py JAMALPUR.csv DHAKA2025.csv DHAKA2023.csv OUTDIR
Writes OUTDIR/interaction_results.json and OUTDIR/tab_interaction.tex
"""
import sys, os, json
import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_jamalpur, load_dhaka
from exp_third_cohort_loader import load_riya

jam, dha, riy, out = sys.argv[1:5]
os.makedirs(out, exist_ok=True)

XJ, yJ, _ = load_jamalpur(jam)
XD, yD, _, _ = load_dhaka(dha)
XR, yR, _, _ = load_riya(riy)
COH = {'Jamalpur 2024': (XJ, yJ), 'Dhaka 2025': (XD, yD), 'Dhaka 2023': (XR, yR)}
LABEL = {'Age': 'Age', 'Male': 'Male sex', 'PLT': 'Platelets', 'WBC': 'WBC', 'HCT': 'HCT',
         'RBC': 'RBC', 'Lymph': r'Lymphocytes (\%)', 'Neut': r'Neutrophils (\%)'}


def build(cohorts, feats):
    parts = []
    for c in cohorts:
        X, y = COH[c]
        d = X[feats].copy(); d['y'] = y; d['cohort'] = c
        parts.append(d)
    d = pd.concat(parts, ignore_index=True)
    n_all = len(d)
    d = d.dropna().reset_index(drop=True)
    cont = [f for f in feats if f != 'Male']
    d[cont] = (d[cont] - d[cont].mean()) / d[cont].std(ddof=0)   # pooled standardisation
    return d, n_all


def design(d, cohorts, feats, inter):
    X = pd.DataFrame(index=d.index)
    X['const'] = 1.0
    for c in cohorts[1:]:
        X['C_' + c] = (d.cohort == c).astype(float)
    for f in feats:
        X[f] = d[f]
    for f in inter:
        for c in cohorts[1:]:
            X[f + ':' + c] = d[f] * (d.cohort == c)
    return X


def fit(d, X):
    return sm.Logit(d.y.values, X).fit(disp=0, maxiter=200, method='newton')


def analyse(cohorts, feats):
    d, n_all = build(cohorts, feats)
    m0 = fit(d, design(d, cohorts, feats, []))
    m1 = fit(d, design(d, cohorts, feats, feats))
    df_g = len(feats) * (len(cohorts) - 1)
    lr_g = 2 * (m1.llf - m0.llf)
    res = {'cohorts': cohorts, 'features': feats, 'n_used': int(len(d)), 'n_total': int(n_all),
           'n_by_cohort': {c: int((d.cohort == c).sum()) for c in cohorts},
           'global': {'LR': float(lr_g), 'df': df_g, 'p': float(chi2.sf(lr_g, df_g))},
           'aic_main': float(m0.aic), 'aic_interaction': float(m1.aic), 'per_feature': {}}
    pvals = []
    for f in feats:
        mf = fit(d, design(d, cohorts, feats, [f]))
        lr = 2 * (mf.llf - m0.llf); dff = len(cohorts) - 1
        p = float(chi2.sf(lr, dff)); pvals.append(p)
        ors = {}
        for c in cohorts:   # cohort-specific OR per pooled SD (from separate within-cohort models)
            dc = d[d.cohort == c]
            Xc = sm.add_constant(dc[feats], has_constant='add')
            mc = sm.Logit(dc.y.values, Xc).fit(disp=0, maxiter=200, method='newton')
            b, se = mc.params[f], mc.bse[f]
            ors[c] = [float(np.exp(b)), float(np.exp(b - 1.96 * se)), float(np.exp(b + 1.96 * se))]
        res['per_feature'][f] = {'LR': float(lr), 'df': dff, 'p': p, 'OR_by_cohort': ors}
    adj = multipletests(pvals, method='holm')[1]
    for f, a in zip(feats, adj):
        res['per_feature'][f]['p_holm'] = float(a)
    return res


R = {'JD': analyse(['Jamalpur 2024', 'Dhaka 2025'], ['Age', 'Male', 'PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut']),
     'all3': analyse(['Jamalpur 2024', 'Dhaka 2025', 'Dhaka 2023'], ['Age', 'Male', 'PLT', 'WBC', 'RBC', 'Lymph', 'Neut'])}
json.dump(R, open(os.path.join(out, 'interaction_results.json'), 'w'), indent=1)


def fp(p):
    if p < 0.001:
        return '$<$0.001'
    return f'{p:.3f}'


def fo(v):
    return f'{v[0]:.2f} ({v[1]:.2f}--{v[2]:.2f})'


lines = [r'\begin{tabular}{@{}lccccc@{}}', r'\toprule',
         r'Feature & \multicolumn{3}{c}{OR per SD (95\% CI)} & \multicolumn{2}{c}{Interaction $p$ (Holm)} \\',
         r'\cmidrule(lr){2-4}\cmidrule(l){5-6}',
         r' & Jamalpur 2024 & Dhaka 2025 & Dhaka 2023 & 2 cohorts & 3 cohorts \\', r'\midrule']
for f in ['Age', 'Male', 'PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut']:
    a = R['JD']['per_feature'][f]
    b = R['all3']['per_feature'].get(f)
    src = b if b else a          # ORs from the three-cohort model where the feature is shared (same standardisation)
    o = src['OR_by_cohort']
    orR = fo(o['Dhaka 2023']) if b else '--'
    lines.append(f"{LABEL[f]} & {fo(o['Jamalpur 2024'])} & {fo(o['Dhaka 2025'])} & {orR} & {fp(a['p_holm'])} & {fp(b['p_holm']) if b else '--'} \\\\")
g1, g3 = R['JD']['global'], R['all3']['global']
lines += [r'\midrule',
          f"All features (global LRT) & & & & {fp(g1['p'])} & {fp(g3['p'])} \\\\",
          f" & & & & ($\\chi^2$ = {g1["LR"]:.0f}, df {g1["df"]}) & ($\\chi^2$ = {g3["LR"]:.0f}, df {g3["df"]}) \\\\",
          r'\bottomrule', r'\end{tabular}']
open(os.path.join(out, 'tab_interaction.tex'), 'w').write('\n'.join(lines) + '\n')

for k in R:
    print(k, 'n', R[k]['n_used'], '/', R[k]['n_total'], R[k]['n_by_cohort'], 'global', R[k]['global'],
          'AIC main/inter', round(R[k]['aic_main'], 1), round(R[k]['aic_interaction'], 1))
    for f, v in R[k]['per_feature'].items():
        print(f'  {f:6s} LR {v["LR"]:7.1f} p_holm {v["p_holm"]:.2e}  ',
              {c: [round(x, 2) for x in o] for c, o in v['OR_by_cohort'].items()})
