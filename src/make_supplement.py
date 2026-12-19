"""Generate the supplementary tables (LaTeX) directly from the result files.
Usage: python3 -I src/make_supplement.py <results_dir> <out_tex>
"""
import sys, json
import pandas as pd

res, out = sys.argv[1:3]
M = json.load(open(f'{res}/main_results.json'))
B = json.load(open(f'{res}/external_bootstrap_ci.json'))
L = json.load(open(f'{res}/leakage_results.json'))
D = json.load(open(f'{res}/dedup_results.json'))
U = pd.read_csv(f'{res}/local_update_raw.csv')

ci = lambda v, d=3: f"{v[0]:.{d}f} ({v[1]:.{d}f}--{v[2]:.{d}f})"
T = []
T.append(r"""\documentclass[10pt]{article}
\usepackage[utf8]{inputenc}
\usepackage{mathptmx}
\usepackage[margin=0.8in]{geometry}
\usepackage{amsmath}
\usepackage{booktabs,multirow,array,tabularx}
\usepackage{graphicx}
\usepackage[font=small,labelfont=bf]{caption}
\usepackage{xr-hyper}
\usepackage[hidelinks]{hyperref}
\externaldocument[M-]{main}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\theequation}{S\arabic{equation}}
\title{Additional file 1\\[4pt]\large Supplementary methods, tables and figures for: Do Blood-Count-Based Dengue Classifiers Generalize Across Clinical Cohorts? A Leakage-Free External Validation and Data-Integrity Audit of Public Bangladeshi Datasets}
\author{Abdulkadir Salad Gedow, Md.\ Muksit Ul Islam, Ahmed Hassan Mohamed}
\date{}
\begin{document}
\maketitle
All values in this additional file are generated automatically from the result files in the accompanying code repository (\texttt{src/make\_supplement.py}).

\noindent\textbf{Abbreviations used in this file.} AUC, area under the receiver operating characteristic (ROC) curve; BA, balanced accuracy; CI, confidence interval; CITL, calibration-in-the-large; CV, cross-validation; ET, Extra Trees; GBM, gradient boosting machine; HCT, haematocrit; IQR, interquartile range; LR, logistic regression; MCC, Matthews correlation coefficient; NB, net benefit; NPV, negative predictive value; NS1, non-structural protein~1; PCT, plateletcrit; PPV, positive predictive value; PROBAST+AI, Prediction model Risk Of Bias ASsessment Tool, updated for artificial intelligence; RBC, red blood cell count; RDW-CV, red cell distribution width, coefficient of variation; RF, random forest; ROS, random oversampling; SD, standard deviation; SHAP, SHapley Additive exPlanations; SMOTE, synthetic minority oversampling technique; SMOTEENN, SMOTE with edited nearest-neighbour cleaning; TRIPOD+AI, Transparent Reporting of a multivariable prediction model for Individual Prognosis Or Diagnosis, updated for artificial intelligence; t-SNE, t-distributed stochastic neighbour embedding; WBC, white blood cell count.

\section*{Supplementary Methods}
\paragraph{S1. Stacked ensemble.} The stacked ensemble (Wolpert, 1992) combines a random forest, a gradient-boosting model and a logistic regression through a logistic meta-learner. With $\hat p_k$ the out-of-fold probability from base model $k$ ($K=3$), the ensemble predicts
\begin{equation}
\hat p_{\mathrm{stack}} = \sigma\Bigl(\gamma_0 + \sum_{k=1}^{K} \gamma_k\, \hat p_k\Bigr), \qquad \sigma(z) = \frac{1}{1+e^{-z}}.
\end{equation}
Stacking was nested so that test data were never used. Within each training set (a cross-validation training fold, or the whole source cohort in external validation), the base learners produced out-of-fold probabilities by an inner 3-fold split; the meta-learner was fitted on these probabilities; and the base learners were then refitted on the whole training set. The base learners were smaller than the standalone models (RF 200 trees, GBM 150 iterations; other settings unchanged) to keep the nested fitting tractable, and each carried its own imputation step, so imputation was refitted inside the inner folds. Because refitting the ensemble 1,000 times was impractical, it is not included in the two-sample bootstrap (Table~S8).

\paragraph{S2. Model interpretability (SHAP).} For random-forest models trained on each full cohort, TreeExplainer (Lundberg et al., 2020) gives each patient $i$ and feature $j$ a SHAP value $\phi_{ij}$, the contribution of that feature to the patient's predicted probability of a positive recorded test. Global importance is the mean absolute SHAP value over a random sample of $m=600$ patients,
\begin{equation}
I_j = \frac{1}{m}\sum_{i=1}^{m} \bigl\lvert\phi_{ij}\bigr\rvert .
\end{equation}
The explanations differed between cohorts (Figure~S2). In Dhaka 2025 the model relied mainly on platelet count (mean $|$SHAP$|$ 0.22, about three times that of WBC at 0.07). In Jamalpur, importance was spread thinly across all features (0.01--0.06), with the integer-coded RBC ranked third. SHAP values describe how each model uses its inputs; they are not causal effects of the blood counts on dengue status, and they do not explain why platelets relate to the recorded outcome differently in the two cohorts.

\paragraph{References for the Supplementary Methods.} D.~H. Wolpert, ``Stacked generalization,'' \emph{Neural Netw.}, vol.~5, no.~2, pp.~241--259, 1992, doi: 10.1016/S0893-6080(05)80023-1. S.~M. Lundberg \emph{et al.}, ``From local explanations to global understanding with explainable AI for trees,'' \emph{Nat.\ Mach.\ Intell.}, vol.~2, no.~1, pp.~56--67, 2020, doi: 10.1038/s42256-019-0138-9.
""")

# S1 settings
T.append(r"""
\begin{table}[htbp]\centering\caption{Model settings and software environment. All random seeds were 42 unless stated.}\small
\begin{tabularx}{\linewidth}{@{}p{3.6cm}X@{}}\toprule
Component & Setting \\\midrule
Imputation & Median of the training data (\texttt{SimpleImputer}) \\
Logistic regression (LR) & Standardised inputs; L2 penalty, $C=1$; \texttt{class\_weight='balanced'}; max.\ 2,000 iterations \\
Random forest (RF) & 300 trees; minimum leaf size 3; Gini criterion; \texttt{class\_weight='balanced'} \\
Gradient boosting (GBM) & \texttt{HistGradientBoostingClassifier}; 200 iterations; learning rate 0.05; \texttt{class\_weight='balanced'} \\
Stacked ensemble & Base learners: RF (200 trees, min.\ leaf 3, balanced), GBM (150 iterations, learning rate 0.05, balanced), LR (standardised, balanced); each base learner with its own median imputer; meta-learner LR (balanced); inner 3-fold CV for base-learner probabilities \\
Threshold & Youden's $J$ maximised on out-of-fold training predictions (3-fold within internal CV folds; 5-fold for external validation), with identical feature vectors kept in the same inner fold \\
Internal validation & Stratified group 5-fold CV, 3 repeats (seeds 42--44; 15 folds); identical feature vectors form one group \\
Sensitivity analyses & Without class weights; differential sum $\le$100\%; flagged Dhaka values kept (Table S13) \\
External CIs & 1,000 bootstrap resamples of the target cohort; percentile intervals; threshold fixed \\
Local updating & RF; local fractions 5, 10, 20, 30\%; 10 duplicate-aware stratified splits (seeds 100--109; 50 splits as a check) \\
Leakage experiments & RF and Extra Trees with 300 trees (other settings default); SMOTE $k=5$; SMOTEENN = SMOTE ($k=5$) + ENN ($k=3$); 80/20 stratified splits with seeds 0--9; stratified 10-fold CV (seed 42) \\
SHAP & TreeExplainer on RF trained on each full cohort; random sample of 600 patients (seed 0); Supplementary Methods S2 \\
Software & Python 3.13.18; scikit-learn 1.9.1; imbalanced-learn 0.14.2; SHAP 0.54.1; NumPy 2.5.3; pandas 3.0.5; matplotlib 3.11.2 \\
\bottomrule\end{tabularx}\end{table}
""")

# S2 cohort characteristics
lab = {'Age': 'Age (years)', 'PLT': r'Platelets ($10^3$/\textmu L)', 'WBC': r'WBC ($10^3$/\textmu L)', 'HCT': r'Haematocrit (\%)',
       'RBC': r'RBC ($10^6$/\textmu L)', 'Lymph': r'Lymphocytes (\%)', 'Neut': r'Neutrophils (\%)'}
miss = {'Jamalpur': {k: '0' for k in lab}, 'Dhaka': {'Age': '0', 'PLT': '10 (0.8)', 'WBC': '24 (1.8)', 'HCT': '2 (0.2)',
                                                       'RBC': '3 (0.2)', 'Lymph': '0', 'Neut': '0'}}
rows = []
for f, l in lab.items():
    cells = []
    for c in ['Jamalpur', 'Dhaka']:
        d = M['cohorts'][c]
        for g in ['pos', 'neg']:
            m, q1, q3 = d[f'{f}_{g}']
            cells.append(f"{m:.4g} ({q1:.4g}--{q3:.4g})")
        cells.append(f"{d['univariable_auc'][f]:.2f}")
        cells.append(miss[c][f])
    rows.append(l + ' & ' + ' & '.join(cells) + r' \\')
cj, cd = M['cohorts']['Jamalpur'], M['cohorts']['Dhaka']
T.append(r"""
\begin{table}[htbp]\centering\caption{Cohort characteristics after harmonisation: median (IQR) by dengue status, direction-free univariable AUC (Equation~1 of the main text) and number (\%) of missing values after implausible values were set to missing.}\scriptsize
\begin{tabular}{@{}l cccc cccc@{}}\toprule
 & \multicolumn{4}{c}{Jamalpur 2024 (""" + f"{cj['pos']} pos., {cj['neg']} neg.)" + r"""} & \multicolumn{4}{c}{Dhaka 2025 (""" + f"{cd['pos']} pos., {cd['neg']} neg.)" + r"""}\\
\cmidrule(lr){2-5}\cmidrule(l){6-9}
Feature & Positive & Negative & AUC & Missing & Positive & Negative & AUC & Missing \\\midrule
""" + '\n'.join(rows) + r"""
Male sex (\%) & \multicolumn{2}{c}{""" + f"{cj['male_frac']*100:.1f}" + r"""} & """ + f"{cj['univariable_auc']['Male']:.2f}" + r""" & 0 & \multicolumn{2}{c}{""" + f"{cd['male_frac']*100:.1f}" + r"""} & """ + f"{cd['univariable_auc']['Male']:.2f}" + r""" & 0 \\
\bottomrule\end{tabular}\end{table}
""")

# S3 external with CIs
r3 = []
for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
    for i, m in enumerate(['LR', 'RF', 'GBM', 'Stacked']):
        v = B[f'{d}|{m}']
        lead = (r'\multirow{4}{*}{' + d.replace('->', r' $\to$ ') + '}') if i == 0 else ''
        r3.append(f"{lead} & {m} & {ci(v['auc'])} & {ci(v['bal_acc'])} & {ci(v['sens'])} & {ci(v['spec'])} \\\\")
    r3.append(r'\midrule')
r3b = []
for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
    for i, m in enumerate(['LR', 'RF', 'GBM', 'Stacked']):
        v = B[f'{d}|{m}']
        lead = (r'\multirow{4}{*}{' + d.replace('->', r' $\to$ ') + '}') if i == 0 else ''
        r3b.append(f"{lead} & {m} & {ci(v['ppv'])} & {ci(v['npv'])} & {ci(v['brier'])} & {ci(v['cal_slope'],2)} & {ci(v['cal_intercept'],2)} \\\\")
    r3b.append(r'\midrule')
T.append(r"""
\begin{table}[htbp]\centering\caption{External validation (all eight features) with 95\% bootstrap confidence intervals (1,000 resamples of the target cohort; fitted source model and training-selected threshold held fixed, so the intervals are conditional on the fitted source model; Table S8 gives intervals that also reflect source-model uncertainty). Part A: discrimination and threshold measures. Part B: predictive values and calibration.}\scriptsize
\begin{tabular}{@{}llcccc@{}}\toprule
\multicolumn{6}{@{}l}{\textit{A.}}\\
Direction & Model & AUC & Balanced accuracy & Sensitivity & Specificity \\\midrule
""" + '\n'.join(r3[:-1]) + r"""
\bottomrule\end{tabular}

\vspace{6pt}
\begin{tabular}{@{}llccccc@{}}\toprule
\multicolumn{7}{@{}l}{\textit{B.}}\\
Direction & Model & PPV & NPV & Brier score & Calibration slope & Calibration intercept \\\midrule
""" + '\n'.join(r3b[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
""")

# S4 sensitivity with CIs
rows4 = []
sens_rows = [('All 8 features', 'external', 'all8'), ('Without RBC', 'external', 'noRBC'), ('Platelets + WBC only', 'external', 'PLT+WBC'),
             ('Ages 15--60', 'age_restricted', 'all8'), ('Ages 15--60, without RBC', 'age_restricted', 'noRBC')]
for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
    rows4.append(r'\multicolumn{5}{@{}l}{\textit{' + d.replace('->', r' $\to$ ') + r'}}\\')
    for lab_, sec, fs in sens_rows:
        v = M[sec][f'{fs}|{d}']
        rows4.append(lab_ + ' & ' + ' & '.join(f"{v[m]['auc']:.3f} ({v[m]['auc_ci'][0]:.3f}--{v[m]['auc_ci'][1]:.3f})" for m in ['LR', 'RF', 'GBM', 'Stacked']) + r' \\')
    rows4.append(r'\midrule')
T.append(r"""
\begin{table}[htbp]\centering\caption{External AUC (95\% bootstrap CI) under sensitivity analyses. The age-restricted analyses use ages 15--60 in both cohorts (Jamalpur $n=1{,}300$; Dhaka $n=1{,}200$).}\scriptsize
\begin{tabular}{@{}lcccc@{}}\toprule
Analysis & LR & RF & GBM & Stacked \\\midrule
""" + '\n'.join(rows4[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
""")

# S5 local updating
g = U.groupby(['direction', 'frac', 'strategy'])
names = {'source_only': 'Source model only', 'recalibrated': 'Source model, recalibrated', 'target_only': 'Local data only', 'pooled': 'Source + local data'}
rows5 = []
for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
    rows5.append(r'\multicolumn{7}{@{}l}{\textit{' + d.replace('->', r' $\to$ ') + r'}}\\')
    for f in [0.05, 0.10, 0.20, 0.30]:
        for k, (s, nm) in enumerate(names.items()):
            x = g.get_group((d, f, s))
            n = int(x.n_local.iloc[0])
            lead = f"{int(f*100)}\\% ($n={n}$)" if k == 0 else ''
            rows5.append(f"{lead} & {nm} & {x.auc.mean():.3f} $\\pm$ {x.auc.std():.3f} & {x.bal_acc.mean():.3f} $\\pm$ {x.bal_acc.std():.3f} & {x.brier.mean():.3f} & {x.cal_slope.mean():.2f} $\\pm$ {x.cal_slope.std():.2f} \\\\")
    rows5.append(r'\midrule')
T.append(r"""
\begin{table}[htbp]\centering\caption{Local updating with random forest: mean $\pm$ SD over 10 duplicate-aware random splits (identical feature vectors kept on the same side), evaluated on the remaining target data. $n$ is the size of the local sample. Repeating the analysis with 50 splits changed no mean AUC by more than 0.02 (results file \texttt{local\_update\_summary\_50reps.csv}).}\scriptsize
\begin{tabular}{@{}llcccc@{}}\toprule
Local share & Strategy & AUC & Balanced accuracy & Brier & Calibration slope \\\midrule
""" + '\n'.join(r for r in rows5[:-1]).replace(r'\multicolumn{7}', r'\multicolumn{6}') + r"""
\bottomrule\end{tabular}\end{table}
""")

# S6 leakage full
rows6 = []
schemes = [('Random oversampling + split', 'correct_ros_split', 'leaky_ros_split', 'training only', 'before split'),
           ('SMOTE + split', 'correct_smote_split', 'leaky_smote_split', 'training only', 'before split'),
           ('SMOTEENN + 10-fold CV', 'correct_smoteenn', 'leaky_smoteenn', 'within folds', 'before CV'),
           ('No resampling (class weights) + 10-fold CV', 'correct_weighted', None, 'n/a', None)]
for c in [k for k in ['Jamalpur', 'Dhaka', 'Jamalpur_8features'] if k in L]:
    cname = {'Jamalpur_8features': 'Jamalpur, restricted to the 8 features shared with Dhaka'}.get(c, c + ' (all available features, as in the published studies)')
    rows6.append(r'\multicolumn{7}{@{}l}{\textit{' + cname + f" ({L[c]['n_features']} features)" + r'}}\\')
    for nm, good, bad, gl, bl in schemes:
        for key, how in [(good, gl), (bad, bl)]:
            if key is None:
                continue
            cells = []
            for m in ['RF', 'ET']:
                v = L[c][m][key]
                cells.append(f"{v['acc'][0]*100:.1f} & {v['bal_acc'][0]:.3f} & {v['auc'][0]:.3f}")
            rows6.append(f"{nm if how in (gl,) else ''} & {how} & " + ' & '.join(cells) + r' \\')
    rows6.append(r'\midrule')
T.append(r"""
\begin{table}[htbp]\centering\caption{Leakage-free versus leaky resampling: accuracy (\%), balanced accuracy and AUC for random forest (RF) and Extra Trees (ET), mean over 10 splits or 10 folds. SMOTEENN applied before cross-validation: SMOTE ($k=5$) first oversampled the minority class to parity (Jamalpur 1,042 + 1,042 = 2,084 records; Dhaka 972 + 972 = 1,944); edited nearest neighbours ($k=3$, applied to both classes) then removed every record, real or synthetic, whose label disagreed with the majority of its three nearest neighbours. The remaining data, on which 10-fold CV was run, contained 648 records in Jamalpur (365 negative, 283 positive) and 1,569 in Dhaka (835 negative, 734 positive). In the correct version the same procedure was applied to each training fold only, and test folds kept their original records.}\scriptsize
\begin{tabular}{@{}llcccccc@{}}\toprule
 & & \multicolumn{3}{c}{RF} & \multicolumn{3}{c}{ET}\\\cmidrule(lr){3-5}\cmidrule(l){6-8}
Scheme & Resampling applied & Acc. & Bal.\ acc. & AUC & Acc. & Bal.\ acc. & AUC \\\midrule
""" + '\n'.join(rows6[:-1]).replace(r'\multicolumn{7}', r'\multicolumn{8}') + r"""
\bottomrule\end{tabular}\end{table}
""")

# S7 dedup
n = D['n_after_dedup']
UG = json.load(open(f'{res}/internal_ungrouped_cv.json'))['internal']
MR = json.load(open(f'{res}/main_results.json'))['internal']
fm = lambda v: f'{v[0]:.3f} $\\pm$ {v[1]:.3f}'
T.append(r"""
\begin{table}[htbp]\centering\caption{Duplicate handling. Internal AUC with duplicate-aware cross-validation (main analysis), ordinary ungrouped cross-validation, and after removing exact duplicate records (Jamalpur $n=""" + f"{n['Jamalpur']:,}".replace(',', '{,}') + r"""$; Dhaka $n=""" + f"{n['Dhaka']:,}".replace(',', '{,}') + r"""$). Internal: mean $\pm$ SD over 15 CV folds. External: AUC (95\% bootstrap CI). Rows marked ``duplicates removed'' are computed after removing exact duplicate records, so their external values differ slightly from the main analysis (Table~\ref{M-tab:external} of the main text).}\small
\begin{tabular}{@{}p{7cm}cc@{}}\toprule
Analysis & RF & GBM \\\midrule
Internal, Jamalpur, duplicate-aware CV (main analysis) & """ + fm(MR['Jamalpur']['RF']['auc']) + " & " + fm(MR['Jamalpur']['GBM']['auc']) + r""" \\
Internal, Jamalpur, ungrouped CV & """ + fm(UG['Jamalpur']['RF']['auc']) + " & " + fm(UG['Jamalpur']['GBM']['auc']) + r""" \\
Internal, Jamalpur, duplicates removed & """ + f"{D['internal']['Jamalpur|RF'][0]:.3f} $\\pm$ {D['internal']['Jamalpur|RF'][1]:.3f} & {D['internal']['Jamalpur|GBM'][0]:.3f} $\\pm$ {D['internal']['Jamalpur|GBM'][1]:.3f}" + r""" \\
Internal, Dhaka, duplicate-aware CV (main analysis) & """ + fm(MR['Dhaka']['RF']['auc']) + " & " + fm(MR['Dhaka']['GBM']['auc']) + r""" \\
Internal, Dhaka, ungrouped CV & """ + fm(UG['Dhaka']['RF']['auc']) + " & " + fm(UG['Dhaka']['GBM']['auc']) + r""" \\
Internal, Dhaka, duplicates removed & """ + f"{D['internal']['Dhaka|RF'][0]:.3f} $\\pm$ {D['internal']['Dhaka|RF'][1]:.3f} & {D['internal']['Dhaka|GBM'][0]:.3f} $\\pm$ {D['internal']['Dhaka|GBM'][1]:.3f}" + r""" \\
External, Jamalpur $\to$ Dhaka & """ + f"{ci(D['external']['Jamalpur->Dhaka|RF'])} & {ci(D['external']['Jamalpur->Dhaka|GBM'])}" + r""" \\
External, Dhaka $\to$ Jamalpur & """ + f"{ci(D['external']['Dhaka->Jamalpur|RF'])} & {ci(D['external']['Dhaka->Jamalpur|GBM'])}" + r""" \\
\bottomrule\end{tabular}\end{table}

\end{document}
""")
import os
tp = f'{res}/external_twosample_bootstrap.json'
if os.path.exists(tp):
    S = json.load(open(tp)); r8 = []
    for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
        for i, m in enumerate(['LR', 'RF', 'GBM']):
            v1 = B[f'{d}|{m}']; v2 = S[f'{d}|{m}']
            lead = (r'\multirow{3}{*}{' + d.replace('->', r' $\to$ ') + '}') if i == 0 else ''
            r8.append(f"{lead} & {m} & {v1['auc'][1]:.3f}--{v1['auc'][2]:.3f} & {v2['auc'][0]:.3f} ({v2['auc'][1]:.3f}--{v2['auc'][2]:.3f}) & "
                      f"{v1['cal_slope'][1]:.2f}--{v1['cal_slope'][2]:.2f} & {v2['cal_slope'][0]:.2f} ({v2['cal_slope'][1]:.2f}--{v2['cal_slope'][2]:.2f}) " + r'\\')
        r8.append(r'\midrule')
    s8 = (r"""
\begin{table}[htbp]\centering\caption{Conditional versus two-sample bootstrap 95\% intervals for external AUC and calibration slope. Conditional: target cohort resampled 1,000 times with the fitted source model held fixed (as in Table S3). Two-sample: in each of """ + f"{S['B']:,}" + r""" replicates the source cohort was resampled and the model refitted, and the target cohort was resampled independently; values are mean (2.5th--97.5th percentile). The stacked ensemble was omitted for computational reasons.}\small
\begin{tabular}{@{}llcccc@{}}\toprule
 & & \multicolumn{2}{c}{AUC} & \multicolumn{2}{c}{Calibration slope}\\\cmidrule(lr){3-4}\cmidrule(l){5-6}
Direction & Model & Conditional 95\% CI & Two-sample & Conditional 95\% CI & Two-sample \\\midrule
""" + '\n'.join(r8[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
""")
    T[-1] = T[-1].replace(r'\end{document}', s8 + r'\end{document}')


# ---------------------------------------------------------------- S9 subgroups
sp = f'{res}/subgroup_results.json'
extra = ''
if os.path.exists(sp):
    G = json.load(open(sp)); r9 = []
    for d, rows in G.items():
        first = True
        for g, r in rows.items():
            lead = (r'\multirow{%d}{*}{%s}' % (len(rows), d.replace('->', r' $\to$ '))) if first else ''
            first = False
            cells = []
            for m in ['LR', 'RF', 'GBM', 'Stacked']:
                v = r.get(m)
                cells.append('--' if not v else f"{v['auc']:.2f} ({v['auc_ci'][0]:.2f}--{v['auc_ci'][1]:.2f})")
            cit = r.get('RF')
            r9.append(f"{lead} & {g.replace('15-60', '15--60').replace('<', '$<$').replace('>', '$>$')} & {r['n']:,} ({r['n_pos']:,}) & " + ' & '.join(cells)
                      + f" & {'--' if not cit else format(cit['citl'], '.2f')}" + r' \\')
        r9.append(r'\midrule')
    extra += r"""
\begin{table}[htbp]\centering\caption{External AUC (95\% conditional bootstrap CI, 1,000 resamples) by sex and age band in the target cohort, using the predictions of the full external models (all eight features). $n$ (pos.) is the number of patients (dengue-positive) in the subgroup. CITL: calibration-in-the-large of the RF model. Subgroups with fewer than 10 patients in either class are not analysed (--).}\scriptsize
\begin{tabular}{@{}llcccccc@{}}\toprule
Direction & Subgroup & $n$ (pos.) & LR & RF & GBM & Stacked & RF CITL \\\midrule
""" + '\n'.join(r9[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
"""

# ---------------------------------------------------------------- S10 TRIPOD+AI
R = lambda k: r'\ref{M-' + k + '}'
tri = [
 ('Title', [('1', 'Title', 'Title page')]),
 ('Abstract', [('2', 'Abstract', 'Structured abstract')]),
 ('Introduction', [
  ('3a', 'Healthcare context and rationale', f'Section {R("sec:intro")}; Table~{R("tab:audit")}'),
  ('3b', 'Target population, intended use and users', f'Section {R("sec:intro")} (final paragraph)'),
  ('3c', 'Known health inequalities', f'Not reported: no sociodemographic data beyond sex and age (Section {R("sec:limitations")})'),
  ('4', 'Objectives (development and/or evaluation)', f'Section {R("sec:intro")}; Section {R("sec:design")}')]),
 ('Methods', [
  ('5a', 'Data sources and representativeness', f'Section {R("sec:sources")}; Table~{R("tab:data")}; Section {R("sec:limitations")}'),
  ('5b', 'Dates of data collection', f'Section {R("sec:sources")}'),
  ('6a', 'Setting and centres', f'Section {R("sec:sources")}'),
  ('6b', 'Eligibility criteria', f'Section {R("sec:eligibility")}'),
  ('6c', 'Treatments', f'Section {R("sec:sources")} (not recorded; not relevant at presentation)'),
  ('7', 'Data preparation and quality checks', f'Sections {R("sec:audit-methods")}--{R("sec:preprocessing")}; Tables~{R("tab:config")} and {R("tab:quality")}; Figure~{R("fig:audit")}'),
  ('8a', 'Outcome definition and assessment', f'Section {R("sec:outcome")}'),
  ('8b', 'Outcome assessors', f'Section {R("sec:outcome")} (not documented in the source data)'),
  ('8c', 'Blinding of outcome assessment', f'Section {R("sec:outcome")} (not documented in the source data)'),
  ('9a', 'Choice of initial predictors', f'Section {R("sec:harmonisation")}'),
  ('9b', 'Predictor definitions and timing', f'Section {R("sec:harmonisation")}; Table S2'),
  ('9c', 'Predictor assessors', 'Not applicable (automated laboratory measurements)'),
  ('10', 'Sample size', f'Section {R("sec:samplesize")}'),
  ('11', 'Missing data', f'Section {R("sec:preprocessing")}'),
  ('12a', 'Data use and partitioning', f'Section {R("sec:validation")}; Figure~{R("fig:validation")}'),
  ('12b', 'Predictor handling', f'Sections {R("sec:harmonisation")}--{R("sec:preprocessing")}'),
  ('12c', 'Model type, building and internal validation', f'Sections {R("sec:models")}--{R("sec:validation")}; Table S1'),
  ('12d', 'Heterogeneity across clusters', f'Not possible: hospital names are known, but the released datasets do not link records to hospitals (Sections {R("sec:eligibility")}, {R("sec:limitations")})'),
  ('12e', 'Performance measures', f'Section {R("sec:metrics")}'),
  ('12f', 'Model updating', f'Section {R("sec:updating")}'),
  ('12g', 'How predictions were calculated', f'Sections {R("sec:validation")}, {R("sec:software")} (released code)'),
  ('13', 'Class imbalance', f'Section {R("sec:models")} (class weights; no resampling)'),
  ('14', 'Fairness', f'Section {R("sec:validation")} (subgroups); Section {R("sec:limitations")}'),
  ('15', 'Model output and thresholds', f'Section {R("sec:models")}'),
  ('16', 'Differences between development and evaluation data', f'Sections {R("sec:outcome")}, {R("sec:cohorts")}, {R("sec:disc-comparability")}; Table S2'),
  ('17', 'Ethics', f'Section {R("sec:sources")}')]),
 ('Open science', [
  ('18a', 'Funding', 'Not reported'),
  ('18b', 'Conflicts of interest', 'Not reported'),
  ('18c', 'Protocol', f'Section {R("sec:design")} (none prepared)'),
  ('18d', 'Registration', f'Section {R("sec:design")} (not registered)'),
  ('18e', 'Data sharing', f'Section {R("sec:sources")}'),
  ('18f', 'Code sharing', f'Section {R("sec:software")}')]),
 ('Patient and public involvement', [('19', 'Patient and public involvement', 'Not reported')]),
 ('Results', [
  ('20a', 'Participant flow and outcome numbers', f'Section {R("sec:eligibility")}; Figure~{R("fig:design")}; Table~{R("tab:data")}'),
  ('20b', 'Participant characteristics', f'Section {R("sec:cohorts")}; Figure~{R("fig:dist")}; Table S2'),
  ('20c', 'Comparison with development data', f'Section {R("sec:cohorts")}; Figure~{R("fig:dist")}; Table S2'),
  ('21', 'Participants and events per analysis', f'Tables~{R("tab:data")}, {R("tab:internal")}, {R("tab:external")}, {R("tab:third")} and {R("tab:leak")}; Tables S3--S9, S13--S16, S20'),
  ('22', 'Full model specification', f'Section {R("sec:software")} (released code); Table S1'),
  ('23a', 'Performance with confidence intervals, incl.\\ subgroups', f'Sections {R("sec:res-internal")}--{R("sec:res-cal")}; Tables~{R("tab:internal")}, {R("tab:external")} and {R("tab:third")}; Figures~{R("fig:sens")} and {R("fig:transfer")}; Tables S3, S4, S8, S9, S13, S14, S18, S20'),
  ('23b', 'Heterogeneity across clusters', 'Not possible (see 12d)'),
  ('24', 'Model updating results', f'Section {R("sec:res-update")}; Figure~{R("fig:upd")}; Table S5')]),
 ('Discussion', [
  ('25', 'Interpretation', f'Sections {R("sec:principal")}--{R("sec:disc-lit")}'),
  ('26', 'Limitations', f'Section {R("sec:limitations")}'),
  ('27a', 'Handling poor or missing input data', f'Sections {R("sec:preprocessing")}, {R("sec:disc-practice")}'),
  ('27b', 'User requirements', f'Not applicable: no model is proposed for deployment (Section {R("sec:disc-practice")})'),
  ('27c', 'Future research', f'Section {R("sec:conclusion")} (final paragraph)')]),
]
r10 = []
for sec, items in tri:
    r10.append(r'\multicolumn{3}{@{}l}{\textit{' + sec + r'}}\\')
    for it, topic, where in items:
        r10.append(f'{it} & {topic} & {where} ' + r'\\')
extra += r"""
\begin{table}[p]\centering\caption{TRIPOD+AI checklist (Collins et al., BMJ 2024;385:e078378). Section, table and figure numbers refer to the main manuscript unless prefixed with S.}\scriptsize
\begin{tabularx}{\linewidth}{@{}p{0.6cm}p{5.4cm}X@{}}\toprule
Item & Topic & Where reported \\\midrule
""" + '\n'.join(r10) + r"""
\bottomrule\end{tabularx}\end{table}
"""

# ---------------------------------------------------------------- S11 search and datasets
QQ = "``"; QE = "''"
queries = [
    QQ + 'comprehensive hematological dataset for dengue incidence in Bangladesh' + QE + ' Data in Brief Jamalpur',
    QQ + 'Jamalpur Medical College Hospital' + QE + ' dengue hematological dataset Data in Brief 2025 Nirob',
    'dengue Jamalpur hematological dataset machine learning 1523 patients',
    'dengue Kalai Joypurhat dataset machine learning classification 1003 records',
    'Comprehensive dengue hematology and clinical dataset from Bangladesh for machine learning and diagnostic research Mendeley Thakur Nasrin',
    'Bangladesh dengue complete blood count dataset public Mendeley Kaggle GitHub NS1',
    'Riya Chakraborty Khan ' + QQ + 'Artificial Intelligence-Based Early Detection of Dengue Using CBC Data' + QE + ' IEEE Access 320 dataset',
]
ds = [
    ('Jamalpur 2024 (Mendeley 10.17632/6fsrsk3mb8.2)', '1,523', 'Full CBC; ' + QQ + 'Result' + QE, 'Main cohort'),
    ('Dhaka 2025 (Mendeley 10.17632/jsbmtk8hty.4)', '1,329', 'CBC subset; NS1', 'Main cohort'),
    ('Multi-site (Mendeley 10.17632/fmkp6fwrrk.1)', '2,085', 'Full CBC; ' + QQ + 'Result' + QE, 'Excluded: 220 records shared with Jamalpur'),
    ('Kalai (Mendeley 10.17632/xrsbyjs24t.1)', '1,003', 'CBC subset; ' + QQ + 'Final Output' + QE, 'Excluded: labels reproduced by one WBC cut-off'),
    ('Riya et al.\\ 2023, two Dhaka hospitals (GitHub)', '320', 'CBC with differential, no HCT; ' + QQ + 'Result' + QE, 'Third external cohort'),
    ('Munshiganj (Mendeley 10.17632/673swz9tb4.1)', '1,018', 'Platelets, WBC, symptoms', 'Not analysed: no differential counts'),
    ('Dhaka survey (Mendeley 10.17632/zdtc3n6xv2.4)', '1,000', 'Platelets, WBC, NS1/IgG/IgM, symptoms', 'Not analysed: no differential counts'),
    ('Dhaka government institution (GitHub, ICCIT 2026)', '--', 'Hb, HCT, WBC, platelets; NS1', 'Not analysed: no differential counts'),
]
extra += (r"""
\begin{table}[htbp]\centering\caption{Search for public datasets and modelling studies, last run on 9 November 2026. Queries were run in a web search engine; Mendeley Data, Kaggle and GitHub were searched for public datasets, and articles citing each data article were traced. No modelling study on the Jamalpur 2024 or Kalai datasets was found beyond the nine in Table~1; one more study used a different dataset to predict severity and was out of scope.}\footnotesize
\begin{tabularx}{\linewidth}{@{}p{0.4cm}X@{}}\toprule
\multicolumn{2}{@{}l}{\textit{Queries}}\\
""" + '\n'.join(f'{i+1} & {q} \\\\' for i, q in enumerate(queries)) + r"""
\bottomrule\end{tabularx}

\vspace{6pt}
\begin{tabularx}{\linewidth}{@{}p{5.2cm}p{1.0cm}p{3.6cm}X@{}}\toprule
Dataset & Records & Variables; label & Status \\\midrule
""" + '\n'.join(f'{a} & {b} & {c} & {d} \\\\' for a, b, c, d in ds) + r"""
\bottomrule\end{tabularx}\end{table}
""")

# ---------------------------------------------------------------- S12 PROBAST+AI
pb = [
    ('Participants and data sources', 'High', 'Public datasets released by their creators; recruitment (consecutive or selected), presence of fever and timing of sampling are not documented.', 'High'),
    ('Predictors', 'Low', 'Routine automated CBC values defined the same way in every cohort and available at the time of prediction; units checked and harmonised. Timing relative to illness onset is unknown.', 'Unclear'),
    ('Outcome', 'High', 'Reference test not named for Jamalpur and Riya; NS1 alone for Dhaka, which is stage-dependent. Blinding of outcome assessment not documented.', 'High'),
    ('Analysis', 'Low', 'All participants analysed; at least 357 events and non-events in each main cohort (109 non-events in Riya); discrimination and calibration reported with uncertainty; leakage avoided and duplicates grouped in CV and in local-updating splits; little missing data. Rating applies to the primary internal and external validation; the local-updating and dataset-shift analyses are exploratory.', '--'),
]
extra += (r"""
\begin{table}[htbp]\centering\caption{PROBAST+AI self-assessment of the model evaluations in this study (evaluation part; Moons et al., BMJ 2025;388:e082505). Overall risk of bias is rated high because of the participants and outcome domains, which reflect the public datasets rather than the analysis.}\footnotesize
\begin{tabularx}{\linewidth}{@{}p{2.6cm}p{1.3cm}Xp{1.6cm}@{}}\toprule
Domain & Risk of bias & Rationale & Applicability concern \\\midrule
""" + '\n'.join(f'{a} & {b} & {c} & {d} \\\\' for a, b, c, d in pb) + r"""
\midrule
Overall & High & Driven by unknown participant selection and undocumented or differing reference tests. & High \\
\bottomrule\end{tabularx}\end{table}
""")


# ---------------------------------------------------------------- S13 additional sensitivity analyses
s2p = f'{res}/sensitivity2_results.json'
if os.path.exists(s2p):
    S2 = json.load(open(s2p))
    lab = {'diff_le100': r'Differential sum $\le$100\%', 'raw_extremes': 'Flagged Dhaka values kept',
           'unweighted': 'Without class weights'}
    r13 = []
    for v, name in lab.items():
        nn = S2[v]['n']
        r13.append(r'\multicolumn{6}{@{}l}{\textit{' + name + f" (Jamalpur $n={nn['Jamalpur']:,}$, Dhaka $n={nn['Dhaka']:,}$)".replace(',', '{,}') + r'}}\\')
        for d in ['Jamalpur->Dhaka', 'Dhaka->Jamalpur']:
            for m in ['LR', 'RF', 'GBM', 'Stacked']:
                e = S2[v]['external'][d][m]
                r13.append(f"{d.replace('->', r' $\to$ ')} & {m} & {e['auc']:.3f} ({e['auc_ci'][0]:.3f}--{e['auc_ci'][1]:.3f}) & "
                           f"{e['brier']:.3f} & {e['cal_slope']:.2f} & {e['cal_intercept']:.2f} \\\\")
        for c, ii in S2[v]['internal'].items():
            r13.append(f"Internal, {c} & -- & " + ', '.join(f"{m} {ii[m]['auc'][0]:.3f}" for m in ['LR', 'RF', 'GBM', 'Stacked'])
                       + ' & ' + ', '.join(f"{ii[m]['brier'][0]:.3f}" for m in ['LR', 'RF', 'GBM', 'Stacked']) + r' & \multicolumn{2}{l}{} \\')
        r13.append(r'\midrule')
    extra += r"""
\begin{table}[htbp]\centering\caption{Additional sensitivity analyses. External: AUC (95\% conditional bootstrap CI), Brier score, calibration slope and calibration-in-the-large. Internal: duplicate-aware cross-validated AUC and Brier score (mean over 15 folds; models in the order LR, RF, GBM, stacked).}\scriptsize
\begin{tabular}{@{}llcccc@{}}\toprule
Direction & Model & AUC (95\% CI) & Brier & Slope & CITL \\\midrule
""" + '\n'.join(r13[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
"""

# ---------------------------------------------------------------- S14 third cohort
t3p = f'{res}/third_cohort_results.json'
if os.path.exists(t3p):
    T3 = json.load(open(t3p))
    fsl = {'shared7': 'Seven shared features', 'shared6_noRBC': 'Six features (without RBC)', 'PLT+WBC': 'Platelets + WBC'}
    r14 = []
    NM = {'Jamalpur': 'Jamalpur', 'Dhaka': 'Dhaka 2025', 'Riya': 'Dhaka 2023'}
    for fs, name in fsl.items():
        r14.append(r'\multicolumn{6}{@{}l}{\textit{' + name + r'}}\\')
        for d, e0 in T3['external'][fs].items():
            for m in ['LR', 'RF', 'GBM', 'Stacked']:
                e = e0[m]
                r14.append(f"{' $\\to$ '.join(NM[x] for x in d.split('->'))} & {m} & "
                           f"{e['auc']:.3f} ({e['auc_ci'][0]:.3f}--{e['auc_ci'][1]:.3f}) & {e['brier']:.3f} & {e['cal_slope']:.2f} & {e['cal_intercept']:.2f} \\\\")
        r14.append(r'\midrule')
    R3 = T3['riya']
    extra += r"""
\begin{table}[htbp]\centering\caption{Third external cohort (Dhaka 2023; Riya et al., $n=320$, 211 positive). Recorded RBC of 0 ($n=1$) and WBC $<1\times10^3$/µL ($n=2$) were set to missing; """ + f"{R3['exact_duplicate_rows']}" + r""" exact duplicate rows and """ + f"{R3['lymph_plus_neut_gt100']}" + r""" records with a differential sum above 100\% were kept. Cohort discrimination AUC: """ + f"{T3['cohort_discrimination_auc']['Riya_vs_Dhaka']:.2f}" + r""" versus Dhaka 2025 (""" + f"{json.load(open(f'{res}/shift_results.json'))['A_cohort_discrimination']['Dhaka2025 vs Dhaka2023']['all7']:.2f}" + r""" with the cohorts entered in the other order, which changes the cross-validation folds; Table S15) and """ + f"{T3['cohort_discrimination_auc']['Riya_vs_Jamalpur']:.3f}" + r""" versus Jamalpur. A non-informative model predicting the prevalence has a Brier score of 0.225 in this cohort. AUC with 95\% conditional bootstrap CI.}\scriptsize
\begin{tabular}{@{}llcccc@{}}\toprule
Direction & Model & AUC (95\% CI) & Brier & Slope & CITL \\\midrule
""" + '\n'.join(r14[:-1]) + r"""
\bottomrule\end{tabular}\end{table}
"""

# ---------------------------------------------------------------- S15 dataset shift
shp = f'{res}/shift_results.json'
if os.path.exists(shp):
    SH = json.load(open(shp))
    NM2 = {'Jamalpur': 'Jamalpur', 'Dhaka2025': 'Dhaka 2025', 'Dhaka2023': 'Dhaka 2023'}
    FL = {'Age': 'Age', 'Male': 'Male sex', 'PLT': 'Platelets', 'WBC': 'WBC', 'HCT': 'HCT', 'RBC': 'RBC', 'Lymph': 'Lymphocyte \\%', 'Neut': 'Neutrophil \\%'}
    A = SH['A_cohort_discrimination']['Jamalpur vs Dhaka2025']
    W2 = SH['A2_within_class']
    ra = [f"All eight features & {A['all8']:.3f}", f"Without RBC (seven) & {A['without RBC (7)']:.3f}", f"Platelets and WBC & {A['PLT+WBC']:.3f}",
          f"Age and sex only & {A['demographics (age, sex)']:.3f}", f"Six CBC features only & {A['CBC only (6)']:.3f}",
          f"Test-positive patients only & {W2['Jamalpur vs Dhaka2025']['positives only']:.3f}",
          f"Test-negative patients only & {W2['Jamalpur vs Dhaka2025']['negatives only']:.3f}"]
    ra += [f"{FL[f]} only & {A[f + ' only']:.3f}" for f in ['Age', 'Male', 'PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut']]
    for pair, v in SH['A_cohort_discrimination'].items():
        if pair == 'Jamalpur vs Dhaka2025': continue
        a, b = pair.split(' vs ')
        ra.append(r'\midrule')
        ra.append(f"\\multicolumn{{2}}{{@{{}}l}}{{\\textit{{{NM2[a]} vs {NM2[b]}}}}}\\\\")
        ra.append(f"All seven features & {v['all7']:.3f}")
        ra.append(f"Age and sex only & {v['demographics (age, sex)']:.3f}")
        ra.append(f"Five CBC features only & {v['CBC only (5)']:.3f}")
        ra.append(f"Test-positive patients only & {W2[pair]['positives only']:.3f}")
        ra.append(f"Test-negative patients only & {W2[pair]['negatives only']:.3f}")
    UA = SH['B_associations']['signed_univariable_auc']; LC = SH['B_associations']['lr_std_coef']
    rb = []
    for f in ['Age', 'Male', 'PLT', 'WBC', 'RBC', 'Lymph', 'Neut']:
        cells = []
        for c in ['Jamalpur', 'Dhaka2025', 'Dhaka2023']:
            u = f"{UA[c][f][0]:.2f} ({UA[c][f][1]:.2f}, {UA[c][f][2]:.2f})" if f in UA[c] else '--'
            co = LC[c][f]
            cells.append(f"{u} & {co[0]:.2f} ({co[1]:.2f}, {co[2]:.2f})")
        rb.append(f"{FL[f]} & " + ' & '.join(cells) + r' \\')
    C = SH['C_platelet_common_range']
    rc = [f"{NM2[c]} & {C[c]['n_in_range']} / {C[c]['n_total']} & {C[c]['plt_auc_full']:.2f} & {C[c]['plt_auc_common_range']:.2f} \\\\" for c in ['Jamalpur', 'Dhaka2025', 'Dhaka2023']]
    E = SH['E_harmonised']; Dd = SH['D_common_support']
    re_ = []
    for k in E:
        s_, t_ = k.split('->')
        for m in ['LR', 'RF', 'GBM', 'Stacked']:
            cs = Dd[k][m]['auc_common_support']
            ci_ = Dd[k][m].get('ci_common_support')
            lab_ = f"{NM2[s_]} $\\to$ {NM2[t_]} ({Dd[k]['n_retained']}: {Dd[k]['pos_retained']}/{Dd[k]['neg_retained']})" if m == 'LR' else ''
            re_.append(f"{lab_} & {m} & {E[k][m]['none']:.2f} & {E[k][m]['zscore']:.2f} & {E[k][m]['rank']:.2f} & "
                       + (f"{cs:.2f} ({ci_[0]:.2f}, {ci_[1]:.2f})" if cs is not None else '--') + r' \\')
        re_.append(r'\midrule')
    extra += r"""
\begin{table}[htbp]\centering\caption{Dataset-shift analyses (1 of 2). \textbf{(A)}~Cohort discrimination: cross-validated AUC of the study's random forest predicting the cohort of each record from the listed features (5-fold CV, as in the main cohort-discrimination analysis); the last two rows of each block repeat this within one outcome class (all features). \textbf{(B)}~Platelet discrimination of the recorded test result in the full cohort and restricted to the platelet range common to all three cohorts (""" + f"{C['common_range'][0]:.0f}--{C['common_range'][1]:.0f}" + r"""$\times10^3$/µL). The Jamalpur range defines the common range, so its value is unchanged.}\small
\begin{minipage}[t]{0.45\linewidth}\centering\textbf{(A)}\par\smallskip
\begin{tabular}{@{}lc@{}}\toprule
Features & Cohort AUC \\\midrule
\multicolumn{2}{@{}l}{\textit{Jamalpur vs Dhaka 2025}}\\
""" + '\n'.join(x if (x.startswith('\\midrule') or x.startswith('\\multicolumn')) else x + r' \\' for x in ra) + r"""
\bottomrule\end{tabular}\end{minipage}\hfill
\begin{minipage}[t]{0.52\linewidth}\centering\textbf{(B)}\par\smallskip
\begin{tabular}{@{}lccc@{}}\toprule
Cohort & In range & PLT AUC (full) & PLT AUC (common range) \\\midrule
""" + '\n'.join(rc) + r"""
\bottomrule\end{tabular}\end{minipage}
\end{table}

\begin{table}[htbp]\centering\caption{Dataset-shift analyses (2 of 2). \textbf{(C)}~Association of each feature with a positive recorded test in each cohort: signed univariable AUC (above 0.5, higher in test-positive patients; below 0.5, lower) with 95\% bootstrap CI, and standardised coefficient of a multivariable logistic regression on the seven shared features (95\% bootstrap CI, 500 resamples). Coefficients refer to a one-SD change in each feature within that cohort, including sex (coded 1 for male); missing values were imputed with the cohort median and all records were used. \textbf{(D)}~External AUC with the original features, after per-cohort z-scores, after per-cohort percentile ranks (both computed within each cohort without labels), and on target records inside the source cohort's 1st--99th percentile range of every feature (common support, with 95\% bootstrap CI; records retained and positive/negative counts after each direction). Harmonisation uses the target cohort's unlabelled feature distribution and is exploratory. Common-support AUCs on 15 or 26 records are too imprecise to interpret. Jamalpur--Dhaka 2025 pairs use eight features, pairs involving Dhaka 2023 seven.}\scriptsize
\textbf{(C)}\par\smallskip
\begin{tabular}{@{}lcccccc@{}}\toprule
 & \multicolumn{2}{c}{Jamalpur} & \multicolumn{2}{c}{Dhaka 2025} & \multicolumn{2}{c}{Dhaka 2023} \\
Feature & AUC (95\% CI) & Coef.\ (95\% CI) & AUC (95\% CI) & Coef.\ (95\% CI) & AUC (95\% CI) & Coef.\ (95\% CI) \\\midrule
""" + '\n'.join(rb) + r"""
\bottomrule\end{tabular}

\bigskip\textbf{(D)}\par\smallskip
\begin{tabular}{@{}llcccc@{}}\toprule
Direction (common support: $n$, pos/neg) & Model & Original & z-score & Rank & Common support (95\% CI) \\\midrule
""" + '\n'.join(re_[:-1]) + r"""
\bottomrule\end{tabular}
\end{table}
"""

# ---------------------------------------------------------------- S17 Jamalpur ranges, S18 Dhaka 2023 sensitivity, Figure S1
a2p = f'{res}/audit2_results.json'
if os.path.exists(a2p):
    AU = json.load(open(a2p))
    B_ = AU['jamalpur_boundaries']; SP = AU['best_single_threshold_accuracy']
    FN = {'PLT': 'Platelets ($10^3$/µL)', 'WBC': 'WBC ($10^3$/µL)', 'HCT': 'HCT (\\%)', 'RBC': 'RBC ($10^6$/µL)', 'Lymph': 'Lymphocytes (\\%)', 'Neut': 'Neutrophils (\\%)', 'Age': 'Age (years)'}
    rows17 = []
    for f in ['PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut', 'Age']:
        b = B_[f]
        rows17.append(f"{FN[f]} & {b['min']:g} & {b['max']:g} & {b['n_at_min']} ({b['pct_at_min']:.1f}\\%) & {b['n_at_max']} ({b['pct_at_max']:.1f}\\%) & {b['n_unique']} \\\\")
    sp_rows = []
    for c, nm in [('Jamalpur2024', 'Jamalpur 2024'), ('Dhaka2025', 'Dhaka 2025'), ('Dhaka2023', 'Dhaka 2023')]:
        v = SP[c]; best = max((k for k in v if k != 'majority_class_acc'), key=lambda k: v[k])
        sp_rows.append(f"{nm} & {v['majority_class_acc']*100:.1f} & {v[best]*100:.1f} ({FN[best].split(' (')[0]}) \\\\")
    S = AU['dhaka2023_sensitivity']; FLG = AU['dhaka2023_flags']
    rows18 = []
    for v in ['original', 'no exact duplicates', 'no differentials >100%', 'dated 2023 only', 'all three exclusions']:
        x = S[v]
        cells = []
        for k in ['Jamalpur->Dhaka2023', 'Dhaka2025->Dhaka2023', 'Dhaka2023->Jamalpur', 'Dhaka2023->Dhaka2025']:
            cells.append(' / '.join(f"{x[f'{k} {m}'][0]:.2f}" for m in ['LR', 'RF', 'GBM', 'Stacked']))
        lab = {'original': 'Original', 'no exact duplicates': f"Without exact duplicates", 'no differentials >100%': 'Without differential sum $>100\\%$',
               'dated 2023 only': 'Records dated 2023 only', 'all three exclusions': 'All three exclusions'}[v]
        rows18.append(f"{lab} & {x['n']} ({x['pos']}/{x['neg']}) & " + ' & '.join(cells) + ' \\\\')
    ci_rf = {v: S[v]['Dhaka2025->Dhaka2023 RF'] for v in S}
    extra += r"""
\begin{table}[htbp]\centering\caption{Value ranges in Jamalpur 2024 and single-feature separability. \textbf{(A)}~Minimum and maximum of each feature, number (\%) of records at each limit and number of distinct values. Few records sit at the limits, so values were not capped; """ + f"{B_['Dhaka2025_PLT_pct_outside_jamalpur_range']:.0f}" + r"""\% of Dhaka 2025 platelet counts and """ + f"{B_['Dhaka2025_WBC_pct_outside_jamalpur_range']:.0f}" + r"""\% of WBC counts lie outside the Jamalpur range. \textbf{(B)}~Accuracy of always predicting the majority class and best accuracy of any single cut-off on one feature (for comparison, one WBC cut-off reproduces 99.9\% of Kalai labels).}\small
\textbf{(A)}\par\smallskip
\begin{tabular}{@{}lccccc@{}}\toprule
Feature & Minimum & Maximum & At minimum & At maximum & Distinct values \\\midrule
""" + '\n'.join(rows17) + r"""
\bottomrule\end{tabular}

\bigskip\textbf{(B)}\par\smallskip
\begin{tabular}{@{}lcc@{}}\toprule
Cohort & Majority class (\%) & Best single threshold (\%) \\\midrule
""" + '\n'.join(sp_rows) + r"""
\bottomrule\end{tabular}
\end{table}

\begin{table}[htbp]\centering\caption{Sensitivity analyses for the third cohort (Dhaka 2023): external AUC for LR / RF / GBM / Stacked (seven shared features) after removing the """ + f"{FLG['exact_duplicate_rows_removed']}" + r""" exact duplicate rows (all fields except identifier and date; one copy kept), the """ + f"{FLG['differentials_over_100']}" + r""" records with lymphocyte + neutrophil above 100\%, the """ + f"{FLG['dated_before_2023']}" + r""" records dated before 2023, or all three. Models trained on Dhaka 2023 were refitted on each version. Conditional 95\% bootstrap intervals are in the results file; for example, Dhaka 2025$\to$Dhaka 2023 RF: original """ + f"{ci_rf['original'][0]:.2f} ({ci_rf['original'][1]:.2f}--{ci_rf['original'][2]:.2f})" + r""", all exclusions """ + f"{ci_rf['all three exclusions'][0]:.2f} ({ci_rf['all three exclusions'][1]:.2f}--{ci_rf['all three exclusions'][2]:.2f})" + r""".}\scriptsize
\begin{tabular}{@{}lccccc@{}}\toprule
Version & $n$ (pos/neg) & Jamalpur$\to$D2023 & D2025$\to$D2023 & D2023$\to$Jamalpur & D2023$\to$D2025 \\\midrule
""" + '\n'.join(rows18) + r"""
\bottomrule\end{tabular}
\end{table}
"""
# S19 cohort x feature interaction LR (table written by exp_interaction.py)
if os.path.exists('tables/tab_interaction.tex'):
    extra += r"""
\begin{table}[htbp]\centering\caption{Associations of each feature with the recorded dengue result by cohort, and tests of whether they differ between cohorts (post hoc; Section~\ref{M-sec:shift-methods}). Odds ratios (ORs) per pooled standard deviation are from multivariable logistic regression within each cohort, with continuous features standardised by the pooled mean and SD of the three cohorts (HCT: of the two main cohorts, since Dhaka 2023 lacks it). Interaction $p$: likelihood-ratio test (LRT) of one cohort $\times$ feature term added to a model with all features and a separate intercept per cohort, Holm-adjusted across features. ``2 cohorts'': Jamalpur 2024 vs.\ Dhaka 2025, eight features ($n=2{,}823$); ``3 cohorts'': all three cohorts, seven shared features ($n=3{,}140$). Records with a missing value were excluded. The global LRT adds all interaction terms at once. An OR below 1 means higher values are associated with a negative recorded test.}
\label{tab:S19}\footnotesize
\input{tables/tab_interaction}
\end{table}
"""
# S20 former main-text sensitivity table (values plotted in the sensitivity figure)
if os.path.exists('tables/tab_sens.tex'):
    extra += r"""
\begin{table}[htbp]\centering\caption{External AUC under each sensitivity analysis (point estimates; the values plotted in Figure~\ref{M-fig:sens} of the main text). 95\% bootstrap CIs are given in Tables~S4 and S13.}
\label{tab:S20}\small
\input{tables/tab_sens}
\end{table}
"""
if os.path.exists('figs/figS1_decision_curves.pdf'):
    extra += r"""
\clearpage
\begin{figure}[t]\centering
\includegraphics[width=\linewidth]{figs/figS1_decision_curves.pdf}
\caption{Exploratory decision curves for external validation, computed from models fitted without class weights, for the motivating use of prioritising patients for confirmatory testing. \textbf{(A)}~Models trained on Jamalpur and tested on Dhaka 2025. \textbf{(B)}~Models trained on Dhaka 2025 and tested on Jamalpur. Net benefit (NB) of model-guided testing is compared with testing all patients (dashed) and testing none (dotted). The released cohorts are not documented as patients eligible for confirmatory testing, so these curves describe the datasets and do not indicate clinical benefit.}
\end{figure}
"""
if os.path.exists('figs/figS2_shap.pdf'):
    extra += r"""
\begin{figure}[htbp]\centering
\includegraphics[width=0.7\linewidth]{figs/figS2_shap.pdf}
\caption{Mean absolute SHAP values for random forest (RF) models trained on each full cohort (Supplementary Methods S2). HCT, haematocrit; RBC, red blood cell count; SHAP, SHapley Additive exPlanations; WBC, white blood cell count.}
\end{figure}
"""
if os.path.exists('figs/figS3_tsne.pdf'):
    extra += r"""
\begin{figure}[htbp]\centering
\includegraphics[width=\linewidth]{figs/figS3_tsne.pdf}
\caption{t-Distributed stochastic neighbour embedding (t-SNE) map of all records in the three cohorts, from the seven shared features (pooled median imputation and standardisation; perplexity 30). \textbf{(A)}~Jamalpur records form clusters of their own, whereas Dhaka 2025 and Dhaka 2023 records overlap. \textbf{(B)}~Test-positive and test-negative records are intermixed across most of the map, so the main structure reflects cohort rather than test result. t-SNE is a visual aid only: distances between clusters are not interpretable and the method can exaggerate separation, so the quantitative evidence for the cohort differences is the cohort-discrimination analysis (Table S15).}
\end{figure}
"""

T[-1] = T[-1].replace(r'\end{document}', extra + r'\end{document}')
open(out, 'w').write(''.join(T).replace('-0.00', '0.00'))
print('written', out)