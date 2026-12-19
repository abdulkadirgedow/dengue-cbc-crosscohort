"""Dataset-shift analyses.

A. Cohort discrimination by feature subset (which features make the cohorts distinguishable?).
B. Predictor-outcome associations in each cohort: signed univariable AUC and standardised multivariable
   logistic-regression coefficients with bootstrap CIs (are associations in the same direction?).
C. Platelet discrimination restricted to the platelet range common to all cohorts.
D. External validation restricted to target records inside the source cohort's feature range (common support).
E. External validation after unsupervised per-cohort harmonisation of feature distributions
   (z-scores and percentile ranks computed within each cohort, without labels).

Usage: python3 -I src/exp_shift.py <jamalpur.csv> <dhaka.csv> <riya.csv> <results_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import roc_auc_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_jamalpur, load_dhaka, make_model, auc_dir_free, MODEL_NAMES, SEED

warnings.filterwarnings('ignore')
jam, dha, riy, res = sys.argv[1:5]


def load_riya(path):  # identical to exp_third_cohort.py
    r = pd.read_csv(path)
    X = pd.DataFrame({'Age': r.Age.astype(float), 'Male': (r.Gender == 'Male').astype(int),
                      'PLT': r.Platelets.astype(float), 'WBC': r.WBC.astype(float), 'RBC': r.RBC.astype(float),
                      'Lymph': r.Lymphocyte.astype(float), 'Neut': r.Neutrophil.astype(float)})
    X.loc[X.RBC <= 0, 'RBC'] = np.nan
    X.loc[X.WBC < 1, 'WBC'] = np.nan
    X.loc[X.PLT < 5, 'PLT'] = np.nan
    return X, (r.Result == 'Positive').astype(int).values


XJ, yJ, _ = load_jamalpur(jam)
XD, yD, _, _ = load_dhaka(dha)
XR, yR = load_riya(riy)
COH = {'Jamalpur': (XJ, yJ), 'Dhaka2025': (XD, yD), 'Dhaka2023': (XR, yR)}
F8 = ['Age', 'Male', 'PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut']
F7 = ['Age', 'Male', 'PLT', 'WBC', 'RBC', 'Lymph', 'Neut']
CONT = lambda fs: [f for f in fs if f != 'Male']
R = {}


def cohort_auc(Xa, Xb, feats):
    """Same random forest and CV as the cohort-discrimination analysis in exp_main.py."""
    X = pd.concat([Xa[feats], Xb[feats]], ignore_index=True)
    c = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))].astype(int)
    p = cross_val_predict(make_model('RF'), X, c, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                          method='predict_proba')[:, 1]
    return float(roc_auc_score(c, p))


# ---------- A. cohort discrimination by feature subset ----------
A = {}
subsets = {'all8': F8, 'without RBC (7)': [f for f in F8 if f != 'RBC'], 'PLT+WBC': ['PLT', 'WBC'],
           'demographics (age, sex)': ['Age', 'Male'], 'CBC only (6)': CONT(F8)[1:]}
subsets.update({f'{f} only': [f] for f in F8})
A['Jamalpur vs Dhaka2025'] = {k: cohort_auc(XJ, XD, v) for k, v in subsets.items()}
for a, b in [('Jamalpur', 'Dhaka2023'), ('Dhaka2025', 'Dhaka2023')]:
    A[f'{a} vs {b}'] = {'all7': cohort_auc(COH[a][0], COH[b][0], F7),
                        'demographics (age, sex)': cohort_auc(COH[a][0], COH[b][0], ['Age', 'Male']),
                        'CBC only (5)': cohort_auc(COH[a][0], COH[b][0], CONT(F7)[1:])}
# within outcome class: do test-positive (or test-negative) patients differ between cohorts?
W = {}
for a, b, fs in [('Jamalpur', 'Dhaka2025', F8), ('Jamalpur', 'Dhaka2023', F7), ('Dhaka2025', 'Dhaka2023', F7)]:
    (Xa, ya), (Xb, yb) = COH[a], COH[b]
    W[f'{a} vs {b}'] = {'positives only': cohort_auc(Xa[ya == 1], Xb[yb == 1], fs),
                        'negatives only': cohort_auc(Xa[ya == 0], Xb[yb == 0], fs),
                        'negatives only, CBC': cohort_auc(Xa[ya == 0], Xb[yb == 0], CONT(fs)[1:]),
                        'positives only, CBC': cohort_auc(Xa[ya == 1], Xb[yb == 1], CONT(fs)[1:]),
                        'n_pos': [int(ya.sum()), int(yb.sum())], 'n_neg': [int((1 - ya).sum()), int((1 - yb).sum())]}
R['A_cohort_discrimination'] = A
R['A2_within_class'] = W
print('A2', W)
print('A done', A['Jamalpur vs Dhaka2025'])

# ---------- B. associations ----------
B = {'signed_univariable_auc': {}, 'lr_std_coef': {}}
for name, (X, y) in COH.items():
    B['signed_univariable_auc'][name] = {}
    rng0 = np.random.default_rng(SEED)
    for f in CONT(F7):
        ok = X[f].notna().values; yy, xx = y[ok], X[f].values[ok]
        bs = []
        for _ in range(500):
            i = rng0.integers(0, len(yy), len(yy))
            if 0 < yy[i].mean() < 1: bs.append(roc_auc_score(yy[i], xx[i]))
        B['signed_univariable_auc'][name][f] = [float(roc_auc_score(yy, xx)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
    lr = make_pipeline(SimpleImputer(strategy='median'), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    lr.fit(X[F7], y)
    coef = lr[-1].coef_[0]
    rng = np.random.default_rng(SEED); boots = []
    for _ in range(500):
        idx = rng.integers(0, len(y), len(y))
        lr.fit(X[F7].iloc[idx], y[idx]); boots.append(lr[-1].coef_[0])
    boots = np.array(boots)
    B['lr_std_coef'][name] = {f: [float(coef[i]), float(np.percentile(boots[:, i], 2.5)),
                                  float(np.percentile(boots[:, i], 97.5))] for i, f in enumerate(F7)}
R['B_associations'] = B
print('B done')

# ---------- C. platelets in common range ----------
lo = max(np.nanmin(X.PLT) for X, _ in COH.values()); hi = min(np.nanmax(X.PLT) for X, _ in COH.values())
C = {'common_range': [float(lo), float(hi)]}
for name, (X, y) in COH.items():
    m = X.PLT.between(lo, hi)
    C[name] = {'n_in_range': int(m.sum()), 'n_total': int(len(y)),
               'plt_auc_full': auc_dir_free(y[X.PLT.notna()], X.PLT.dropna().values),
               'plt_auc_common_range': auc_dir_free(y[m.values], X.PLT[m].values)}
R['C_platelet_common_range'] = C
print('C done', C)


# ---------- D/E. external validation variants ----------
def fit_pred(name, Xs, ys, Xt):
    m = make_model(name); m.fit(Xs, ys); return m.predict_proba(Xt)[:, 1]


def zscore(X, feats):
    Z = X[feats].copy()
    for f in CONT(feats):
        Z[f] = (Z[f] - Z[f].mean()) / Z[f].std()
    return Z


def prank(X, feats):
    Z = X[feats].copy()
    for f in CONT(feats):
        Z[f] = Z[f].rank(pct=True)
    return Z


pairs = [('Jamalpur', 'Dhaka2025', F8), ('Dhaka2025', 'Jamalpur', F8),
         ('Jamalpur', 'Dhaka2023', F7), ('Dhaka2025', 'Dhaka2023', F7),
         ('Dhaka2023', 'Jamalpur', F7), ('Dhaka2023', 'Dhaka2025', F7)]
D, E = {}, {}
for s, t, fs in pairs:
    Xs, ys = COH[s]; Xt, yt = COH[t]; key = f'{s}->{t}'
    # D: common support = target rows with every continuous feature inside source 1st-99th percentile
    mask = np.ones(len(Xt), bool)
    for f in CONT(fs):
        q1, q99 = np.nanpercentile(Xs[f], [1, 99])
        mask &= (Xt[f].isna() | Xt[f].between(q1, q99)).values
    D[key] = {'n_retained': int(mask.sum()), 'n_total': int(len(yt)),
              'pos_retained': int(yt[mask].sum()), 'neg_retained': int((1 - yt[mask]).sum())}
    E[key] = {}
    for mname in MODEL_NAMES:
        p = fit_pred(mname, Xs[fs], ys, Xt[fs])
        cs_auc, cs_ci = None, None
        if 0 < yt[mask].mean() < 1:
            cs_auc = float(roc_auc_score(yt[mask], p[mask]))
            ym, pm = yt[mask], p[mask]; rng1 = np.random.default_rng(SEED); bs = []
            for _ in range(1000):
                i = rng1.integers(0, len(ym), len(ym))
                if 0 < ym[i].mean() < 1: bs.append(roc_auc_score(ym[i], pm[i]))
            cs_ci = [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]
        D[key][mname] = {'auc_full': float(roc_auc_score(yt, p)), 'auc_common_support': cs_auc, 'ci_common_support': cs_ci}
        E[key][mname] = {'none': D[key][mname]['auc_full'],
                         'zscore': float(roc_auc_score(yt, fit_pred(mname, zscore(Xs, fs), ys, zscore(Xt, fs)))),
                         'rank': float(roc_auc_score(yt, fit_pred(mname, prank(Xs, fs), ys, prank(Xt, fs))))}
    print(key, D[key]['n_retained'], {m: round(E[key][m]['zscore'], 3) for m in MODEL_NAMES})
R['D_common_support'] = D
R['E_harmonised'] = E

json.dump(R, open(f'{res}/shift_results.json', 'w'), indent=1)
print('saved')