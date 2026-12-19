"""Additional audit and third-cohort checks.

1. Overlap: Dhaka 2023 records matched against Jamalpur 2024, Dhaka 2025 and the multi-site dataset.
2. Single-feature separability: the best accuracy any single threshold on one feature achieves, per cohort
   (the criterion used for the Kalai dataset).
3. Boundary values in Jamalpur 2024: share of records at the minimum and maximum of each CBC feature.
4. Dhaka 2023 sensitivity analyses: external validation into and out of Dhaka 2023 after removing exact
   duplicate rows, records with differential counts above 100%, records dated before 2023, and all three.
5. Internal duplicate-aware CV of the stacked model on the seven shared features (missing from Table 8).

Usage: python3 -I src/exp_audit2.py <jamalpur> <dhaka> <riya> <multisite> <results_dir>
"""
import sys, os, json, warnings
import numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_jamalpur, load_dhaka, make_model, duplicate_groups, MODEL_NAMES, SEED

warnings.filterwarnings('ignore')
jam, dha, riy, mul, res = sys.argv[1:6]
R = {}
F7 = ['Age', 'Male', 'PLT', 'WBC', 'RBC', 'Lymph', 'Neut']


def riya_X(r):
    X = pd.DataFrame({'Age': r.Age.astype(float), 'Male': (r.Gender == 'Male').astype(int),
                      'PLT': r.Platelets.astype(float), 'WBC': r.WBC.astype(float), 'RBC': r.RBC.astype(float),
                      'Lymph': r.Lymphocyte.astype(float), 'Neut': r.Neutrophil.astype(float)})
    X.loc[X.RBC <= 0, 'RBC'] = np.nan
    X.loc[X.WBC < 1, 'WBC'] = np.nan
    X.loc[X.PLT < 5, 'PLT'] = np.nan
    return X.reset_index(drop=True), (r.Result == 'Positive').astype(int).values


XJ, yJ, rawJ = load_jamalpur(jam)
XD, yD, _, _ = load_dhaka(dha)
rawR = pd.read_csv(riy)
XR, yR = riya_X(rawR)
M = pd.read_csv(mul)
XM = pd.DataFrame({'Age': M.Age.astype(float), 'Male': (M.Sex == 'Male').astype(int),
                   'PLT': M['Platelet Count'] / 1000.0, 'WBC': M['Total WBC count(/cumm)'] / 1000.0,
                   'Lymph': M.Lymphocytes.astype(float), 'Neut': M.Neutrophils.astype(float)})

# ---------------------------------------------------------------- 1. overlap of Dhaka 2023 with the others
KEY = ['Age', 'Male', 'PLT', 'WBC', 'Lymph', 'Neut']      # RBC excluded: integer-coded in Jamalpur/multi-site
LOOSE = ['Age', 'Male', 'PLT', 'WBC']


def keyed(X, cols):
    K = X[cols].copy()
    K['PLT'] = K.PLT.round(0); K['WBC'] = K.WBC.round(1)
    for c in cols:
        if c not in ('PLT', 'WBC'): K[c] = K[c].round(0)
    return K.dropna()


ov = {}
for name, X in [('Jamalpur2024', XJ), ('Dhaka2025', XD), ('Multisite', XM)]:
    ov[name] = {f'match_{len(KEY)}_fields': int(keyed(XR, KEY).merge(keyed(X, KEY).drop_duplicates(), on=KEY).shape[0]),
                f'match_{len(LOOSE)}_fields_age_sex_plt_wbc': int(keyed(XR, LOOSE).merge(keyed(X, LOOSE).drop_duplicates(), on=LOOSE).shape[0])}
ov['fields'] = KEY
R['overlap_dhaka2023'] = ov
print('overlap', ov, flush=True)

# ---------------------------------------------------------------- 2. best single-threshold accuracy
def best_threshold_acc(x, y):
    ok = ~np.isnan(x); x, y = x[ok], y[ok]
    best = max(y.mean(), 1 - y.mean())
    for t in np.unique(x):
        for pred in ((x <= t).astype(int), (x > t).astype(int)):
            best = max(best, (pred == y).mean())
    return float(best)


sep = {}
for name, X, y in [('Jamalpur2024', XJ, yJ), ('Dhaka2025', XD, yD), ('Dhaka2023', XR, yR)]:
    sep[name] = {'majority_class_acc': float(max(y.mean(), 1 - y.mean()))}
    for f in ['PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut', 'Age']:
        if f in X: sep[name][f] = best_threshold_acc(X[f].values.astype(float), y)
R['best_single_threshold_accuracy'] = sep
print('sep', sep, flush=True)

# ---------------------------------------------------------------- 3. boundary values in Jamalpur
bnd = {}
for f in ['PLT', 'WBC', 'HCT', 'RBC', 'Lymph', 'Neut', 'Age']:
    x = XJ[f].dropna()
    lo, hi = float(x.min()), float(x.max())
    bnd[f] = {'min': lo, 'max': hi, 'n_at_min': int((x == lo).sum()), 'n_at_max': int((x == hi).sum()),
              'pct_at_min': float((x == lo).mean() * 100), 'pct_at_max': float((x == hi).mean() * 100),
              'n_unique': int(x.nunique())}
for f, X in [('PLT', XD), ('WBC', XD)]:
    bnd[f'Dhaka2025_{f}_pct_outside_jamalpur_range'] = float(((X[f] < bnd[f]['min']) | (X[f] > bnd[f]['max'])).mean() * 100)
R['jamalpur_boundaries'] = bnd
print('bnd', bnd, flush=True)

# ---------------------------------------------------------------- 4. Dhaka 2023 sensitivity analyses
dates = pd.to_datetime(rawR.Date, dayfirst=True, format='mixed')
dup = rawR.drop(columns=['Serial', 'Date']).duplicated(keep='first').values   # same definition as Table S14
dup_any = rawR.drop(columns=['Serial', 'Date']).duplicated(keep=False).values
diff = ((rawR.Lymphocyte + rawR.Neutrophil) > 100).values                        # same rule as for the main cohorts
pre = (dates < '2023-01-01').values
variants = {'original': np.ones(len(rawR), bool), 'no exact duplicates': ~dup, 'no differentials >100%': ~diff,
            'dated 2023 only': ~pre, 'all three exclusions': ~dup & ~diff & ~pre}
R['dhaka2023_flags'] = {'exact_duplicate_rows_removed': int(dup.sum()), 'rows_in_duplicate_sets': int(dup_any.sum()),
                        'differentials_over_100': int(diff.sum()), 'dated_before_2023': int(pre.sum())}


def ci_auc(y, p, B=1000):
    rng = np.random.default_rng(SEED); bs = []
    for _ in range(B):
        i = rng.integers(0, len(y), len(y))
        if 0 < y[i].mean() < 1: bs.append(roc_auc_score(y[i], p[i]))
    return [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]


sens = {}
fitted = {s: {m: make_model(m).fit(X[F7], y) for m in MODEL_NAMES} for s, X, y in [('Jamalpur', XJ, yJ), ('Dhaka2025', XD, yD)]}
for v, keep in variants.items():
    Xv, yv = XR[keep].reset_index(drop=True), yR[keep]
    sens[v] = {'n': int(len(yv)), 'pos': int(yv.sum()), 'neg': int((1 - yv).sum())}
    for s in ['Jamalpur', 'Dhaka2025']:
        for m in MODEL_NAMES:
            p = fitted[s][m].predict_proba(Xv[F7])[:, 1]
            sens[v][f'{s}->Dhaka2023 {m}'] = [float(roc_auc_score(yv, p))] + ci_auc(yv, p)
    for t, Xt, yt in [('Jamalpur', XJ, yJ), ('Dhaka2025', XD, yD)]:
        for m in MODEL_NAMES:
            p = make_model(m).fit(Xv[F7], yv).predict_proba(Xt[F7])[:, 1]
            sens[v][f'Dhaka2023->{t} {m}'] = [float(roc_auc_score(yt, p))] + ci_auc(yt, p)
    print(v, sens[v]['n'], {k: round(x[0], 3) for k, x in sens[v].items() if isinstance(x, list) and 'RF' in k}, flush=True)
R['dhaka2023_sensitivity'] = sens

# ---------------------------------------------------------------- 5. stacked model, internal, seven features
st = {}
for c, X, y in [('Jamalpur', XJ, yJ), ('Dhaka', XD, yD), ('Riya', XR, yR)]:
    Xc = X[F7]; g = duplicate_groups(Xc)
    splits = [s for r in range(3) for s in StratifiedGroupKFold(5, shuffle=True, random_state=SEED + r).split(Xc, y, g)]
    aucs = [roc_auc_score(y[te], make_model('Stacked').fit(Xc.iloc[tr], y[tr]).predict_proba(Xc.iloc[te])[:, 1]) for tr, te in splits]
    st[c] = [float(np.mean(aucs)), float(np.std(aucs))]
    print('stacked internal', c, st[c], flush=True)
R['stacked_internal_shared7'] = st

json.dump(R, open(f'{res}/audit2_results.json', 'w'), indent=1)
print('saved', flush=True)