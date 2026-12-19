"""t-SNE map of the three cohorts (Supplementary Figure S3).

Records from Jamalpur 2024, Dhaka 2025 and Dhaka 2023 are embedded in two dimensions from the seven
features shared by all three cohorts. Missing values are imputed with the pooled median and features are
standardised on the pooled data, so the map shows how the cohorts differ on the original scale.
t-SNE is a visual aid only: distances between clusters are not meaningful and it can exaggerate
separation, so the quantitative evidence is the cohort-discrimination analysis (Table S15).

Usage: python3 -I src/exp_tsne.py <jamalpur.csv> <dhaka.csv> <riya.csv> <figs_dir>
"""
import sys, os, warnings
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import load_jamalpur, load_dhaka, SEED

warnings.filterwarnings('ignore')
jam, dha, riy, fig = sys.argv[1:5]
os.makedirs(fig, exist_ok=True)
F7 = ['Age', 'Male', 'PLT', 'WBC', 'RBC', 'Lymph', 'Neut']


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
X = pd.concat([XJ[F7], XD[F7], XR[F7]], ignore_index=True).astype(float)
cohort = np.r_[np.repeat('Jamalpur 2024', len(XJ)), np.repeat('Dhaka 2025', len(XD)), np.repeat('Dhaka 2023', len(XR))]
y = np.r_[yJ, yD, yR]
X = X.fillna(X.median())
Z = TSNE(n_components=2, perplexity=30, init='pca', random_state=SEED).fit_transform(StandardScaler().fit_transform(X))

COL = {'Jamalpur 2024': '#2A78D6', 'Dhaka 2025': '#EB6834', 'Dhaka 2023': '#1BAF7A'}
f, ax = plt.subplots(1, 2, figsize=(11, 4.8))
for c in ['Jamalpur 2024', 'Dhaka 2025', 'Dhaka 2023']:
    m = cohort == c
    ax[0].scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.6, color=COL[c], label=f'{c} (n = {m.sum():,})', linewidths=0)
ax[0].text(0.5, -0.10, '(A) Coloured by cohort', transform=ax[0].transAxes, ha='center', va='top', fontsize=11, fontweight='bold')
ax[0].legend(markerscale=3, fontsize=9, frameon=False, loc='best')
for lab, col, name in [(0, '#8C8C8C', 'Test-negative'), (1, '#C2185B', 'Test-positive')]:
    m = y == lab
    ax[1].scatter(Z[m, 0], Z[m, 1], s=6, alpha=0.55, color=col, label=name, linewidths=0)
ax[1].text(0.5, -0.10, '(B) Coloured by recorded test result', transform=ax[1].transAxes, ha='center', va='top', fontsize=11, fontweight='bold')
ax[1].legend(markerscale=3, fontsize=9, frameon=False, loc='best')
for a in ax:
    a.set_xticks([]); a.set_yticks([])
    a.set_xlabel('t-SNE 1'); a.set_ylabel('t-SNE 2')
    for s in a.spines.values(): s.set_color('#BBBBBB')
f.tight_layout()
f.savefig(f'{fig}/figS3_tsne.pdf'); f.savefig(f'{fig}/figS3_tsne.png', dpi=200)
print('saved', len(X), 'records')