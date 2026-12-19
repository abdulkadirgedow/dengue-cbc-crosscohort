"""Dhaka 2023 (Riya) loader, identical to the one in exp_third_cohort.py."""
import numpy as np
import pandas as pd


def load_riya(path):
    r = pd.read_csv(path)
    X = pd.DataFrame({'Age': r.Age.astype(float), 'Male': (r.Gender == 'Male').astype(int),
                      'PLT': r.Platelets.astype(float), 'WBC': r.WBC.astype(float), 'RBC': r.RBC.astype(float),
                      'Lymph': r.Lymphocyte.astype(float), 'Neut': r.Neutrophil.astype(float)})
    flags = {'RBC<=0': int((X.RBC <= 0).sum()), 'WBC<1': int((X.WBC < 1).sum()), 'PLT<5': int((X.PLT < 5).sum())}
    X.loc[X.RBC <= 0, 'RBC'] = np.nan          # a recorded RBC of 0 is a missing-value code
    X.loc[X.WBC < 1, 'WBC'] = np.nan           # same rule as for Dhaka
    X.loc[X.PLT < 5, 'PLT'] = np.nan
    y = (r.Result == 'Positive').astype(int).values
    return X, y, r, flags
