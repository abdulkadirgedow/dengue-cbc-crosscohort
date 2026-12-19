#!/usr/bin/env bash
# Reruns every analysis and regenerates all results, figures and tables reported in the paper.
set -euo pipefail
PY=${PYTHON:-python3}
J=data/jamalpur_2024.csv; D=data/dhaka_2025.csv; R=data/riya_dhaka_2023.csv
M=data/multisite_fmkp6fwrrk.csv; K=data/kalai_xrsbyjs24t.csv
mkdir -p results figs tables
# Data-quality audit
$PY -I src/data_audit.py "$J" "$D" "$M" "$K" results
$PY -I src/exp_audit2.py "$J" "$D" "$R" "$M" results
# Internal and bidirectional external validation, local updating, leakage
$PY -I src/exp_main.py "$J" "$D" results
$PY -I src/exp_update.py "$J" "$D" results
$PY -I src/exp_leakage.py "$J" "$D" results
$PY -I src/exp_dedup.py "$J" "$D" results
$PY -I src/exp_sensitivity2.py "$J" "$D" results
# Third external cohort (Dhaka 2023) and dataset-shift analyses
$PY -I src/exp_third_cohort.py "$J" "$D" "$R" results
$PY -I src/exp_shift.py "$J" "$D" "$R" results
$PY -I src/exp_interaction.py "$J" "$D" "$R" results
cp results/tab_interaction.tex tables/
# Uncertainty and subgroups
$PY -I src/exp_bootstrap.py results
$PY -I src/exp_twosample.py "$J" "$D" results 1000
$PY -I src/exp_subgroup.py "$J" "$D" results
# Figures
$PY -I src/figures.py "$J" "$D" results figs
$PY -I src/exp_roc.py "$J" "$D" results figs
$PY -I src/exp_tsne.py "$J" "$D" "$R" figs
$PY -I src/figures_extra.py data results results figs
# Tables
$PY -I src/make_main_tables.py results tables
$PY -I src/make_supplement.py results supplement.tex
