"""
visualize_GTex_Brain.py

This script visualizes the relative prediction error of different graphical model estimators
on GTEx brain tissue data. The relative prediction error is computed against the baseline 
GLasso-Target model.

This produces Figure 6 in the paper.

Models compared:
    - Glasso-Target
    - Glasso-Pooled
    - Trans-CLIME
    - Trans-GLasso

The figure is saved as: ./fig/Brain_GTex.pdf
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from numpy import genfromtxt

# ----------------------- Configuration ----------------------- #
tissue_name_list = [
    'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia',
    'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex',
    'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus',
    'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia'
]

tissue_name_official_list = [
    'A. C. cortex', 'C. B. ganglia', 'C. hemisphere', 'Cerebellum', 'Cortex',
    'F. Cortex', 'Hippocampus', 'Hypothalamus', 'N. A. B. ganglia', 'P. B. ganglia'
]

n_fold = 5

# ----------------------- Load CV Errors ----------------------- #
cv_error = {
    'glasso-target': np.zeros((len(tissue_name_list), n_fold)),
    'glasso-pooled': np.zeros((len(tissue_name_list), n_fold)),
    'transglasso':   np.zeros((len(tissue_name_list), n_fold)),
    'transclime':    np.zeros((len(tissue_name_list), n_fold)),
}

for i_tissue, tissue in enumerate(tissue_name_list):
    cv_error['glasso-target'][i_tissue, :] = np.load(f'./result/{tissue}_cv_error_glasso_target.npy')
    cv_error['glasso-pooled'][i_tissue, :] = np.load(f'./result/{tissue}_cv_error_glasso_pooled.npy')
    cv_error['transglasso'][i_tissue, :] = np.load(f'./result/{tissue}_cv_error_transglasso.npy')
    cv_error['transclime'][i_tissue, :] = genfromtxt(f'./result/{tissue}_cv_error_transclime.csv', delimiter=',')

# ----------------------- Compute Relative Error ----------------------- #
baseline_error = cv_error['glasso-target'].mean(axis=1)
rel_error = {
    'Glasso-Pooled': cv_error['glasso-pooled'].mean(axis=1) / baseline_error,
    'Trans-CLIME':   cv_error['transclime'].mean(axis=1)     / baseline_error,
    'Trans-GLasso':  cv_error['transglasso'].mean(axis=1)    / baseline_error,
}

# ----------------------- Plotting ----------------------- #
fig, ax = plt.subplots(figsize=(10, 5))

ax.plot(rel_error['Glasso-Pooled'], marker='^', linestyle='None', markersize=5, label='Glasso-Pooled', color='darkorange')
ax.plot(rel_error['Trans-CLIME'],   marker='^', linestyle='None', markersize=5, label='Trans-CLIME',   color='red')
ax.plot(rel_error['Trans-GLasso'],  marker='^', linestyle='None', markersize=5, label='Trans-GLasso',  color='green')

ax.axhline(y=1.0, color="blue", linestyle='--')

ax.set_title('GTEx Brain')
ax.set_xlabel("Tissue Name")
ax.set_ylabel("Relative Prediction Error")

ax.set_xticks(np.arange(len(tissue_name_list)))
ax.set_xticklabels(tissue_name_official_list, rotation=60)

ax.legend(bbox_to_anchor=(0.5, 1.15), loc='upper center', ncol=3, fontsize=10, frameon=False)

# ----------------------- Save Figure ----------------------- #
os.makedirs("./fig/", exist_ok=True)
fig.savefig('./fig/Brain_GTex.pdf', dpi=400, bbox_inches='tight')
plt.close(fig)
