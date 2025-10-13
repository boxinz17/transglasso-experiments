"""
run_GTex_Brain_transglasso.py

This script evaluates the performance of the Trans-GLasso method on GTEx brain gene expression data.
For a given target tissue, it performs 5-fold cross-validation to compute the prediction error, 
and then fits a final model on the full dataset to estimate the target tissue's precision matrix.

Steps:
1. Load target and source tissue data.
2. Load a fixed shuffled index for reproducible 5-fold splits.
3. For each fold:
   - Train Trans-GLasso on training set and compute prediction error on held-out test set.
4. Save per-fold prediction errors.
5. Retrain Trans-GLasso on the full dataset and save the final precision matrix.

USAGE:
    python run_GTex_Brain_transglasso.py <i_tissue>
    where <i_tissue> is an integer in [0, 12] representing the target tissue index.

OUTPUT:
    - Cross-validation errors: ./result/<tissue_name>_cv_error_transglasso.npy
    - Final estimated precision matrix: ./result/<tissue_name>_precision_transglasso.npy
"""

import sys
import os
import numpy as np
from transglasso import transglasso
from transglasso import prediction_error

# ---------------------- Parse Input ---------------------- #
i_tissue = int(sys.argv[1])  # target tissue index
n_fold = 5  # number of CV folds

# ---------------------- Tissue List ---------------------- #
tissue_name_list = [
    'brain_amygdala', 'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia',
    'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex',
    'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus',
    'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia',
    'brain_spinal_cord_cervical_c-1', 'brain_substantia_nigra'
]

n_tissue = len(tissue_name_list)
tissue_name = tissue_name_list[i_tissue]

print(f"\nMethod: Trans-GLasso")
print(f"Target tissue: {tissue_name}\n")

# ---------------------- Load Data ---------------------- #
target_data = np.load(f'./processed_data/{tissue_name}.npy')
d = target_data.shape[1]

source_data_list = []
n_source = []

for j, src_name in enumerate(tissue_name_list):
    if j != i_tissue:
        data_j = np.load(f'./processed_data/{src_name}.npy')
        source_data_list.append(data_j)
        n_source.append(data_j.shape[0])

n_source = np.array(n_source, dtype=int)

# ---------------------- Load Shuffled Indices ---------------------- #
shuffled_index = np.load(f'./shuffled_index/shuffled_index_{tissue_name}.npy')
cut_points = np.linspace(0, len(shuffled_index), n_fold + 1, dtype=int)
splitted_index = np.split(shuffled_index, cut_points[:-1])[1:]

# ---------------------- Cross-Validation ---------------------- #
cv_error = np.zeros(n_fold)

for k in range(n_fold):
    print(f"\nStarting fold {k + 1} of {n_fold}...")

    test_idx = splitted_index[k]
    train_idx = np.concatenate([x for i, x in enumerate(splitted_index) if i != k])

    train_data = target_data[train_idx]
    test_data = target_data[test_idx]

    n_target = train_data.shape[0]

    penal_param_dtrace_list = np.array([50.0, 10.0, 5.0, 1.0, 0.5, 0.1, 0.05])
    penal_param_dtrace_list *= np.sqrt(np.log(d) / min(n_target, np.min(n_source)))

    penal_param_trans_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
    penal_param_trans_list *= np.sqrt(np.log(d) / (n_target + n_source.sum()))

    model = transglasso.TransGLassoMS(
        target_data=train_data,
        source_data=source_data_list,
        penal_param_dtrace_list=penal_param_dtrace_list,
        penal_param_transmtglasso_list=penal_param_trans_list,
        max_iter_dtrace=1000,
        max_iter_transmtglasso=1000
    )

    model.model_selction(method='BIC')
    cv_error[k] = prediction_error(model.precision_matrix_target, test_data)

    print(f"Fold {k + 1} | CV prediction error: {cv_error[k]:.3f}")

print(f"\nAverage CV prediction error (Trans-GLasso): {cv_error.mean():.3f}")

os.makedirs('./result/', exist_ok=True)
np.save(f'./result/{tissue_name}_cv_error_transglasso.npy', cv_error)

# ---------------------- Final Estimation ---------------------- #
n_target = target_data.shape[0]

penal_param_dtrace_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
penal_param_dtrace_list *= np.sqrt(np.log(d) / min(n_target, np.min(n_source)))

penal_param_trans_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01, 0.005])
penal_param_trans_list *= np.sqrt(np.log(d) / (n_target + n_source.sum()))

model = transglasso.TransGLassoMS(
    target_data=target_data,
    source_data=source_data_list,
    penal_param_dtrace_list=penal_param_dtrace_list,
    penal_param_transmtglasso_list=penal_param_trans_list
)

model.model_selction(method='BIC')
np.save(f'./result/{tissue_name}_precision_transglasso.npy', model.precision_matrix_target)
