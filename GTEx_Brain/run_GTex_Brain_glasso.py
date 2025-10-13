"""
run_GTex_Brain_glasso.py

This script evaluates the GLasso-Target and GLasso-Pooled baseline methods on the GTEx brain 
gene expression dataset. It uses 5-fold cross-validation to compute prediction error for both methods 
and saves the final estimated precision matrices from the full dataset.

USAGE:
    python run_GTex_Brain_glasso.py <i_tissue>
    where <i_tissue> is an integer in [0, 12] representing the target tissue index.

OUTPUT:
    - Cross-validation errors:
        ./result/<tissue>_cv_error_glasso_target.npy
        ./result/<tissue>_cv_error_glasso_pooled.npy
    - Final precision estimates:
        ./result/<tissue>_precision_glasso_target.npy
        ./result/<tissue>_precision_glasso_pooled.npy
"""

import sys
import os
import numpy as np
from transglasso import prediction_error
from sklearn.covariance import GraphicalLassoCV

# ---------------------- Parse Input ---------------------- #
i_tissue = int(sys.argv[1])
n_fold = 5

# ---------------------- Tissue List ---------------------- #
tissue_name_list = [
    'brain_amygdala', 'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia',
    'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex',
    'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus',
    'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia',
    'brain_spinal_cord_cervical_c-1', 'brain_substantia_nigra'
]

tissue_name = tissue_name_list[i_tissue]
print(f"\nMethod: GLasso")
print(f"Target tissue: {tissue_name}\n")

# ---------------------- Load Target and Source Data ---------------------- #
target_data = np.load(f'./processed_data/{tissue_name}.npy')

# Load and concatenate all other tissue data as source
source_data_list = [
    np.load(f'./processed_data/{name}.npy')
    for j, name in enumerate(tissue_name_list) if j != i_tissue
]
source_data = np.concatenate(source_data_list, axis=0)

# ---------------------- Load Shuffled Index ---------------------- #
shuffled_index = np.load(f'./shuffled_index/shuffled_index_{tissue_name}.npy')
cut_points = np.linspace(0, len(shuffled_index), n_fold + 1, dtype=int)
splitted_index = np.split(shuffled_index, cut_points[:-1])[1:]

# ---------------------- Cross-Validation ---------------------- #
cv_error_target = np.zeros(n_fold)
cv_error_pooled = np.zeros(n_fold)

for k in range(n_fold):
    print(f"\nStarting fold {k + 1} of {n_fold}...")

    test_idx = splitted_index[k]
    train_idx = np.concatenate([x for i, x in enumerate(splitted_index) if i != k])

    train_target = target_data[train_idx]
    test_target = target_data[test_idx]

    # ---- GLasso with target data only ---- #
    glasso = GraphicalLassoCV()
    glasso.fit(train_target)
    cv_error_target[k] = prediction_error(glasso.precision_, test_target)

    # ---- GLasso with pooled (target + source) data ---- #
    train_pooled = np.concatenate([train_target, source_data])
    glasso = GraphicalLassoCV()
    glasso.fit(train_pooled)
    cv_error_pooled[k] = prediction_error(glasso.precision_, test_target)

    print(f"Fold {k + 1} | GLasso-Target Error: {cv_error_target[k]:.3f} | GLasso-Pooled Error: {cv_error_pooled[k]:.3f}")

print(f"\nAverage CV error (GLasso-Target): {cv_error_target.mean():.3f}")
print(f"Average CV error (GLasso-Pooled): {cv_error_pooled.mean():.3f}")

# ---------------------- Save CV Results ---------------------- #
os.makedirs('./result/', exist_ok=True)
np.save(f'./result/{tissue_name}_cv_error_glasso_target.npy', cv_error_target)
np.save(f'./result/{tissue_name}_cv_error_glasso_pooled.npy', cv_error_pooled)

# ---------------------- Final Estimation ---------------------- #
# GLasso with full target data
glasso = GraphicalLassoCV()
glasso.fit(target_data)
np.save(f'./result/{tissue_name}_precision_glasso_target.npy', glasso.precision_)

# GLasso with full pooled data
glasso = GraphicalLassoCV()
glasso.fit(np.concatenate([target_data, source_data]))
np.save(f'./result/{tissue_name}_precision_glasso_pooled.npy', glasso.precision_)
