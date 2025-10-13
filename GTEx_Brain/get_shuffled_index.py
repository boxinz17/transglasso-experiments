"""
get_shuffled_index.py

This script generates a fixed random permutation of sample indices for each GTEx brain tissue,
based on a fixed seed (111). The shuffled indices are used to evaluate prediction error 
with randomized sample orderings.

It saves the shuffled indices to:
  - ./shuffled_index/shuffled_index_<tissue>.npy (int)
  - ./shuffled_index/shuffled_index_<tissue>_R.npy (float, for R compatibility)
"""

import os
import numpy as np

# ---------------------- Tissue List ---------------------- #
tissue_name_list = [
    'brain_amygdala', 'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia',
    'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex',
    'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus',
    'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia',
    'brain_spinal_cord_cervical_c-1', 'brain_substantia_nigra'
]

# ---------------------- RNG and Output Dir ---------------------- #
rng = np.random.default_rng(seed=111)
os.makedirs('./shuffled_index', exist_ok=True)

# ---------------------- Shuffle and Save ---------------------- #
for tissue in tissue_name_list:
    data = np.load(f'./processed_data/{tissue}.npy')
    n_samples = data.shape[0]

    shuffled_index = np.arange(n_samples)
    rng.shuffle(shuffled_index)

    np.save(f'./shuffled_index/shuffled_index_{tissue}.npy', shuffled_index)
    np.save(f'./shuffled_index/shuffled_index_{tissue}_R.npy', shuffled_index.astype(float))
