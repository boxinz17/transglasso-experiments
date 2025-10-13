"""
run_assump_compare.py

This script computes the divergence-based distance measure (h_D) between a target and multiple
source precision matrices across varying sparsity levels of the unique components. The metric
is based on the divergence formulation proposed in Li et al. (2023), evaluated under three
structural models (model1, model2, model3).

Results are saved as pickle files under ./result/.

USAGE:
    python run_assump_compare.py <ord>

ARGUMENTS:
    ord : Non-negative float representing the order of the L_p norm used for divergence computation.

EXAMPLE:
    python run_assump_compare.py 1
"""

import sys
import numpy as np
import pickle
from tqdm import tqdm
from transglasso import divergence
from model_setup_functions import model1_generate, model2_generate, model3_generate

# ----------------------- Parse Command-Line Argument ----------------------- #
if len(sys.argv) != 2:
    print("Usage: python run_assump_compare.py <ord>")
    print("Example: python run_assump_compare.py 1")
    sys.exit(1)

try:
    ord = float(sys.argv[1])
    if ord < 0:
        raise ValueError
except ValueError:
    print("Error: <ord> must be a non-negative float (e.g., 1.0, 2.0, etc.).")
    sys.exit(1)

# ----------------------- Experiment Configuration ----------------------- #
d = 100           # dimension of the precision matrices
K = 5             # number of source domains
n_rep = 100       # number of repetitions for each (model, h) setting

# Define sparsity levels for each model
dict_model_h = {
    'model1': [0, 20, 40, 60, 80, 100, 120],
    'model2': [0, 20, 40, 60, 80, 100, 120],
    'model3': [0, 20, 40, 60, 80, 100, 120]
}

# ----------------------- Main Experiment Loop ----------------------- #
for model_name in tqdm(dict_model_h, desc="Running models"):
    h_list = dict_model_h[model_name]
    dvg_distances = np.zeros((len(h_list), n_rep))

    for i, h in enumerate(h_list):
        for j in range(n_rep):
            if model_name == 'model1':
                precision_array = model1_generate(h, d, K, seed=j)
            elif model_name == 'model2':
                precision_array = model2_generate(h, d, K, seed=j)
            elif model_name == 'model3':
                precision_array = model3_generate(h, d, K, seed=j)

            dvg = divergence.Divergence(
                target_prec=precision_array[0],
                source_precs=precision_array[1:],
                ord=ord
            )
            dvg_distances[i, j] = dvg.divg_dist

    # Save results
    result_dict = {'h': np.array(h_list), 'divergence': dvg_distances}
    output_path = f"./result/compare_result_{model_name}_ord={ord}.pickle"
    with open(output_path, 'wb') as f:
        pickle.dump(result_dict, f)
