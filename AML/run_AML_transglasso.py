"""
run_AML_transglasso.py

This script runs the Trans-Glasso procedure for all AML subtypes (M0, M1, M2, M4),
treating each subtype in turn as the target and using the others as sources.

For each target subtype:
    - The precision matrix is estimated using Trans-Glasso.
    - A binary adjacency matrix is computed by thresholding the top 20 edges.

INPUT:
    - Processed subtype data located under './processed_data/' (see data_preprocessing.py).

OUTPUT:
    - Estimated precision matrix: './result_transglasso/subtype_<TARGET>_precision_matrix.npy'
    - Adjacency matrix (top 20 edges): './result_transglasso/subtype_<TARGET>_adjacency_matrix.npy'

USAGE:
    python run_AML_transglasso.py
"""

import numpy as np
import os
from transglasso import transglasso

# ----------------------- Configuration ----------------------- #
subtype_name_list = ['M0', 'M1', 'M2', 'M4']
os.makedirs('./result_transglasso/', exist_ok=True)

# Number of top edges to retain for adjacency matrix
n_edges = 20

# ----------------------- Main Loop ----------------------- #
for target_subtype in subtype_name_list:
    print("\n----------------------------------------------")
    print(f"Target Subtype: {target_subtype}")
    print("----------------------------------------------")

    # Load target data
    target_data = np.load(f'./processed_data/subtype_{target_subtype}.npy')
    d = target_data.shape[1]
    n_target = target_data.shape[0]

    # Load source data
    source_data_list = []
    n_source = []
    for subtype_name in subtype_name_list:
        if subtype_name != target_subtype:
            data = np.load(f'./processed_data/subtype_{subtype_name}.npy')
            source_data_list.append(data)
            n_source.append(data.shape[0])
    n_source = np.array(n_source)

    # ---------------- Hyperparameter Setup ---------------- #
    penal_param_dtrace_list = np.array([50.0, 10.0, 5.0, 1.0, 0.5, 0.1, 0.05])
    penal_param_dtrace_list *= np.sqrt(np.log(d) / min(n_target, np.min(n_source)))

    penal_param_transmtglasso_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
    penal_param_transmtglasso_list *= np.sqrt(np.log(d) / (n_target + n_source.sum()))

    # ---------------- Run Trans-Glasso ---------------- #
    model = transglasso.TransGLassoMS(
        target_data=target_data,
        source_data=source_data_list,
        penal_param_dtrace_list=penal_param_dtrace_list,
        penal_param_transmtglasso_list=penal_param_transmtglasso_list
    )
    model.model_selction(method='BIC')

    # ---------------- Save Precision Matrix ---------------- #
    precision_matrix = model.precision_matrix_target
    precision_path = f'./result_transglasso/subtype_{target_subtype}_precision_matrix.npy'
    np.save(precision_path, precision_matrix)
    print(f"Saved estimated precision matrix to {precision_path}")

    # ---------------- Construct Adjacency Matrix ---------------- #
    print(f"Constructing adjacency matrix with top {n_edges} edges...")
    v = (precision_matrix - np.diag(np.diag(precision_matrix))).flatten()
    threshold = np.sort(np.abs(v))[::-1][2 * n_edges - 1]

    adj_matrix = np.zeros((d, d))
    for i in range(d):
        for j in range(d):
            if i != j and abs(precision_matrix[i, j]) >= threshold:
                adj_matrix[i, j] = 1

    # Save adjacency matrix
    adj_path = f'./result_transglasso/subtype_{target_subtype}_adjacency_matrix.npy'
    np.save(adj_path, adj_matrix)
    print(f"Saved adjacency matrix to {adj_path}")
