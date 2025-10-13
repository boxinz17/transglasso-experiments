"""
run_simulation_glasso_unknownA.py

This script performs the Graphical Lasso procedure under the "unknown A" setting:
    - Step 1: Fit Graphical Lasso using only the target data
    - Step 2: Fit Graphical Lasso using the pooled data (target + sources)

USAGE:
    python run_simulation_glasso_unknownA.py <model_id> <KA_true> <i_rand>

ARGUMENTS:
    model_id   : Integer in {0, 1, 2}, corresponding to model1, model2, or model3
    KA_true    : Number of truly informative sources used when generating the data
    i_rand     : Index into rd_seed_array.npy (integer from 0 to 29)

EXAMPLE:
    python run_simulation_glasso_unknownA.py 1 4 12

OUTPUT:
    - Console output of Frobenius errors
    - Result dictionary saved as a .pickle file in ./result/<model_name>/
"""

import sys
import os
import numpy as np
import pickle
import time
from sklearn.covariance import GraphicalLassoCV

if __name__ == "__main__":
    model_map = {0: 'model1', 1: 'model2', 2: 'model3'}
    target_sample_sizes = {'model1': 500, 'model2': 750, 'model3': 100}
    source_sample_sizes = {'model1': 1500, 'model2': 2500, 'model3': 500}

    # ---------------------------- Parse Inputs ---------------------------- #
    model_id = int(sys.argv[1])
    KA = int(sys.argv[2])
    i_rand = int(sys.argv[3])

    model_name = model_map[model_id]
    n_target = target_sample_sizes[model_name]
    n_source = source_sample_sizes[model_name]
    alg_name = 'glasso'
    exp_name = 'unknownA'

    # ---------------------------- Load Random Seed ---------------------------- #
    rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
    rng = np.random.default_rng(seed=rd_seed_array[i_rand])

    print(f"\nRunning Graphical Lasso for {model_name} | KA: {KA} | Seed: {rd_seed_array[i_rand]}\n")

    # ---------------------------- Load Model ---------------------------- #
    with open(f"./models/simulation_unknownA_{model_name}_dense.pickle", "rb") as f:
        prec_dense = pickle.load(f)
    with open(f"./models/simulation_unknownA_{model_name}_sparse.pickle", "rb") as f:
        prec_sparse = pickle.load(f)

    prec_matix_array = prec_dense.copy()
    prec_matix_array[0, :, :] = prec_sparse[0, :, :].copy()
    for k in range(KA):
        prec_matix_array[k+1, :, :] = prec_sparse[k+1, :, :].copy()

    K = prec_matix_array.shape[0] - 1
    d = prec_matix_array.shape[1]

    # ---------------------------- Load Data ---------------------------- #
    data_path = f'./simulation_data/{model_name}/{model_name}_{exp_name}_KA={KA}_seed={rd_seed_array[i_rand]}.npy'
    simulation_data = np.load(data_path)
    target_data = simulation_data[:n_target, :]
    source_data = [simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source, :] for k in range(K)]

    simulation_result = {}

    # -------------------- Target-Only Graphical Lasso -------------------- #
    print("==================== Target-Only Graphical Lasso ====================")
    start_time = time.time()
    glassocv = GraphicalLassoCV()
    glassocv.fit(target_data)
    end_time = time.time()

    frob = np.linalg.norm(glassocv.precision_ - prec_matix_array[0])
    frob_rela = frob / np.linalg.norm(prec_matix_array[0])
    time_used = end_time - start_time

    simulation_result['target-frob'] = frob
    simulation_result['target-frob-relative'] = frob_rela
    simulation_result['target-time'] = time_used

    print(f"Frobenius norm error       : {frob:.4f}")
    print(f"Relative Frobenius error   : {frob_rela:.4f}")
    print(f"Time used (s)              : {time_used:.2f}\n")

    # -------------------- Pooled Graphical Lasso -------------------- #
    print("==================== Pooled Graphical Lasso ====================")
    data = np.vstack([target_data] + source_data)

    start_time = time.time()
    glassocv = GraphicalLassoCV()
    glassocv.fit(data)
    end_time = time.time()

    frob = np.linalg.norm(glassocv.precision_ - prec_matix_array[0])
    frob_rela = frob / np.linalg.norm(prec_matix_array[0])
    time_used = end_time - start_time

    simulation_result['pooled-frob'] = frob
    simulation_result['pooled-frob-relative'] = frob_rela
    simulation_result['pooled-time'] = time_used

    print(f"Frobenius norm error       : {frob:.4f}")
    print(f"Relative Frobenius error   : {frob_rela:.4f}")
    print(f"Time used (s)              : {time_used:.2f}\n")

    # ---------------------------- Save Result ---------------------------- #
    result_dir = f'./result/{model_name}/'
    os.makedirs(result_dir, exist_ok=True)
    result_name = f'{result_dir}{alg_name}_{model_name}_{exp_name}_KA={KA}_seed={rd_seed_array[i_rand]}.pickle'
    with open(result_name, 'wb') as f:
        pickle.dump(simulation_result, f)
