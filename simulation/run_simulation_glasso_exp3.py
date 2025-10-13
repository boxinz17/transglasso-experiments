"""
run_simulation_glasso_exp3.py

This script runs Experiment 3 of the Graphical Lasso simulation suite.
In this experiment, the sparsity level `h` changes simultaneously with the target sample size and source sample size.

USAGE:
    python run_simulation_glasso_exp3.py <model_id> <h> <i_rand>

ARGUMENTS:
    model_id   : Integer in {0, 1, 2, 3}, selects model1–model4
    h          : Sparsity level of the differential components (integer)
    i_rand     : Index into rd_seed_array.npy (integer from 0 to 29)

EXAMPLE:
    python run_simulation_glasso_exp3.py 2 30 7

OUTPUT:
    - Logs saved to ./log/<model_name>/
    - Results saved to ./result/<model_name>/
"""

import sys
import os
import numpy as np
import pickle
import time
from sklearn.covariance import GraphicalLassoCV

if __name__ == "__main__":
    # ---------------------------- Parse Inputs ---------------------------- #
    model_id = int(sys.argv[1])
    h = int(sys.argv[2])
    i_rand = int(sys.argv[3])

    model_map = {0: 'model1', 1: 'model2', 2: 'model3', 3: 'model4'}
    model_name = model_map[model_id]
    alg_name = 'glasso'
    exp_name = 'exp3'

    h_to_ntarget_map = {
        'model1': {10: 70, 20: 150, 30: 300, 40: 600, 50: 1200},
        'model2': {20: 100, 30: 200, 40: 300, 50: 500, 60: 800, 70: 1000, 80: 1200},
        'model3': {20: 15, 30: 30, 40: 80, 50: 300, 60: 1000},
        'model4': {10: 70, 20: 150, 30: 300, 40: 600, 50: 1200},
    }
    n_target = h_to_ntarget_map[model_name][h]
    n_source = 3 * n_target if model_name != 'model3' else 4 * n_target

    print(f"Running model: {model_name}")
    print(f"Sparsity level h: {h}")
    print(f"Target sample size: {n_target}")
    print(f"Source sample size: {n_source}")

    # ---------------------------- Load Random Seed ---------------------------- #
    rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
    print("Random seed: {}".format(rd_seed_array[i_rand]))
    rng = np.random.default_rng(seed=rd_seed_array[i_rand])

    # ---------------------------- Load Model ---------------------------- #
    with open(f"./models/simulation_{model_name}_h={h}.pickle", "rb") as f:
        prec_matix_array = pickle.load(f)

    # ---------------------------- Setup Paths ---------------------------- #
    log_dir = f'./log/{model_name}/'
    result_dir = f'./result/{model_name}/'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    log_name = f'{log_dir}{alg_name}_{model_name}_{exp_name}_h={h}_seed={rd_seed_array[i_rand]}.txt'
    result_name = f'{result_dir}{alg_name}_{model_name}_{exp_name}_h={h}_seed={rd_seed_array[i_rand]}.pickle'

    # ---------------------------- Generate Data ---------------------------- #
    K = prec_matix_array.shape[0] - 1
    d = prec_matix_array.shape[1]

    target_data = rng.multivariate_normal(mean=np.zeros(d), cov=np.linalg.inv(prec_matix_array[0]), size=n_target)
    source_data = [rng.multivariate_normal(mean=np.zeros(d), cov=np.linalg.inv(prec_matix_array[k+1]), size=n_source) for k in range(K)]

    simulation_result = {}

    # -------------------- Graphical Lasso on Target Only -------------------- #
    print("\n==================== Target-Only Graphical Lasso ====================")
    print("Fit Graphical Lasso with only target samples")
    with open(log_name, "w") as f:
        f.write("Fit Graphical Lasso with only target samples\n")

    start_time = time.time()
    glassocv = GraphicalLassoCV()
    glassocv.fit(target_data)
    end_time = time.time()

    frob_err = np.linalg.norm(glassocv.precision_ - prec_matix_array[0])
    frob_err_rela = frob_err / np.linalg.norm(prec_matix_array[0])
    time_used = end_time - start_time

    print("Frobenius norm error       : {:.4f}".format(frob_err))
    print("Relative Frobenius error   : {:.4f}".format(frob_err_rela))
    print("Time used (s)              : {:.2f}".format(time_used))

    with open(log_name, "a") as f:
        f.write(f"Regularization parameter: {glassocv.alpha_} | Frobenius norm error: {frob_err:.3f}\n")
        f.write(f"Regularization parameter: {glassocv.alpha_} | Relative Frobenius norm error: {frob_err_rela:.3f}\n")
        f.write(f"Time used: {time_used:.3f}(s)\n\n")

    simulation_result['target-frob'] = frob_err
    simulation_result['target-frob-relative'] = frob_err_rela
    simulation_result['target-time'] = time_used

    # -------------------- Graphical Lasso on Pooled Data -------------------- #
    print("\n==================== Pooled Graphical Lasso ====================")
    print("Fit Graphical Lasso with pooled samples")
    with open(log_name, "a") as f:
        f.write("Fit Graphical Lasso with pooled samples\n")

    data = np.vstack([target_data] + source_data)

    start_time = time.time()
    glassocv = GraphicalLassoCV()
    glassocv.fit(data)
    end_time = time.time()

    frob_err = np.linalg.norm(glassocv.precision_ - prec_matix_array[0])
    frob_err_rela = frob_err / np.linalg.norm(prec_matix_array[0])
    time_used = end_time - start_time

    print("Frobenius norm error       : {:.4f}".format(frob_err))
    print("Relative Frobenius error   : {:.4f}".format(frob_err_rela))
    print("Time used (s)              : {:.2f}".format(time_used))

    with open(log_name, "a") as f:
        f.write(f"Regularization parameter: {glassocv.alpha_} | Frobenius norm error: {frob_err:.3f}\n")
        f.write(f"Regularization parameter: {glassocv.alpha_} | Relative Frobenius norm error: {frob_err_rela:.3f}\n")
        f.write(f"Time used: {time_used:.3f}(s)\n")

    simulation_result['pooled-frob'] = frob_err
    simulation_result['pooled-frob-relative'] = frob_err_rela
    simulation_result['pooled-time'] = time_used

    # ---------------------------- Save Results ---------------------------- #
    with open(result_name, 'wb') as f:
        pickle.dump(simulation_result, f)
