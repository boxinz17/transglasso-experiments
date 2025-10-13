"""
run_simulation_transmtglasso_exp3.py

This script runs Experiment 3 of the Trans-MT-GLasso simulation suite.
In this experiment, the sparsity level is varied, and for each level h, target and source sample sizes are chosen accordingly.

USAGE:
    python run_simulation_transmtglasso_exp3.py <model_id> <h> <i_rand>

ARGUMENTS:
    model_id   : Integer in {0, 1, 2}, selects model1–model3
    h          : Sparsity level (integer, used to select simulation and determine n_target)
    i_rand     : Index into rd_seed_array.npy (integer from 0 to 29)

EXAMPLE:
    python run_simulation_transmtglasso_exp3.py 0 10 17

OUTPUT:
    - Logs saved to ./log/<model_name>/
    - Results saved to ./result/<model_name>/
"""

import sys
import os
import numpy as np
import pickle
import time
from transglasso import transglasso

if __name__ == "__main__":
    # Parse command-line arguments
    model_id = int(sys.argv[1])
    h = int(sys.argv[2])
    i_rand = int(sys.argv[3])

    model_map = {0: 'model1', 1: 'model2', 2: 'model3'}
    model_name = model_map[model_id]

    # Target and source sample size by sparsity level and model
    h_to_ntarget_map = {
        'model1': {10: 70, 20: 150, 30: 300, 40: 600, 50: 1200},
        'model2': {20: 100, 30: 200, 40: 300, 50: 500, 60: 800, 70: 1000, 80: 1200},
        'model3': {20: 15, 30: 30, 40: 80, 50: 300, 60: 1000},
    }
    n_target = h_to_ntarget_map[model_name][h]
    n_source = 3 * n_target if model_name != 'model3' else 4 * n_target

    alg_name = 'transmtglasso'
    exp_name = 'exp3'

    print(f"Running model: {model_name}")
    print(f"Sparsity level h: {h}")
    print(f"Target sample size: {n_target}")
    print(f"Source sample size: {n_source}")

    # Load random seed
    rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
    rng = np.random.default_rng(seed=rd_seed_array[i_rand])
    print("Random seed: {}".format(rd_seed_array[i_rand]))

    # Load simulation model
    with open(f"./models/simulation_{model_name}_h={h}.pickle", "rb") as f:
        prec_matix_array = pickle.load(f)

    # Setup directories and filenames
    log_dir = f'./log/{model_name}/'
    result_dir = f'./result/{model_name}/'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    log_name = f'{log_dir}{alg_name}_{model_name}_{exp_name}_h={h}_seed={rd_seed_array[i_rand]}.txt'
    result_name = f'{result_dir}{alg_name}_{model_name}_{exp_name}_h={h}_seed={rd_seed_array[i_rand]}.pickle'

    # Generate synthetic data
    K = prec_matix_array.shape[0] - 1
    d = prec_matix_array.shape[1]

    target_data = rng.multivariate_normal(mean=np.zeros(d), cov=np.linalg.inv(prec_matix_array[0, :, :]), size=n_target)
    source_data = [
        rng.multivariate_normal(mean=np.zeros(d), cov=np.linalg.inv(prec_matix_array[k+1, :, :]), size=n_source)
        for k in range(K)
    ]

    # Define hyperparameter grids
    penal_param_dtrace_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
    penal_param_dtrace_list *= np.sqrt(np.log(d) / min(n_target, n_source))

    penal_param_transmtglasso_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01, 0.005])
    penal_param_transmtglasso_list *= np.sqrt(np.log(d) / (n_target + K * n_source))

    # Fit the model
    print("Training Trans-MT-GLasso with BIC model selection...")
    start_time = time.time()
    transglassoms = transglasso.TransGLassoMS(
        target_data=target_data,
        source_data=source_data,
        penal_param_dtrace_list=penal_param_dtrace_list,
        penal_param_transmtglasso_list=penal_param_transmtglasso_list
    )
    transglassoms.model_selction(method='BIC')
    end_time = time.time()

    # Evaluate performance
    frob_err = np.linalg.norm(transglassoms.precision_matrices_mt[0, :, :] - prec_matix_array[0, :, :])
    frob_err_rela = frob_err / np.linalg.norm(prec_matix_array[0, :, :])
    time_used = end_time - start_time

    simulation_result = {
        'frob': frob_err,
        'frob-relative': frob_err_rela,
        'time': time_used
    }

    # Write logs
    with open(log_name, "w") as f:
        f.writelines("transmtglasso with BIC model selection\n")
        f.writelines("Frobenius norm error: {:.3f}\n".format(frob_err))
        f.writelines("relative Frobenius norm error: {:.3f}\n".format(frob_err_rela))
        f.writelines("Total Time used: {:.3f}(s)\n".format(time_used))

    print("transmtglasso with BIC model selection\n")
    print("Frobenius norm error: {:.3f}".format(frob_err))
    print("relative Frobenius norm error: {:.3f}".format(frob_err_rela))
    print("Total Time used: {:.3f}(s)".format(time_used))

    # Save result
    with open(result_name, 'wb') as f:
        pickle.dump(simulation_result, f)
