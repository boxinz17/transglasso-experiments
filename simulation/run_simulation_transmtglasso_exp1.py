"""
run_simulation_transmtglasso_exp1.py

This script runs Experiment 1 of the Trans-MT-GLasso simulation suite.
In this experiment, the target sample size is varied, while the source sample size is fixed for each model.

USAGE:
    python run_simulation_transmtglasso_exp1.py <model_id> <n_target> <i_rand>

ARGUMENTS:
    model_id   : Integer in {0, 1, 2}, selects model1–model3
    n_target   : Target sample size (integer)
    i_rand     : Index into rd_seed_array.pickle (integer from 0 to 29)

EXAMPLE:
    python run_simulation_transmtglasso_exp1.py 0 150 12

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
    n_target = int(sys.argv[2])
    i_rand = int(sys.argv[3])

    model_map = {0: 'model1', 1: 'model2', 2: 'model3'}
    source_sample_size = {0: 1000, 1: 2000, 2: 1000}

    model_name = model_map[model_id]
    n_source = source_sample_size[model_id]
    alg_name = 'transmtglasso'
    exp_name = 'exp1'

    print(f"Running model: {model_name}")
    print(f"Target sample size: {n_target}")
    print(f"Source sample size: {n_source}")

    # Load random seed
    rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
    rng = np.random.default_rng(seed=rd_seed_array[i_rand])
    print("Random seed: {}".format(rd_seed_array[i_rand]))

    # Load simulation model
    with open(f"./models/simulation_{model_name}.pickle", "rb") as f:
        prec_matix_array = pickle.load(f)

    # Setup directories and filenames
    log_dir = f'./log/{model_name}/'
    result_dir = f'./result/{model_name}/'
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    log_name = f'{log_dir}{alg_name}_{model_name}_{exp_name}_ntarget={n_target}_seed={rd_seed_array[i_rand]}.txt'
    result_name = f'{result_dir}{alg_name}_{model_name}_{exp_name}_ntarget={n_target}_seed={rd_seed_array[i_rand]}.pickle'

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
