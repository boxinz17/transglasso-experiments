"""
save_data_unknownA.py

This script generates synthetic datasets for evaluating Trans-Glasso-CV under the "unknown A" setting.
It loops through model1, model2, and model3 and creates synthetic samples
according to the assumed informative set size KA and multiple random seeds.

Each dataset includes:
    - A fixed number of target samples
    - K source datasets of equal size, generated from distinct source distributions
    - The true informative sources (KA) are made structurally similar to the target

USAGE:
    Simply run the script without arguments:

        python save_data_unknownA.py

REQUIREMENTS:
    - The script reads precision matrices from:
        models/simulation_unknownA_<model_name>_dense.pickle
        models/simulation_unknownA_<model_name>_sparse.pickle
    - It also requires:
        rd_seed_array.npy    # array of random seeds

OUTPUT:
    - Data files are saved to simulation_data/<model_name>/<model_name>_unknownA_KA=<KA>_seed=<seed>.npy
    - Each file contains an array of shape (n_target + K * n_source, d)

"""

import numpy as np
import pickle
import os

# Model setup
model_map = {0: 'model1', 1: 'model2', 2: 'model3'}
target_sizes = {'model1': 500, 'model2': 750, 'model3': 100}
source_sizes = {'model1': 1500, 'model2': 2500, 'model3': 500}
exp_name = 'unknownA'

# Load random seed array
rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
n_rep = len(rd_seed_array)

# Loop over all models
for model_id in [0, 1, 2]:
    model_name = model_map[model_id]
    n_target = target_sizes[model_name]
    n_source = source_sizes[model_name]

    # Load dense and sparse precision matrices
    with open(f"models/simulation_unknownA_{model_name}_dense.pickle", "rb") as f:
        prec_matix_array_dense = pickle.load(f)
    with open(f"models/simulation_unknownA_{model_name}_sparse.pickle", "rb") as f:
        prec_matix_array_sparse = pickle.load(f)

    K = prec_matix_array_dense.shape[0] - 1  # number of sources
    d = prec_matix_array_dense.shape[1]      # dimension

    # Ensure output directory exists
    os.makedirs(f'simulation_data/{model_name}/{exp_name}', exist_ok=True)

    for KA in range(K + 1):
        # Initialize with dense matrices
        prec_matix_array = prec_matix_array_dense.copy()

        # Overwrite target and top-KA source blocks with sparse versions
        prec_matix_array[0, :, :] = prec_matix_array_sparse[0, :, :].copy()
        for k in range(KA):
            prec_matix_array[k+1, :, :] = prec_matix_array_sparse[k+1, :, :].copy()

        # Generate data for each random seed
        for i_rand in range(n_rep):
            rng = np.random.default_rng(seed=rd_seed_array[i_rand])
            simulation_data = np.zeros((n_target + K * n_source, d))

            # Generate target data
            simulation_data[:n_target, :] = rng.multivariate_normal(
                mean=np.zeros(d),
                cov=np.linalg.inv(prec_matix_array[0, :, :]),
                size=n_target
            )

            # Generate source data
            for k in range(K):
                simulation_data[n_target + k * n_source : n_target + (k + 1) * n_source, :] = rng.multivariate_normal(
                    mean=np.zeros(d),
                    cov=np.linalg.inv(prec_matix_array[k + 1, :, :]),
                    size=n_source
                )

            # Save
            save_path = f'simulation_data/{model_name}/{exp_name}/{model_name}_{exp_name}_KA={KA}_seed={rd_seed_array[i_rand]}.npy'
            np.save(save_path, simulation_data)

            # Log
            print("\n")
            print(f"Model: {model_name}")
            print(f"KA: {KA}")
            print(f"Random seed: {rd_seed_array[i_rand]}")
            print(f"Target n: {n_target}, Source n: {n_source}")
            print(f"Saved to: {save_path}\n")

        del prec_matix_array
