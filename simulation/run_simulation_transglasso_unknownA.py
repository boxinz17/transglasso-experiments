"""
run_simulation_transglasso_unknownA.py

This script performs the full Trans-Glasso-CV pipeline under the "unknown A" setting:
    - Step 0: Estimate differential networks and rank source domains by sparsity
    - Step 1: Use M-fold cross-validation on the target data to select informative sources
    - Step 2: Fit the final precision matrix estimator using Trans-Glasso with selected sources

USAGE:
    python run_simulation_transglasso_unknownA.py <model_id> <KA_true> <i_rand>

ARGUMENTS:
    model_id   : Integer in {0, 1, 2}, corresponding to model1, model2, or model3
    KA_true    : Number of truly informative sources used when generating the data
    i_rand     : Index into the rd_seed_array to control reproducible simulation randomness (integer from 0 to 29)

EXAMPLE:
    python run_simulation_transglasso_unknownA.py 0 3 10

DEPENDENCIES:
    - transglasso package (with TransGLassoMS, DTraceBIC, prediction_error)
    - rd_seed_array.npy in current directory
    - model and simulation data saved under ./models/ and ./simulation_data/
    - sklearn, numpy, pickle

OUTPUT:
    - Console output of source ranking, CV selection, and final model error
    - Result dictionary saved as a .pickle file in ./result/<model_name>/
"""


import sys
import os
import numpy as np
import pickle
import transglasso
from transglasso import prediction_error, dtrace
from sklearn.covariance import GraphicalLassoCV
import time

# ------------------- Input -------------------
model_map = {0: 'model1', 1: 'model2', 2: 'model3'}
target_sample_sizes = {'model1': 500, 'model2': 750, 'model3': 100}
source_sample_sizes = {'model1': 1500, 'model2': 2500, 'model3': 500}

model_id = int(sys.argv[1])  # 0 for model1, 1 for model2, 2 for model3
KA = int(sys.argv[2])  # true number of informative sources
i_rand = int(sys.argv[3])  # index for the random seed

model_name = model_map[model_id]
n_target = target_sample_sizes[model_name]
n_source = source_sample_sizes[model_name]

alg_name = 'transglasso'
exp_name = 'unknownA'

# ------------------- Setup -------------------
rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
rng = np.random.default_rng(seed=rd_seed_array[i_rand])

print(f"\nRunning Trans-Glasso-CV for {model_name} | KA: {KA} | Seed: {rd_seed_array[i_rand]}\n")

# Load model
with open(f"./models/simulation_unknownA_{model_name}_dense.pickle", "rb") as f:
    prec_dense = pickle.load(f)
with open(f"./models/simulation_unknownA_{model_name}_sparse.pickle", "rb") as f:
    prec_sparse = pickle.load(f)

prec_matrix_array = prec_dense.copy()
prec_matrix_array[0, :, :] = prec_sparse[0, :, :].copy()
for k in range(KA):
    prec_matrix_array[k+1, :, :] = prec_sparse[k+1, :, :].copy()

K = prec_matrix_array.shape[0] - 1
d = prec_matrix_array.shape[1]

# Load data
data_path = f'./simulation_data/{model_name}/{exp_name}/{model_name}_{exp_name}_KA={KA}_seed={rd_seed_array[i_rand]}.npy'
simulation_data = np.load(data_path)
target_data = simulation_data[:n_target]
source_data = [simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source] for k in range(K)]

# ------------------- Step 0: Rank Sources -------------------
print("\n--- Step 0: Ranking sources by sparsity of estimated differential networks ---")
penal_param_dtrace_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
penal_param_dtrace_list *= np.sqrt(np.log(d) / min(n_target, n_source))

sparse_level_diff_networks = np.zeros(K)
for k in range(K):
    print(f"Estimating differential network for source {k} ...")
    dtrace_bic = dtrace.DTraceBIC(target_data=target_data, source_data=source_data[k], penal_param_list=penal_param_dtrace_list)
    dtrace_bic.bic()
    sparsity_level = (np.abs(dtrace_bic.best_model) > 0).sum()
    sparse_level_diff_networks[k] = sparsity_level
    print(f"Source {k} estimated sparsity level: {sparsity_level}")

order_source = np.argsort(sparse_level_diff_networks)
print("\nRanked source indices by increasing sparsity:")
print(order_source.tolist())

# ------------------- Step 1: Cross-Validation -------------------
print("\n--- Step 1: Cross-Validation for selecting informative sources ---")
n_fold = 5
cv_error = np.zeros((K+1, n_fold))

# Create CV splits
shuffled_index = np.arange(n_target)
rng.shuffle(shuffled_index)
cut_points = np.linspace(0, n_target, n_fold + 1, dtype=int)
splits = [shuffled_index[cut_points[i]:cut_points[i+1]] for i in range(n_fold)]

# Loop over possible KA values (number of selected sources)
for kA_chosen in range(K + 1):
    print(f"\nEvaluating CV error with top {kA_chosen} source(s) ...")
    sources_used = [source_data[i] for i in order_source[:kA_chosen]]

    for k_fold in range(n_fold):
        val_idx = splits[k_fold]
        train_idx = np.hstack([splits[i] for i in range(n_fold) if i != k_fold])
        train_data = target_data[train_idx]
        val_data = target_data[val_idx]

        print(f"  Fold {k_fold + 1}/{n_fold} (train size: {len(train_data)}, val size: {len(val_data)})")

        if kA_chosen == 0:
            print("    No sources used. Fitting Graphical Lasso on target data.")
            glasso = GraphicalLassoCV()
            glasso.fit(train_data)
            prec_est = glasso.precision_
        else:
            print(f"    Using {kA_chosen} source(s): {order_source[:kA_chosen].tolist()}")
            penal_dtrace_scaled = penal_param_dtrace_list * np.sqrt(min(n_target, n_source) / len(train_data))
            penal_param_transmtglasso_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01, 0.005])
            penal_param_transmtglasso_list *= np.sqrt(np.log(d) / (len(train_data) + kA_chosen * n_source))

            model = transglasso.TransGLassoMS(
                target_data=train_data,
                source_data=sources_used,
                penal_param_dtrace_list=penal_dtrace_scaled,
                penal_param_transmtglasso_list=penal_param_transmtglasso_list
            )
            model.model_selction(method='BIC')
            prec_est = model.precision_matrix_target

        error = prediction_error(prec_est, val_data)
        cv_error[kA_chosen, k_fold] = error
        print(f"    CV error for fold {k_fold + 1}: {error:.4f}")

# Summarize
cv_means = cv_error.mean(axis=1)
KA_best = np.argmin(cv_means)
print("\nSummary of average CV errors for each KA:")
for kA in range(K + 1):
    print(f"  KA = {kA:2d}: CV error = {cv_means[kA]:.4f}")
print(f"\nSelected KA* = {KA_best} with minimum CV error = {cv_means[KA_best]:.4f}")

# ------------------- Step 2: Final Estimation -------------------
print("\n--- Step 2: Final estimation using selected sources ---")

sources_final = [source_data[i] for i in order_source[:KA_best]]
print(f"Selected KA* = {KA_best}")
if KA_best == 0:
    print("No source used. Fitting Graphical Lasso on full target data.")
else:
    print(f"Using top {KA_best} source(s): {order_source[:KA_best].tolist()}")
    print("Fitting Trans-Glasso on target + selected sources.")

start_time = time.time()
if KA_best == 0:
    glasso = GraphicalLassoCV()
    glasso.fit(target_data)
    prec_final = glasso.precision_
else:
    penal_param_transmtglasso_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01, 0.005])
    penal_param_transmtglasso_list *= np.sqrt(np.log(d) / (n_target + KA_best * n_source))

    model = transglasso.TransGLassoMS(
        target_data=target_data,
        source_data=sources_final,
        penal_param_dtrace_list=penal_param_dtrace_list,
        penal_param_transmtglasso_list=penal_param_transmtglasso_list
    )
    model.model_selction(method='BIC')
    prec_final = model.precision_matrix_target
end_time = time.time()

# Compute evaluation metrics
frob = np.linalg.norm(prec_final - prec_matrix_array[0])
frob_rela = frob / np.linalg.norm(prec_matrix_array[0])

print("\nFinal model evaluation:")
print(f"  Frobenius norm error       = {frob:.4f}")
print(f"  Relative Frobenius error   = {frob_rela:.4f}")
print(f"  Total estimation time (s)  = {end_time - start_time:.2f}")

# ------------------- Save Results -------------------
os.makedirs(f'./result/{model_name}/', exist_ok=True)
result = {
    'KA_true': KA,
    'KA_selected': KA_best,
    'selected_sources': list(order_source[:KA_best]),
    'cv_error': cv_error,
    'frob': frob,
    'frob-relative': frob_rela,
    'time': end_time - start_time
}
result_path = f'./result/{model_name}/{alg_name}_{model_name}_{exp_name}_KA={KA}_seed={rd_seed_array[i_rand]}.pickle'
with open(result_path, 'wb') as f:
    pickle.dump(result, f)
