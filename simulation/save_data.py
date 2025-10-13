"""
save_data.py

This script loops through model1 to model4 and generates synthetic data for Experiments 1 to 4.
Informative messages are printed throughout to track progress.
"""

import numpy as np
import pickle
import os

model_names = ['model1', 'model2', 'model3', 'model4']

exp1_target_list = {
    'model1': [150, 300, 500, 750, 1000, 1200],
    'model2': [150, 300, 500, 750, 1000, 1200],
    'model3': [100, 150, 200, 300, 400, 500],
    'model4': [150, 300, 500, 750, 1000, 1200]
}
exp2_target_fixed = {
    'model1': 300,
    'model2': 750,
    'model3': 150,
    'model4': 300
}
exp2_source_list = [750, 1000, 1500, 2000, 2500]
exp3_h_to_ntarget = {
    'model1': {10:70, 20:150, 30:300, 40:600, 50:1200},
    'model2': {20:100, 30:200, 40:300, 50:500, 60:800, 70:1000, 80:1200},
    'model3': {20:15, 30:30, 40:80, 50:300, 60:1000},
    'model4': {10:70, 20:150, 30:300, 40:600, 50:1200}
}
exp4_target_fixed = {
    'model1': 300,
    'model2': 750,
    'model3': 150,
    'model4': 300
}
exp4_source_fixed = {
    'model1': 1000,
    'model2': 2000,
    'model3': 1000,
    'model4': 1000
}

rd_seed_array = np.load('./rd_seed_array.npy').astype(int)

for model_name in model_names:
    print(f"\n====================== Generating for {model_name} ======================")

    # Save Theta0 for this model
    base_model_path = f"./models/simulation_{model_name}.pickle"
    if os.path.exists(base_model_path):
        prec_matix_array = pickle.load(open(base_model_path, 'rb'))
        np.save(f'./models/Theta0_{model_name}.npy', prec_matix_array[0, :, :])

    # ---------------------- Experiment 1 ---------------------- #
    print(f"\n[Exp1] Generating data for {model_name} ...")
    n_source = 1000 if model_name != 'model2' else 2000
    for n_target in exp1_target_list[model_name]:
        for i_rand in range(30):
            rng = np.random.default_rng(seed=rd_seed_array[i_rand])
            model_path = f"./models/simulation_{model_name}.pickle"
            prec_matix_array = pickle.load(open(model_path, 'rb'))
            d = prec_matix_array.shape[1]
            K = prec_matix_array.shape[0] - 1
            simulation_data = np.zeros((n_target + K * n_source, d))
            simulation_data[:n_target] = rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[0]), size=n_target)
            for k in range(K):
                simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source] = \
                    rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[k + 1]), size=n_source)
            os.makedirs(f"./simulation_data/{model_name}/exp1/", exist_ok=True)
            np.save(f"./simulation_data/{model_name}/exp1/simulation_data_ntarget={n_target}_irand={i_rand}.npy", simulation_data)

    # ---------------------- Experiment 2 ---------------------- #
    print(f"\n[Exp2] Generating data for {model_name} ...")
    n_target = exp2_target_fixed[model_name]
    for n_source in exp2_source_list:
        for i_rand in range(30):
            rng = np.random.default_rng(seed=rd_seed_array[i_rand])
            model_path = f"./models/simulation_{model_name}.pickle"
            prec_matix_array = pickle.load(open(model_path, 'rb'))
            d = prec_matix_array.shape[1]
            K = prec_matix_array.shape[0] - 1
            simulation_data = np.zeros((n_target + K * n_source, d))
            simulation_data[:n_target] = rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[0]), size=n_target)
            for k in range(K):
                simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source] = \
                    rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[k + 1]), size=n_source)
            os.makedirs(f"./simulation_data/{model_name}/exp2/", exist_ok=True)
            np.save(f"./simulation_data/{model_name}/exp2/simulation_data_nsource={n_source}_irand={i_rand}.npy", simulation_data)

    # ---------------------- Experiment 3 ---------------------- #
    print(f"\n[Exp3] Generating data for {model_name} ...")
    for h, n_target in exp3_h_to_ntarget[model_name].items():
        n_source = 3 * n_target if model_name != 'model3' else 4 * n_target

        # Load and save the simulation model
        model_path = f"./models/simulation_{model_name}_h={h}.pickle"
        with open(model_path, "rb") as f:
            prec_matix_array = pickle.load(f)
        np.save(f'./models/Theta0_{model_name}_h={h}.npy', prec_matix_array[0, :, :])

        for i_rand in range(30):
            rng = np.random.default_rng(seed=rd_seed_array[i_rand])
            d = prec_matix_array.shape[1]
            K = prec_matix_array.shape[0] - 1
            simulation_data = np.zeros((n_target + K * n_source, d))
            simulation_data[:n_target] = rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[0]), size=n_target)
            for k in range(K):
                simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source] = \
                    rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[k + 1]), size=n_source)
            os.makedirs(f"./simulation_data/{model_name}/exp3/", exist_ok=True)
            np.save(f"./simulation_data/{model_name}/exp3/simulation_data_h={h}_irand={i_rand}.npy", simulation_data)

    # ---------------------- Experiment 4 ---------------------- #
    print(f"\n[Exp4] Generating data for {model_name} ...")
    n_target = exp4_target_fixed[model_name]
    n_source = exp4_source_fixed[model_name]
    h_list = exp3_h_to_ntarget[model_name].keys()
    for h in h_list:
        for i_rand in range(30):
            rng = np.random.default_rng(seed=rd_seed_array[i_rand])
            model_path = f"./models/simulation_{model_name}_h={h}.pickle"
            prec_matix_array = pickle.load(open(model_path, 'rb'))
            d = prec_matix_array.shape[1]
            K = prec_matix_array.shape[0] - 1
            simulation_data = np.zeros((n_target + K * n_source, d))
            simulation_data[:n_target] = rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[0]), size=n_target)
            for k in range(K):
                simulation_data[n_target + k * n_source: n_target + (k + 1) * n_source] = \
                    rng.multivariate_normal(np.zeros(d), np.linalg.inv(prec_matix_array[k + 1]), size=n_source)
            os.makedirs(f"./simulation_data/{model_name}/exp4/", exist_ok=True)
            np.save(f"./simulation_data/{model_name}/exp4/simulation_data_h={h}_irand={i_rand}.npy", simulation_data)

print("\nAll data generation completed.")