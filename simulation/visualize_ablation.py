"""
visualize_ablation.py

This script visualizes the simulation results for the ablation study of Trans-Glasso,
comparing it with Trans-MT-Glasso, Trans-CLIME, and two Glasso baselines. It supports
visualization for three different models (model1 to model3), each with four experiments
(exp1 to exp3).

This produces Figures 9-12 in the paper.

USAGE:
    python visualize_ablation.py <model_id>

ARGUMENTS:
    model_id : An integer from 0 to 3 representing:
               0 -> model1
               1 -> model2
               2 -> model3

OUTPUT:
    - A figure summarizing the four experiments is saved to './fig/ablation_modelX.pdf',
      where X = model_id + 1

EXAMPLE:
    python visualize_ablation.py 2
    # Saves figure for model3 to './fig/ablation_model3.pdf'
"""

import sys
import matplotlib.pyplot as plt
import numpy as np
import pickle
from numpy import genfromtxt

# ---------------- Parse Command-Line Argument ----------------
if len(sys.argv) != 2:
    print("Usage: python visualize_ablation.py <model_id>")
    sys.exit(1)

model_id = int(sys.argv[1])
model_name = f'model{model_id + 1}'

# ---------------- Load Seed Array ----------------
rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
n_rep = len(rd_seed_array)

# ---------------- Initialize ----------------
exp_name_list = ['exp1', 'exp2', 'exp3', 'exp4']
simulation_results = {exp: {} for exp in exp_name_list}

# ---------------- Loop Through Experiments ----------------
for exp_name in exp_name_list:
    # Set x-axis list
    if exp_name == 'exp1':
        n_target_list = np.array([100, 150, 200, 300, 400, 500], dtype=int) if model_name == 'model3' else np.array([150, 300, 500, 750, 1000, 1200], dtype=int)
        x_list = n_target_list
        x_label = r"$n_0$"
        key = 'ntarget'
    elif exp_name == 'exp2':
        n_source_list = np.array([750, 1000, 1500, 2000, 2500], dtype=int)
        x_list = n_source_list
        x_label = r"$n_{source}$"
        key = 'nsource'
    else:
        h_list = {
            'model1': np.array([10, 20, 30, 40, 50]),
            'model2': np.array([20, 30, 40, 50, 60, 70, 80]),
            'model3': np.array([20, 30, 40, 50, 60]),
        }[model_name]
        x_list = h_list
        x_label = "h"
        key = 'h'

    # Determine metric
    key_metric = 'frob' if exp_name == 'exp4' else 'frob-relative'
    index_csv = 0 if exp_name == 'exp4' else 1

    # Initialize arrays
    for method in ['glasso-target', 'glasso-pooled', 'transclime', 'transglasso', 'transmtglasso']:
        simulation_results[exp_name][method] = np.zeros((len(x_list), n_rep))

    # Load results
    for i, xval in enumerate(x_list):
        for j, seed in enumerate(rd_seed_array):
            for method in ['glasso', 'transglasso', 'transmtglasso']:
                filename = f'./result/{model_name}/{method}_{model_name}_{exp_name}_{key}={xval}_seed={seed}.pickle'
                with open(filename, 'rb') as f:
                    tmp = pickle.load(f)
                    if method == 'glasso':
                        simulation_results[exp_name]['glasso-target'][i, j] = tmp.get('target-' + key_metric, np.nan)
                        simulation_results[exp_name]['glasso-pooled'][i, j] = tmp.get('pooled-' + key_metric, np.nan)
                    else:
                        simulation_results[exp_name][method][i, j] = tmp[key_metric]

        # TransCLIME result (csv)
        csv_file = f'./result/{model_name}/transclime_{model_name}_{exp_name}_{key}={xval}.csv'
        simulation_results[exp_name]['transclime'][i, :] = np.genfromtxt(csv_file, delimiter=',')[:, index_csv]

# ---------------- Plotting ----------------
plt.rcParams['text.usetex'] = True
fig, axes = plt.subplots(2, 2, figsize=(13, 13))

for idx, exp_name in enumerate(exp_name_list):
    ax = axes[idx // 2, idx % 2]

    # x_list, xlabel and ylabel
    if exp_name == 'exp1':
        x = n_target_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
    elif exp_name == 'exp2':
        x = n_source_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
    elif exp_name == 'exp3':
        x = h_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
    else:
        x = h_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F}$"

    # Plot each method
    for method, color in zip(['glasso-target', 'glasso-pooled', 'transclime', 'transmtglasso', 'transglasso'],
                             ['blue', 'darkorange', 'red', 'purple', 'green']):
        mean = simulation_results[exp_name][method].mean(1)
        stderr = (2.0 / np.sqrt(n_rep)) * simulation_results[exp_name][method].std(1)
        ax.errorbar(x, mean, yerr=stderr, linestyle='--', marker='.', capsize=4,
                    markersize=5, linewidth=2, label=method.replace('-', ' ').title(), color=color)

    ax.set_title(f"Experiment {idx + 1}", fontsize=25)
    ax.set_xlabel(x_label, fontsize=25, labelpad=-5)
    ax.set_ylabel(ylabel, fontsize=20, labelpad=0)
    ax.set_xticks(x)
    ax.tick_params(axis='both', which='major', labelsize=20, pad=0)

fig.suptitle(f"Model {model_id + 1}", y=0.94, fontsize=30)
fig.legend(labels=['Glasso-Target', 'Glasso-Pooled', 'Trans-CLIME', 'Trans-MT-Glasso', 'Trans-Glasso'],
           loc='upper center', ncol=4, fontsize=20, frameon=False)

fig.savefig(f'./fig/ablation_model{model_id + 1}.pdf', dpi=400, bbox_inches='tight')
plt.close(fig)
