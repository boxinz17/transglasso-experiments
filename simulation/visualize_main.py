"""
visualize_main.py

This script visualizes the main simulation results for Trans-Glasso experiments
across four different models (model1 to model4), each with four experiments
(exp1 to exp4). It loads the simulation results, computes averages and error bars,
and plots the Frobenius norm errors for different methods.

This produces Figures 1-4 in the paper.

USAGE:
    python visualize_main.py <model_id>

ARGUMENTS:
    model_id : An integer from 0 to 3 representing:
               0 -> model1
               1 -> model2
               2 -> model3
               3 -> model4

OUTPUT:
    - The plotted figure is saved under the directory './fig/' as modelX.pdf
      where X = model_id + 1.

EXAMPLE:
    python visualize_main.py 2
    # This will visualize results for model3 and save the figure as ./fig/model3.pdf
"""

import sys
import matplotlib.pyplot as plt
import numpy as np
import pickle
from numpy import genfromtxt

# ---------------- Parse command-line argument ----------------
if len(sys.argv) != 2:
    print("Usage: python visualize_main.py <model_id>")
    print("Example: python visualize_main.py 0")
    sys.exit(1)

model_id = int(sys.argv[1])
model_name = f'model{model_id + 1}'

# ---------------- Initialize data structures ----------------
simulation_results = {}
exp_name_list = ['exp1', 'exp2', 'exp3', 'exp4']
for exp_name in exp_name_list:
    simulation_results[exp_name] = {}

# ---------------- Load random seed array ----------------
rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
n_rep = len(rd_seed_array)

# ---------------- Load results ----------------
for exp_name in exp_name_list:
    if exp_name == 'exp1':
        if model_id == 2:
            n_target_list = np.array([100, 150, 200, 300, 400, 500], dtype=int)
        else:
            n_target_list = np.array([150, 300, 500, 750, 1000, 1200], dtype=int)
        
        simulation_results[exp_name]['glasso-target'] = np.zeros((len(n_target_list), n_rep))
        simulation_results[exp_name]['glasso-pooled'] = np.zeros((len(n_target_list), n_rep))
        simulation_results[exp_name]['transglasso'] = np.zeros((len(n_target_list), n_rep))
        simulation_results[exp_name]['transclime'] = np.zeros((len(n_target_list), n_rep))
        for i, n_target in enumerate(n_target_list):
            for j, seed in enumerate(rd_seed_array):
                for alg in ['glasso', 'transglasso']:
                    filename = f'./result/{model_name}/{alg}_{model_name}_{exp_name}_ntarget={n_target}_seed={seed}.pickle'
                    with open(filename, 'rb') as f:
                        tmp = pickle.load(f)
                        if alg == 'glasso':
                            simulation_results[exp_name]['glasso-target'][i, j] = tmp['target-frob-relative']
                            simulation_results[exp_name]['glasso-pooled'][i, j] = tmp['pooled-frob-relative']
                        else:
                            simulation_results[exp_name]['transglasso'][i, j] = tmp['frob-relative']
            csv_file = f'./result/{model_name}/transclime_{model_name}_{exp_name}_ntarget={n_target}.csv'
            simulation_results[exp_name]['transclime'][i, :] = np.array(genfromtxt(csv_file, delimiter=','))[:, 1]

    if exp_name == 'exp2':
        n_source_list = np.array([750, 1000, 1500, 2000, 2500], dtype=int)
        simulation_results[exp_name]['glasso-target'] = np.zeros((len(n_source_list), n_rep))
        simulation_results[exp_name]['glasso-pooled'] = np.zeros((len(n_source_list), n_rep))
        simulation_results[exp_name]['transglasso'] = np.zeros((len(n_source_list), n_rep))
        simulation_results[exp_name]['transclime'] = np.zeros((len(n_source_list), n_rep))
        for i, n_source in enumerate(n_source_list):
            for j, seed in enumerate(rd_seed_array):
                for alg in ['glasso', 'transglasso']:
                    filename = f'./result/{model_name}/{alg}_{model_name}_{exp_name}_nsource={n_source}_seed={seed}.pickle'
                    with open(filename, 'rb') as f:
                        tmp = pickle.load(f)
                        if alg == 'glasso':
                            simulation_results[exp_name]['glasso-target'][i, j] = tmp['target-frob-relative']
                            simulation_results[exp_name]['glasso-pooled'][i, j] = tmp['pooled-frob-relative']
                        else:
                            simulation_results[exp_name]['transglasso'][i, j] = tmp['frob-relative']
            csv_file = f'./result/{model_name}/transclime_{model_name}_{exp_name}_nsource={n_source}.csv'
            simulation_results[exp_name]['transclime'][i, :] = np.array(genfromtxt(csv_file, delimiter=','))[:, 1]

    if exp_name == 'exp3' or exp_name == 'exp4':
        if model_name in ['model2', 'model3']:
            h_list = np.array([20, 30, 40, 50, 60], dtype=int) if model_name == 'model3' else np.array([20, 30, 40, 50, 60, 70, 80], dtype=int)
        elif model_name == 'model1':
            h_list = np.array([10, 20, 30, 40, 50], dtype=int)
        else:
            h_list = np.array([10, 20, 30, 40, 50], dtype=int)

        key_metric = 'frob' if exp_name == 'exp4' else 'frob-relative'
        simulation_results[exp_name]['glasso-target'] = np.zeros((len(h_list), n_rep))
        simulation_results[exp_name]['glasso-pooled'] = np.zeros((len(h_list), n_rep))
        simulation_results[exp_name]['transglasso'] = np.zeros((len(h_list), n_rep))
        simulation_results[exp_name]['transclime'] = np.zeros((len(h_list), n_rep))
        for i, h in enumerate(h_list):
            for j, seed in enumerate(rd_seed_array):
                for alg in ['glasso', 'transglasso']:
                    filename = f'./result/{model_name}/{alg}_{model_name}_{exp_name}_h={h}_seed={seed}.pickle'
                    with open(filename, 'rb') as f:
                        tmp = pickle.load(f)
                        if alg == 'glasso':
                            simulation_results[exp_name]['glasso-target'][i, j] = tmp['target-' + key_metric]
                            simulation_results[exp_name]['glasso-pooled'][i, j] = tmp['pooled-' + key_metric]
                        else:
                            simulation_results[exp_name]['transglasso'][i, j] = tmp[key_metric]
            csv_file = f'./result/{model_name}/transclime_{model_name}_{exp_name}_h={h}.csv'
            index = 0 if key_metric == 'frob' else 1
            simulation_results[exp_name]['transclime'][i, :] = np.array(genfromtxt(csv_file, delimiter=','))[:, index]

# ---------------- Plotting ----------------
plt.rcParams['text.usetex'] = True
fig, axes = plt.subplots(2, 2, figsize=(13, 12))

for idx, exp_name in enumerate(exp_name_list):
    ax = axes[idx // 2, idx % 2]
    if exp_name == 'exp1':
        x = n_target_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
        xlabel = r"$n_0$"
    elif exp_name == 'exp2':
        x = n_source_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
        xlabel = r"$n_{source}$"
    else:
        x = h_list
        ylabel = r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F}$" if exp_name == 'exp4' else r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_{F} / \Vert \Omega^{(0)} \Vert_F$"
        xlabel = "h"

    for method, color in zip(['glasso-target', 'glasso-pooled', 'transclime', 'transglasso'],
                             ['blue', 'darkorange', 'red', 'green']):
        mean = simulation_results[exp_name][method].mean(1)
        stderr = (2.0 / np.sqrt(n_rep)) * simulation_results[exp_name][method].std(1)
        ax.errorbar(x, mean, yerr=stderr, linestyle='--', marker='.', capsize=4,
                    markersize=5, linewidth=2, label=method.replace('-', ' ').title(), color=color)

    ax.set_title(f"Experiment {idx + 1}", fontsize=25)
    ax.set_xlabel(xlabel, fontsize=25, labelpad=-5)
    ax.set_ylabel(ylabel, fontsize=20, labelpad=0)
    ax.set_xticks(x)
    ax.tick_params(axis='both', which='major', labelsize=20, pad=0)

fig.suptitle(f"Model {model_id + 1}", y=0.94, fontsize=30)
fig.legend(labels=['Glasso-Target', 'Glasso-Pooled', 'Trans-CLIME', 'Trans-Glasso'],
           loc='upper center', ncol=4, fontsize=20, frameon=True)
fig.savefig('./fig/' + model_name + '.pdf', dpi=400, bbox_inches='tight')
plt.close(fig)
