"""
visualize_unknownA.py

This script visualizes the simulation results for the Trans-Glasso experiments
under the unknown informative set A (unknownA). It compares four methods:
Glasso-Target, Glasso-Pooled, Trans-CLIME, and Trans-Glasso-CV across
three different models (model1 to model3) for varying sizes of the informative set A.

This produces Figure 5 in the paper.

USAGE:
    python visualize_unknownA.py

OUTPUT:
    - A figure is saved to './fig/unknownA.pdf'
"""

import matplotlib.pyplot as plt
import numpy as np
import pickle
from numpy import genfromtxt

# ---------------- Configuration ----------------
model_name_list = ['model1', 'model2', 'model3']
exp_name = 'unknownA'
KA_list = np.arange(6)
n_KA = len(KA_list)

# ---------------- Load Seed Array ----------------
rd_seed_array = np.load('./rd_seed_array.npy').astype(int)
n_rep = len(rd_seed_array)

# ---------------- Initialize Data Container ----------------
simulation_results = {model: {} for model in model_name_list}

# ---------------- Load Results ----------------
for model_name in model_name_list:
    for method in ['glasso-target', 'glasso-pooled', 'transglasso-cv', 'transclime']:
        simulation_results[model_name][method] = np.zeros((n_KA, n_rep))

    # Load GLasso and Trans-Glasso-CV results (pickle)
    for i, KA in enumerate(KA_list):
        for j, seed in enumerate(rd_seed_array):
            for method, key in zip(['glasso', 'transglasso'], ['target-frob-relative', 'frob-relative']):
                filename = f'./result/{model_name}/{method}_{model_name}_{exp_name}_KA={KA}_seed={seed}.pickle'
                with open(filename, 'rb') as f:
                    result = pickle.load(f)
                    if method == 'glasso':
                        simulation_results[model_name]['glasso-target'][i, j] = result['target-frob-relative']
                        simulation_results[model_name]['glasso-pooled'][i, j] = result['pooled-frob-relative']
                    else:
                        simulation_results[model_name]['transglasso-cv'][i, j] = result['frob-relative']

        # Load Trans-CLIME results (CSV)
        csv_path = f'./result/{model_name}/transclime_{model_name}_{exp_name}_KA={KA}.csv'
        simulation_results[model_name]['transclime'][i, :] = genfromtxt(csv_path, delimiter=',')[:, 1]

# ---------------- Plotting ----------------
plt.rcParams['text.usetex'] = True
fig, axes = plt.subplots(1, 3, figsize=(38, 21))

for i, model_name in enumerate(model_name_list):
    ax = axes[i]

    for method, label, color in zip(
        ['glasso-target', 'glasso-pooled', 'transclime', 'transglasso-cv'],
        ['Glasso-Target', 'Glasso-Pooled', 'Trans-CLIME', 'Trans-Glasso-CV'],
        ['blue', 'darkorange', 'red', 'green']
    ):
        mean = simulation_results[model_name][method].mean(axis=1)
        stderr = (2.0 / np.sqrt(n_rep)) * simulation_results[model_name][method].std(axis=1)
        ax.errorbar(KA_list, mean, yerr=stderr,
                    linestyle='--', marker='.', capsize=7, markersize=7,
                    linewidth=7, color=color, label=label)

    ax.set_title(f"Model {i + 1}", fontsize=60)
    ax.set_xlabel(r"$|\mathcal{A}|$", fontsize=60)
    if i == 0:
        ax.set_ylabel(r"$\Vert \hat{\Omega} - \Omega^{(0)} \Vert_F / \Vert \Omega^{(0)} \Vert_F$", fontsize=60)

    ax.set_xticks(KA_list)
    ax.tick_params(axis='both', which='major', labelsize=60)

fig.legend(['Glasso-Target', 'Glasso-Pooled', 'Trans-CLIME', 'Trans-Glasso-CV'],
           loc='upper center', ncol=4, fontsize=60, frameon=False)

fig.savefig('./fig/unknownA.pdf', dpi=400, bbox_inches='tight')
plt.close(fig)
