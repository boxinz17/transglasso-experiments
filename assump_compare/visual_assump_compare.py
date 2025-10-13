"""
visual_assump_compare.py

This script visualizes the divergence-based distance (h_D) computed using 
run_assump_compare.py for three structural models (model1–model3) over a range of 
sparsity levels. Each plot displays mean ± 95% confidence intervals based on 100 
Monte Carlo repetitions.

This produces Figure 8 in the paper.

The final figure is saved to: './fig/assump_compare_ord=<ord>.pdf'

USAGE:
    python visual_assump_compare.py <ord>

ARGUMENTS:
    ord : Non-negative float representing the order of the L_p norm used in the divergence computation.

EXAMPLE:
    python visual_assump_compare.py 1
"""

import sys
import matplotlib.pyplot as plt
import numpy as np
import pickle

# ----------------------- Parse Command-Line Argument ----------------------- #
if len(sys.argv) != 2:
    print("Usage: python visual_assump_compare.py <ord>")
    print("Example: python visual_assump_compare.py 1")
    sys.exit(1)

try:
    ord = float(sys.argv[1])
    if ord < 0:
        raise ValueError
except ValueError:
    print("Error: <ord> must be a non-negative float (e.g., 1.0, 2.0, etc.).")
    sys.exit(1)

# ----------------------- Configuration ----------------------- #
model_list = ['model1', 'model2', 'model3']
plt.rcParams['text.usetex'] = True
fig, axes = plt.subplots(1, 3, figsize=(24, 8))

# ----------------------- Visualization Loop ----------------------- #
for i, model_name in enumerate(model_list):
    result_path = f"./result/compare_result_{model_name}_ord={ord}.pickle"
    with open(result_path, 'rb') as f:
        compare_result = pickle.load(f)

    h_list = compare_result['h']
    divergence_dist = compare_result['divergence']
    n_rep = divergence_dist.shape[1]

    # Plot mean ± 2 * SE
    axes[i].errorbar(
        h_list,
        divergence_dist.mean(axis=1),
        yerr=(2.0 / np.sqrt(n_rep)) * divergence_dist.std(axis=1),
        linestyle='--',
        marker='.',
        capsize=12,
        markersize=12,
        capthick=3,
        linewidth=5
    )

    axes[i].set_title(f'Model {i + 1}', fontsize=40)
    axes[i].set_xlabel("$h$", fontsize=40)
    if i == 0:
        axes[i].set_ylabel(r"$h_D$", fontsize=40)

    axes[i].tick_params(axis='both', which='major', labelsize=40)
    axes[i].ticklabel_format(axis='y', style='sci', scilimits=(0, 0))
    axes[i].set_xticks(h_list)
    axes[i].yaxis.get_offset_text().set_size(30)

# ----------------------- Finalize and Save ----------------------- #
fig.suptitle(rf'$h_D$ computed using the $L_p$ norm with p = {ord}', y=1.0, fontsize=40)
fig.savefig(f'./fig/assump_compare_ord={ord}.pdf', dpi=400, bbox_inches='tight')
plt.close(fig)
