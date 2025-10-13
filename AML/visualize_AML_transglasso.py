"""
visualize_AML_transglasso.py

This script visualizes the estimated protein-protein interaction networks for AML subtypes
(M0, M1, M2, M4) obtained via Trans-Glasso. Edges shared across all subtypes are shown in red,
while subtype-specific edges are shown in blue.

This produces Figure 7 in the paper.

INPUT:
    - Binary adjacency matrices saved to ./result_transglasso/subtype_<X>_adjacency_matrix.npy

OUTPUT:
    - Network visualization saved to ./fig/AML_transglasso.pdf
"""

import os
import numpy as np
import networkx as nx 
import matplotlib.pyplot as plt

# ----------------------- Setup ----------------------- #
protein_list = [
    'AKT', 'AKT.p308', 'AKT.p473', 'BAD', 'BAD.p112', 'BAD.p136', 'BAD.p155', 'BAX', 'BCL2', 
    'BCLXL', 'CCND1', 'GSK3', 'GSK3.p', 'MYC', 'PTEN', 'PTEN.p', 'TP53', 'XIAP'
]
subtype_name_list = ['M0', 'M1', 'M2', 'M4']
d = len(protein_list)

# Create output directory
os.makedirs('./fig/', exist_ok=True)

# ------------------ Load Adjacency Matrices ------------------ #
adj_mat_array = np.zeros((len(subtype_name_list), d, d))
for k, subtype_name in enumerate(subtype_name_list):
    adj_mat_array[k] = np.load(f'result_transglasso/subtype_{subtype_name}_adjacency_matrix.npy')

# Identify edges shared across all subtypes
shared_adj_mat = (adj_mat_array.sum(axis=0) == len(subtype_name_list)).astype(int)

# ------------------ Plot Network Graphs ------------------ #
fig, axes = plt.subplots(2, 2, figsize=(9, 9))
axes = axes.flatten()

for k, subtype_name in enumerate(subtype_name_list):
    G = nx.Graph()
    G.add_nodes_from(range(d))

    # Add edges and mark shared vs subtype-specific
    for i in range(d):
        for j in range(i + 1, d):
            if adj_mat_array[k, i, j] == 1:
                G.add_edge(i, j)

    edges = G.edges()
    colors = ['red' if shared_adj_mat[i, j] == 1 else 'blue' for i, j in edges]

    # Relabel nodes with protein names
    G = nx.relabel_nodes(G, {i: protein_list[i] for i in range(d)})

    # Set circular layout
    pos = nx.circular_layout(G)

    # Draw the graph
    ax = axes[k]
    nx.draw_networkx(G, pos, with_labels=False, edge_color=colors, ax=ax)
    for node, (x, y) in pos.items():
        ax.text(x, y, node, fontsize=6, ha='center', va='center')
    ax.set_title(f'Subtype {subtype_name}', fontsize=12)

# ------------------ Save Figure ------------------ #
fig.tight_layout()
fig.savefig('./fig/AML_transglasso.pdf', dpi=400, bbox_inches='tight')
plt.close()
