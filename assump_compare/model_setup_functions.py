"""
model_setup_functions.py

This script contains model setup functions for the simulation studies in the Trans-Glasso project.
Each function generates a different structural model for precision matrices used in synthetic experiments.

Available Functions:
    - model1_generate(h, seed=123): Banded model with bandwidth 1
    - model2_generate(h, seed=123): Banded model with bandwidth 5
    - model3_generate(h, seed=123): Erdős-Rényi random graph model
"""

import numpy as np
import scipy

# ---------------- Global Parameters ---------------- #
d = 100  # dimension of the precision matrix
K = 5    # number of sources

# ---------------- Utility Function ---------------- #
def check_symmetric(a, rtol=1e-05, atol=1e-08):
    """Check whether a matrix is symmetric."""
    return np.allclose(a, a.T, rtol=rtol, atol=atol)

# ---------------- Model 1: Banded (bandwidth = 1) ---------------- #
def model1_generate(h, seed=123):
    """Generate model1: banded shared component with bandwidth 1."""
    bandwidth = 1
    return _generate_banded_model(h, bandwidth, seed)

# ---------------- Model 2: Banded (bandwidth = 5) ---------------- #
def model2_generate(h, seed=123):
    """Generate model2: banded shared component with bandwidth 5."""
    bandwidth = 5
    return _generate_banded_model(h, bandwidth, seed)

def _generate_banded_model(h, bandwidth, seed):
    """Helper function for banded models (model1 and model2)."""
    Omega_tilde = np.zeros((d, d))
    share_support = set()

    for i in range(d):
        for j in range(d):
            if abs(i - j) <= bandwidth:
                Omega_tilde[i, j] = 5 * (0.6 ** abs(i - j))
                share_support.update([(i, j), (j, i)])
    Omega_tilde = 0.5 * (Omega_tilde + Omega_tilde.T)

    diff_net_array = np.zeros((K + 1, d, d))
    np.random.seed(seed)

    for k in range(K + 1):
        chosen = set()
        while len(chosen) < (h // 2):
            i = np.random.choice(np.arange(d // 2))
            j = np.random.choice(np.arange(d // 2, d))
            if ((i, j) not in share_support) and ((i, j) not in chosen):
                diff_net_array[k, i, j] = np.random.uniform(-3.0, 3.0)
                chosen.add((i, j))
        diff_net_array[k] += diff_net_array[k].T
        print(f"Sparsity Level of Differential Network {k} is: {(abs(diff_net_array[k]) > 0).sum()}")

    prec_matix_array = Omega_tilde + diff_net_array
    _adjust_eigenvalues(prec_matix_array)
    return prec_matix_array

# ---------------- Model 3: Erdős–Rényi Graph ---------------- #
def model3_generate(h, seed=123):
    """Generate model3: Erdős–Rényi shared component with sparse differential networks."""
    prob = 0.02
    Omega_tilde = np.zeros((d, d))
    share_support = set()
    np.random.seed(seed)

    for i in range(d):
        for j in range(i, d):
            if i == j:
                Omega_tilde[i, j] = 5.0
                share_support.add((i, i))
            elif np.random.rand() < prob:
                val = np.random.uniform(-3.0, 3.0)
                Omega_tilde[i, j] = Omega_tilde[j, i] = val
                share_support.update([(i, j), (j, i)])
    Omega_tilde = 0.5 * (Omega_tilde + Omega_tilde.T)
    print(f"Sparsity level of shared part: {(abs(Omega_tilde) > 0).sum()}")

    diff_net_array = np.zeros((K + 1, d, d))
    for k in range(K + 1):
        chosen = set()
        while len(chosen) < h:
            i, j = np.random.choice(d, 2, replace=False)
            if ((i, j) not in share_support) and ((i, j) not in chosen):
                val = np.random.uniform(-3.0, 3.0)
                diff_net_array[k, i, j] = diff_net_array[k, j, i] = val
                chosen.update([(i, j), (j, i)])
        diff_net_array[k] += diff_net_array[k].T
        print(f"Sparsity Level of Differential Network {k} is: {(abs(diff_net_array[k]) > 0).sum()}")

    prec_matix_array = Omega_tilde + diff_net_array
    _adjust_eigenvalues(prec_matix_array)
    return prec_matix_array

# ---------------- Eigenvalue Adjustment ---------------- #
def _adjust_eigenvalues(prec_matix_array):
    """Ensure all precision matrices have minimum eigenvalue ≥ 0.1."""
    min_eigen = float('inf')
    for k in range(K + 1):
        eigvals = scipy.linalg.eigh(prec_matix_array[k], eigvals_only=True)
        min_eigen = min(min_eigen, eigvals.min())
        print(f"Is symmetric: {check_symmetric(prec_matix_array[k])}")
        print(f"Smallest eigenvalue of Precision Mat {k}: {eigvals.min():.4f}")

    if min_eigen < 0.1:
        adjustment = np.diag((0.1 - min_eigen) * np.ones(d))
        for k in range(K + 1):
            prec_matix_array[k] += adjustment

    for k in range(K + 1):
        eigvals = scipy.linalg.eigh(prec_matix_array[k], eigvals_only=True)
        print(f"Final smallest eigenvalue of Precision Mat {k}: {eigvals.min():.4f}")
