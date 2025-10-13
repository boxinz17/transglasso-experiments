# Trans-Glasso

**Trans-Glasso** is a Python package that implements the **Trans-Glasso** algorithm, a two-step transfer learning method for sparse precision matrix estimation. It is designed to improve estimation accuracy by leveraging multiple source datasets that are structurally similar to the target.

This method is described in the paper:

> Authors and Collaborators (2024).  
> Trans-Glasso: A Transfer Learning Approach to Precision Matrix Estimation

---

## 🔧 Installation

To install the `transglasso` package, install via pip with editable mode:

```bash
pip install -e .
```

---

## 🧩 Dependencies

The core dependencies are:

- Python >= 3.8
- `numpy`
- `scipy`
- `scikit-learn`
- `pandas`
- `matplotlib` (for plotting utilities in experiments)

These are automatically installed via `pip install -e .` if using `setup.py`.

---

## 🚀 Usage

Below is a detailed example that simulates multivariate Gaussian data for a target domain and several source domains, applies **Trans-Glasso** for precision matrix estimation, and evaluates its estimation accuracy.

```python
import numpy as np
from transglasso.transglasso import TransGLasso, TransGLassoMS

def simulate_and_run_transglasso():
    rng = np.random.default_rng(seed=12345)

    # Setup
    K = 3              # number of source domains
    d = 30             # number of variables
    n_target = 200
    n_source = 600

    # Shared precision (banded)
    shared_precision = np.eye(d)
    for i in range(d - 1):
        shared_precision[i, i + 1] = shared_precision[i + 1, i] = 0.4
    for i in range(d - 2):
        shared_precision[i, i + 2] = shared_precision[i + 2, i] = 0.2

    # Add sparse differences to source matrices
    true_precisions = np.zeros((K + 1, d, d))
    true_precisions[0] = shared_precision.copy()
    for k in range(1, K + 1):
        diff = np.zeros((d, d))
        indices = rng.choice(np.arange(d**2), size=int(0.05 * d**2), replace=False)
        for idx in indices:
            i, j = divmod(idx, d)
            if i != j:
                val = rng.uniform(-0.3, 0.3)
                diff[i, j] = diff[j, i] = val
        true_precisions[k] = shared_precision + diff

    # Ensure PSD
    eig_min = min(np.min(np.linalg.eigvalsh(true_precisions[k])) for k in range(K + 1))
    if eig_min < 1e-1:
        shift = (1e-1 - eig_min + 1e-6)
        for k in range(K + 1):
            true_precisions[k] += np.eye(d) * shift

    covs_true = np.linalg.inv(true_precisions)

    # Generate data
    target_data = rng.multivariate_normal(np.zeros(d), covs_true[0], size=n_target)
    source_data = [rng.multivariate_normal(np.zeros(d), covs_true[k + 1], size=n_source) for k in range(K)]

    # Empirical covariances
    covs_empirical = np.zeros((K + 1, d, d))
    covs_empirical[0] = np.cov(target_data.T)
    for k in range(K):
        covs_empirical[k + 1] = np.cov(source_data[k].T)

    # Source weights
    alphas = np.array([n_target] + [n_source] * K, dtype=float)
    alphas /= alphas.sum()

    # Run TransGLasso
    penal_param_dtrace = np.ones(K) * 0.5 * np.sqrt(np.log(d) / min(n_target, n_source))
    penal_param_transmtglasso = 0.05 * np.sqrt(np.log(d) / (n_target + K * n_source))
    model = TransGLasso(covs=covs_empirical,
                        penal_param_dtrace=penal_param_dtrace,
                        penal_param_transmtglasso=penal_param_transmtglasso,
                        alphas=alphas,
                        penal_param_admm=1.0)
    model.train()

    frob_err = np.linalg.norm(model.precision_matrix_target - true_precisions[0])
    rel_err = frob_err / np.linalg.norm(true_precisions[0])
    print(f"\nTransGLasso Frobenius error: {frob_err:.4f}")
    print(f"TransGLasso Relative Frobenius error: {rel_err:.4f}\n")

    # Run TransGLassoMS with BIC-based model selection
    penal_param_dtrace_list = np.array([10.0, 1.0, 0.1, 0.01]) * np.sqrt(np.log(d) / min(n_target, n_source))
    penal_param_transmtglasso_list = np.array([1.0, 0.1, 0.01, 0.001]) * np.sqrt(np.log(d) / (n_target + K * n_source))
    model_ms = TransGLassoMS(target_data=target_data,
                              source_data=source_data,
                              penal_param_dtrace_list=penal_param_dtrace_list,
                              penal_param_transmtglasso_list=penal_param_transmtglasso_list,
                              penal_param_admm=1.0)
    model_ms.model_selction(method="BIC")

    frob_err_ms = np.linalg.norm(model_ms.precision_matrix_target - true_precisions[0])
    rel_err_ms = frob_err_ms / np.linalg.norm(true_precisions[0])
    print(f"\nTransGLassoMS (BIC) Frobenius error: {frob_err_ms:.4f}")
    print(f"TransGLassoMS (BIC) Relative Frobenius error: {rel_err_ms:.4f}")

if __name__ == "__main__":
    simulate_and_run_transglasso()
```

---

## 🗂️ Directory Structure

```
transglasso/
├── README.md              # This file
├── LICENSE                # Project license file (MIT License)
├── pyproject.toml         # Modern Python packaging configuration (PEP 621)
├── setup.py               # Setup script for pip install
├── requirements.txt       # Dependencies
├── transglasso/           # Core package
│   ├── __init__.py
│   ├── dtrace.py     # D-trace solver for refinement
│   ├── transglasso.py     # Trans-Glasso class (final step)
│   ├── transmtglasso.py  # Trans-MT-Glasso implementation
│   └── utils.py
└── tests/
    └── test_dtrace.py     # Basic unit tests for dtrace
    └── test_transmtglasso.py     # Basic unit tests for transmtglasso
    └── test_transglasso.py     # Basic unit tests for transglasso
```

---

## 📈 Experiments

- Simulations across multiple structural models and sparsity regimes. Code in `simulation/`.
- Real-data applications:
  - GTEx brain tissue dataset (Section 7.1 in the paper). Code in `GTEx_Brain/`.
  - AML protein networks (Section 7.2 in the paper). Code in `AML/`.

The GTEx dataset is publicly available via the [GTEx Portal](https://gtexportal.org/).  
The AML dataset is available from the supplement of:

> S. M. Kornblau et al. (2009).  
> _Functional proteomic profiling of AML predicts response and survival_, Blood 113(1): 154–164.

---

## 📚 License

MIT License.

---

## 📬 Contact

For questions, feedback, or contributions, please contact the author:

**Authors**  
📧 contact@example.com

