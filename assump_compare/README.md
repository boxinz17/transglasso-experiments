# Assumption Comparison: Divergence-Based Distance Evaluation

This folder contains scripts for evaluating the divergence-based distance measure \( h_D \) between target and source precision matrices under varying sparsity levels. The experiments compare our structural similarity assumptions with the divergence based similarity assumptions in Li et al. (2023).

---

## 📁 Scripts Overview

### 1. `model_setup_functions.py`

Contains precision matrix generators for three structural models:
- `model1_generate(h, seed)` — banded structure (bandwidth = 1)
- `model2_generate(h, seed)` — banded structure (bandwidth = 5)
- `model3_generate(h, seed)` — Erdős–Rényi random graph

Each function generates one target and multiple source precision matrices with controlled sparsity in their unique components.

---

### 2. `run_assump_compare.py`

Computes the divergence-based distance \( h_D \) between the target and source domains across a range of sparsity levels.

**Usage:**
```bash
python run_assump_compare.py <ord>
```

**Arguments:**
- `<ord>`: Non-negative float representing the order \( p \) of the \( L_p \) norm used in divergence computation (e.g., 1, 2).

**Output:**
- Results are saved as `.pickle` files under `./result/`, one for each model.

---

### 3. `visual_assump_compare.py`

Visualizes the divergence \( h_D \) over different sparsity levels \( h \), including mean ± 95% confidence intervals based on 100 Monte Carlo repetitions.

**Usage:**
```bash
python visual_assump_compare.py <ord>
```

**Arguments:**
- `<ord>`: Same as in `run_assump_compare.py`, for consistency.

**Output:**
- A PDF figure saved to `./fig/assump_compare_ord=<ord>.pdf`, containing side-by-side plots for the three models.

---

## 📌 Notes

- All scripts assume the presence of a local `./result/` and `./fig/` directory.
- The `transglasso` package (specifically `divergence.Divergence`) must be installed or available in your Python path.
- Monte Carlo experiments use 100 repetitions for each setting.

---
