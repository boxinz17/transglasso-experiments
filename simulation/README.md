# Simulation Scripts for Trans-Glasso Paper

This folder contains all scripts used to reproduce the simulation results in the paper:

**Trans-Glasso: A Transfer Learning Approach to Precision Matrix Estimation**

The simulation suite includes experiments for four methods:
- **Graphical Lasso (Glasso)**
- **Transfer Graphical Lasso (Trans-Glasso)**
- **Transfer CLIME (Trans-CLIME)**
- **Transfer Multi-task Graphical Lasso (Trans-MT-Glasso)**

Each method is evaluated under several experimental settings, including varying sample sizes, sparsity levels, and unknown informative sets.

---

## 📁 Glasso

Scripts to reproduce results for both Glasso-Target and Glasso-Pooled baseline methods:

- `run_simulation_glasso_exp1.py` — Run Experiment 1  
- `run_simulation_glasso_exp2.py` — Run Experiment 2  
- `run_simulation_glasso_exp3.py` — Run Experiment 3  
- `run_simulation_glasso_exp4.py` — Run Experiment 4  
- `run_simulation_glasso_unknownA.py` — Run experiment with unknown informative set \(A\)

---

## 📁 Trans-Glasso

Scripts for running experiments with the proposed **Trans-Glasso** method:

- `run_simulation_transglasso_exp1.py` — Run Experiment 1  
- `run_simulation_transglasso_exp2.py` — Run Experiment 2  
- `run_simulation_transglasso_exp3.py` — Run Experiment 3  
- `run_simulation_transglasso_exp4.py` — Run Experiment 4  
- `run_simulation_transglasso_unknownA.py` — Run experiment with unknown informative set \(A\)

---

## 📁 Trans-CLIME

Scripts for running experiments using **Trans-CLIME**, based on the method of Li et al. (2023):

### Step 1: Generate Simulation Data
- `save_data.py` — Generate data for Experiments 1–4  
- `save_data_unknownA.py` — Generate data for the unknown \(A\) experiment

### Step 2: Run Simulations
- `run_simulation_transclime_exp1.R` — Run Experiment 1  
- `run_simulation_transclime_exp2.R` — Run Experiment 2  
- `run_simulation_transclime_exp3.R` — Run Experiment 3  
- `run_simulation_transclime_exp4.R` — Run Experiment 4  
- `run_simulation_transclime_unknownA.R` — Run experiment with unknown informative set \(A\)

### Implementation Notes
- The core implementation of Trans-CLIME is in `CLIME-opt-0330.R`, which is downloaded from the original paper webpage:  
  [https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333](https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333)

- This implementation requires the `fastclime` R package. An installable version is provided in this folder:  
  **`fastclime_1.4.1.1.tar`**

  You can install it in R with:
  ```R
  install.packages("fastclime_1.4.1.1.tar", repos = NULL, type = "source")
  ```

---

## 📁 Trans-MT-Glasso

Scripts for running the **Trans-MT-Glasso** initialization procedure:

- `run_simulation_transmtglasso_exp1.py` — Run Experiment 1  
- `run_simulation_transmtglasso_exp2.py` — Run Experiment 2  
- `run_simulation_transmtglasso_exp3.py` — Run Experiment 3
- `run_simulation_transmtglasso_exp4.py` — Run Experiment 4

---

## 📊 Visualization Scripts

Scripts for visualizing the simulation results in PDF format:

- `visualize_main.py`  
  Visualizes the main results across four experiments (exp1–exp4) for a given model (model1–model4).  
  **Usage:** `python visualize_main.py <model_id>`  
  **Output:** `./fig/modelX.pdf`

- `visualize_ablation.py`  
  Visualizes the ablation study comparing Trans-Glasso with Glasso, Trans-CLIME, and Trans-MT-Glasso.  
  **Usage:** `python visualize_ablation.py <model_id>`  
  **Output:** `./fig/ablation_modelX.pdf`

- `visualize_unknownA.py`  
  Visualizes performance under unknown informative set \(A\) across three models.  
  **Usage:** `python visualize_unknownA.py`  
  **Output:** `./fig/unknownA.pdf`

---

## 📌 Notes

- All simulation scripts take `model_id`, an auxiliary parameter (e.g., sample size or sparsity level), and a random seed index (`i_rand`) as input arguments.
- Simulation outputs are saved in `./log/` and `./result/` folders, organized by method and model.
- True precision matrices and simulation settings are saved under the `./models/` folder.
- Experiments follow the setup described in the paper.

For implementation details of each method, see the corresponding sections in the main paper and appendix.
