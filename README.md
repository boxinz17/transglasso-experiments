# Trans-Glasso: A Transfer Learning Approach to Precision Matrix Estimation

This repository contains the full codebase for implementing and reproducing the results of **Trans-Glasso**, a transfer learning method for high-dimensional precision matrix estimation, as proposed in our paper:

> **Trans-Glasso: A Transfer Learning Approach to Precision Matrix Estimation**  
> Authors et al. (2024)

---

## Folder Structure

```
├── transglasso/         # Core Python package implementation
├── simulation/          # Simulation study experiments (Section 6, Appendix C and Appendix D)
├── GTEx_Brain/          # Real-data experiment on GTEx brain tissues (Section 7.1)
├── AML/                 # Real-data experiment on AML protein networks (Section 7.2 and Appendix E)
├── assump_compare/      # Assumption comparison experiments (Appendix A)
```

### Descriptions:

- **`transglasso/`**: Implements the Trans-Glasso algorithm, including:
  - Multi-task graphical lasso (Trans-MT-Glasso)
  - Differential network estimation using D-Trace loss
  - Cross-validation-based selection of informative sources
  - Optimization routines (ADMM and proximal gradient)

- **`simulation/`**: Code for all synthetic simulation experiments under different models and setups, including ablation studies and unknown informative set experiments.

- **`GTEx_Brain/`**: Code for reproducing the GTEx brain dataset experiments (Section 7.1), analyzing gene networks across different brain tissues.

- **`AML/`**: Code for the AML protein network experiment (Section 7.2), reconstructing subtype-specific networks.

- **`assump_compare/`**: Empirical comparison of Trans-Glasso's similarity assumption with divergence-based assumptions, including `h_D` visualizations.

---

## Getting Started

### 1. Install the Trans-Glasso package

Before running any experiments, install the package in editable mode:

```bash
cd ./transglasso
pip install -e .
```

This will register the core module and make its classes/functions available throughout the project.

---

## Reproducing Experiments

Once the package is installed, you can run experiments under each subfolder. Each subfolder contains its own README or driver scripts that detail:

- Experiment setup
- Evaluation metrics
- How to run simulations and save results
- How to generate plots and tables

We recommend starting with the `simulation/` folder to validate the pipeline.

---

## Dependencies

All code is written in Python 3.7+ and relies on standard scientific libraries:
- `numpy`, `scipy`, `scikit-learn`, `pandas`
- `matplotlib`

You may install them using:

```bash
pip install -r requirements.txt
```

---

## Citation

If you find this package or the methodology useful, please cite:

```
@article{transglasso2024,
  title={Trans-Glasso: A transfer learning approach to precision matrix estimation},
  author={Authors and Collaborators},
  journal={Preprint},
  year={2024}
}
```

---

## License

MIT License
