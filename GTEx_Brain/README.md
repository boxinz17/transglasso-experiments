# Data Availability

The gene expression data analyzed in this repository are from the Genotype-Tissue Expression (GTEx) Project, GTEx Analysis Release V8 (dbGaP accession phs000424.v8.p2; release date June 5, 2017). These tissue-specific TPM (transcripts per million) matrices were downloaded in March 2024 from the GTEx Portal ([https://gtexportal.org](https://gtexportal.org)).

To access comparable data, readers can visit the GTEx Portal:

1. Go to the GTEx Portal home page ([https://gtexportal.org/home/](https://gtexportal.org/home/))
2. Click **Downloads** → **Open Access Data**
3. Under **Select Project**, choose *Adult GTEx*
4. Under **Bulk Tissue Expression**, locate **Gene TPMs by tissue**

Note that the GTEx Portal may currently provide the most recent release. Our analyses were based on Release V8, which remains available through dbGaP (phs000424) for reproducibility.

In accordance with the GTEx Portal’s general terms and conditions, we emphasize that the analyses presented here do not necessarily reflect the most current or accurate data available from the GTEx Portal.

---

# GTEx Brain Experiments: Trans-GLasso and Baselines

This directory contains all code and data necessary to reproduce the GTEx brain tissue analysis in the **Trans-GLasso** paper. The pipeline evaluates and compares the prediction performance of four models:

* **Glasso-Target**
* **Glasso-Pooled**
* **Trans-CLIME**
* **Trans-GLasso**

All evaluations are performed using 5-fold cross-validation.

---

## Execution Flow

Follow these steps to reproduce the results:

1. **Prepare Raw Data**

   * Ensure all GTEx gene expression files are placed under:

     ```
     ./raw_data/gene_tpm/
     ```

2. **Gene Annotation**

   * The file `genes_GO0021953.txt` contains the list of gene symbols annotated with GO:0021953.

3. **Preprocess Expression Data**

   * Filter genes and normalize expression matrices by running:

     ```bash
     python data_preprocessing.py
     ```

4. **Generate Shuffled Indices**

   * Create reproducible shuffled indices for cross-validation splits:

     ```bash
     python get_shuffled_index.py
     ```

5. **Run GLasso Baselines**

   * Run GLasso-Target and GLasso-Pooled for a specific tissue index (0 to 12):

     ```bash
     python run_GTex_Brain_glasso.py <i_tissue>
     ```

6. **Run Trans-GLasso**

   * Execute Trans-GLasso for the same tissue index:

     ```bash
     python run_GTex_Brain_transglasso.py <i_tissue>
     ```

7. **Run Trans-CLIME (R)**

   * Run Trans-CLIME using the corresponding R script:

     ```bash
     Rscript run_GTex_Brain_TransCLIME.R i_tissue=<i>
     ```
   * **Notes for Trans-CLIME:**

     1. Make sure `CLIME-opt-0330.R` is in the same directory. This file contains the core implementation of Trans-CLIME, and is downloaded from the original paper webpage:
        [https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333](https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333)
     2. The implementation of Trans-CLIME requires `fastclime` R package. An installable version is provided in this folder:
        **`fastclime_1.4.1.1.tar`**

     You can install it in R with:

     ```R
     install.packages("fastclime_1.4.1.1.tar", repos = NULL, type = "source")
     ```

     3. For Trans-CLIME, the input variable `i_tissue` ranges from **1 to 13** (R indexing).

8. **Visualize Results**

   * Generate the final comparison figure:

     ```bash
     python visualize_GTex_Brain.py
     ```
   * The output figure will be saved to:

     ```
     ./fig/Brain_GTex.pdf
     ```

---

## Directory Structure

```
.
├── raw_data/gene_tpm/    # Input GTEx GCT files
├── processed_data/       # Normalized and filtered expression data (.npy and .csv)
├── shuffled_index/       # Precomputed shuffled indices for CV
├── result/               # Output: CV errors and precision matrices
├── fig/                  # Final visualization
├── CLIME-opt-0330.R      # Trans-CLIME implementation (from original paper)
├── fastclime_1.4.1.1.tar # Installable version of fastclime R package
├── genes_GO0021953.txt   # GO:0021953 annotated gene list
├── data_preprocessing.py
├── get_shuffled_index.py
├── run_GTex_Brain_glasso.py
├── run_GTex_Brain_transglasso.py
├── run_GTex_Brain_TransCLIME.R
├── visualize_GTex_Brain.py
├── README.md
```

---

## Notes

* The Trans-CLIME code is adapted from the official implementation of the original paper: [https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333](https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333)
* GTEx data (v8) is downloaded separately from: [https://gtexportal.org](https://gtexportal.org)

---
