# Data Availability

The protein expression data analyzed in this repository are from the AML reverse-phase protein array (RPPA) dataset provided as a supplement to Kornblau et al. (2009):

> Steven M. Kornblau, Raoul Tibes, Yi Hua Qiu, Wenjing Chen, Hagop M. Kantarjian, Michael Andreeff, Kevin R. Coombes, and Gordon B. Mills.
> *Functional proteomic profiling of AML predicts response and survival*.
> Blood, The Journal of the American Society of Hematology, 113(1):154–164, 2009.

The dataset is available for download from the MD Anderson Department of Bioinformatics and Computational Biology at:
[http://bioinformatics.mdanderson.org/Supplements/Kornblau-AML-RPPA/aml-rppa.xls](http://bioinformatics.mdanderson.org/Supplements/Kornblau-AML-RPPA/aml-rppa.xls)

In this repository, we use a CSV-converted version of the dataset (`aml-rppa.csv`).

---

# AML Protein Network Experiments: Trans-GLasso and Trans-CLIME

This directory contains all scripts and data used to reproduce the AML subtype protein network analysis in the **Trans-GLasso** paper. The analysis compares network recovery across four AML subtypes using:

* **Trans-CLIME** (R implementation)
* **Trans-GLasso** (Python implementation)

---

## Execution Flow

Follow these steps to reproduce the results:

### 1. Prepare Raw Data

* Place the original AML RPPA data under:

  ```
  ./raw_data/
  ```

### 2. Preprocess the Data

* Center and extract protein features for each AML subtype:

  ```bash
  python data_preprocessing.py
  ```

### 3. Run Trans-GLasso (Python)

* Estimate precision and adjacency matrices for all subtypes:

  ```bash
  python run_AML_transglasso.py
  ```

### 4. Run Trans-CLIME (R)

* Estimate precision and adjacency matrices for all subtypes using:

  ```bash
  Rscript run_AML_transclime.R
  ```

#### Notes for Trans-CLIME:

* Make sure `CLIME-opt-0330.R` is in the same folder. This is the core implementation downloaded from the original paper:
  [https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333](https://www.tandfonline.com/doi/abs/10.1080/01621459.2022.2044333)
* The implementation requires the `fastclime` R package. An installable version is included:
  **`fastclime_1.4.1.1.tar.gz`**
* Install in R with:

  ```R
  install.packages("fastclime_1.4.1.1.tar.gz", repos = NULL, type = "source")
  ```

### 5. Visualize Results

* Generate the network plots from estimated adjacency matrices:

```bash
# For Trans-GLasso:
python visualize_AML_transglasso.py

# For Trans-CLIME:
python visualize_AML_transclime.py
```

Figures will be saved to:

```
./fig/AML_transglasso.pdf
./fig/AML_transclime.pdf
```

---

## Directory Structure

```
.
├── raw_data/                # Original AML RPPA data
├── processed_data/          # Centered subtype-specific feature matrices (.npy)
├── result_transglasso/      # Output from Trans-GLasso
├── result_transclime/       # Output from Trans-CLIME
├── fig/                     # Network visualization figures
├── CLIME-opt-0330.R         # Trans-CLIME implementation
├── fastclime_1.4.1.1.tar.gz # Installable fastclime R package
├── data_preprocessing.py
├── run_AML_transglasso.py
├── run_AML_transclime.R
├── visualize_AML_transglasso.py
├── visualize_AML_transclime.py
├── README.md
```

---

## Notes

* Protein targets used are from curated AML RPPA panels.
* Trans-CLIME implementation follows the original publication, adapted for AML use case.
