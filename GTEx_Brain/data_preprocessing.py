"""
data_preprocessing.py

This script preprocesses gene expression data from the GTEx brain tissues,
specifically filtering genes with GO:0021953 annotation and removing genes
with zero expression across any sample. It saves:
  - filtered gene names as CSV,
  - normalized data matrices (rows: samples, columns: genes) as .npy files,
  - full filtered gene expression tables as CSVs.

Requirements:
  - pandas, numpy
  - gene annotation file: genes_GO0021953.txt
  - GTEx expression files in raw_data/gene_tpm/

Output:
  - processed_data/filtered_gene_names.csv
  - processed_data/<tissue>.csv and <tissue>.npy for each tissue
"""

import pandas as pd
import numpy as np
import os

# ---------------------- Load GO-annotated gene list ---------------------- #
gene_names_pd = pd.read_csv("genes_GO0021953.txt", sep='\t', header=None)
gene_names_GO0021953 = [name.upper() for name in gene_names_pd.iloc[:, 1]]

# ---------------------- Define tissue list ---------------------- #
tissue_name_list = [
    'brain_amygdala', 'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia',
    'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex',
    'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus',
    'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia',
    'brain_spinal_cord_cervical_c-1', 'brain_substantia_nigra'
]

# ---------------------- Gene filtering across all tissues ---------------------- #
filtered_gene_names = set(gene_names_GO0021953)

for tissue_name in tissue_name_list:
    file_path = f"raw_data/gene_tpm/gene_tpm_2017-06-05_v8_{tissue_name}.gct.gz"
    data_pd = pd.read_csv(file_path, sep='\t', skiprows=2)

    samples = data_pd[data_pd['Description'].isin(filtered_gene_names)]

    # Retain only genes with non-zero expression across all samples
    keep_mask = (samples.iloc[:, 3:] != 0).all(axis=1)
    samples = samples[keep_mask]

    # Update filtered gene names to retain only common genes
    filtered_gene_names = set(samples['Description'])

print(f"Total number of filtered genes: {len(filtered_gene_names)}")

# ---------------------- Final data saving and normalization ---------------------- #
os.makedirs("processed_data", exist_ok=True)

for i, tissue_name in enumerate(tissue_name_list):
    file_path = f"raw_data/gene_tpm/gene_tpm_2017-06-05_v8_{tissue_name}.gct.gz"
    data_pd = pd.read_csv(file_path, sep='\t', skiprows=2)

    samples = data_pd[data_pd['Description'].isin(filtered_gene_names)]

    # Extract numeric expression values and normalize
    expression_data = samples.iloc[:, 3:].to_numpy(dtype="float").T
    expression_data = (expression_data - expression_data.mean(axis=0)) / expression_data.std(axis=0)

    # Save sorted gene names once
    if i == len(tissue_name_list) - 1:
        sorted_genes = samples['Description'].sort_values()
        sorted_genes.to_csv("processed_data/filtered_gene_names.csv", index=False, header=False)

    # Save normalized matrix to .npy
    np.save(f"processed_data/{tissue_name}.npy", expression_data)

    # Overwrite raw columns with normalized values, then save to .csv
    samples.iloc[:, 3:] = expression_data.T
    samples.to_csv(f"processed_data/{tissue_name}.csv", index=False)

    print(f"Tissue: {tissue_name:45} | Shape: {expression_data.shape}")
