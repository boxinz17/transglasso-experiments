"""
data_preprocessing.py

This script performs preprocessing for the AML RPPA dataset used in the Trans-Glasso real-data analysis.
For each selected AML subtype (M0, M1, M2, M4), it extracts protein expression values, centers each feature,
and saves the processed data as a NumPy array.

INPUT:
    - raw_data/aml-rppa.csv: Raw protein expression data. Must include 'FAB' subtype annotations.

OUTPUT:
    - processed_data/subtype_<X>.npy: Centered expression matrix for each subtype X in {M0, M1, M2, M4}.

USAGE:
    python data_preprocessing.py
"""

import pandas as pd
import numpy as np
import os

# -------------------------- Configuration -------------------------- #
# List of proteins selected for the analysis
protein_list = [
    'AKT', 'AKT.p308', 'AKT.p473', 'BAD', 'BAD.p112', 'BAD.p136', 'BAD.p155',
    'BAX', 'BCL2', 'BCLXL', 'CCND1', 'GSK3', 'GSK3.p', 'MYC', 'PTEN', 'PTEN.p',
    'TP53', 'XIAP'
]

# AML subtypes to process
subtype_name_list = ['M0', 'M1', 'M2', 'M4']

# Input CSV path
input_path = "raw_data/aml-rppa.csv"

# Output directory for processed data
output_dir = "processed_data"
os.makedirs(output_dir, exist_ok=True)

# -------------------------- Main Processing -------------------------- #
# Load raw dataset
data_pd = pd.read_csv(input_path, sep=',')

# Process each subtype separately
for subtype_name in subtype_name_list:
    # Filter by subtype and extract protein columns
    data = data_pd[data_pd['FAB'] == subtype_name]
    data = data.loc[:, protein_list]

    # Convert to numpy array and center each column (feature-wise)
    data_array = data.to_numpy(dtype='float')
    data_centered = data_array - data_array.mean(axis=0)

    # Save centered matrix to file
    output_path = os.path.join(output_dir, f"subtype_{subtype_name}.npy")
    np.save(output_path, data_centered)
