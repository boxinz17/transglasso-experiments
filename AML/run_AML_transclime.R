# ---------------------------------------------------------------
# Trans-CLIME Estimation Script for AML Protein Network
#
# This script applies the Trans-CLIME algorithm to estimate 
# the precision matrix and adjacency graph for each AML subtype,
# using the remaining subtypes as sources.
#
# INPUT:
#   - Processed data files in './processed_data/' (NumPy .npy format)
#   - Trans-CLIME implementation: CLIME-opt-0330.R
#
# OUTPUT (for each target subtype):
#   - Estimated precision matrix: ./result_transclime/subtype_<target>_precision_matrix.npy
#   - Estimated adjacency matrix: ./result_transclime/subtype_<target>_adjacency_matrix.npy
# ---------------------------------------------------------------

# ------------------------ Setup ------------------------ #
source('./CLIME-opt-0330.R')
library(RcppCNPy)
library(reticulate)
np <- import("numpy")

# Create result directory if needed
if (!dir.exists("result_transclime")) {
  dir.create("result_transclime")
}

# List of all AML subtypes
subtype_list <- c('M0', 'M1', 'M2', 'M4')

# ---------------- Utility Functions ---------------- #
count_nonzero_offdiag <- function(mat) {
  if (!is.matrix(mat)) stop("Input must be a matrix.")
  if (nrow(mat) != ncol(mat)) stop("Matrix must be square.")
  off_diag <- row(mat) != col(mat)
  sum(mat[off_diag] != 0)
}

top20_binary_matrix <- function(input_matrix) {
  diag(input_matrix) <- 0
  upper_tri_vals <- input_matrix[upper.tri(input_matrix)]
  cutoff <- sort(abs(upper_tri_vals), decreasing = TRUE)[20]
  
  binary_matrix <- matrix(0, nrow = nrow(input_matrix), ncol = ncol(input_matrix))
  binary_matrix[abs(input_matrix) >= cutoff & upper.tri(input_matrix)] <- 1
  binary_matrix <- binary_matrix + t(binary_matrix)
  return(binary_matrix)
}

# ---------------- Main Loop Over Subtypes ---------------- #
for (target_type in subtype_list) {
  cat(sprintf("\n========== Target Subtype: %s ==========\n", target_type))
  
  # Determine source subtypes
  source_types <- setdiff(subtype_list, target_type)
  
  # Load target data
  data_target <- npyLoad(sprintf('./processed_data/subtype_%s.npy', target_type))
  n_target <- nrow(data_target)
  p <- ncol(data_target)
  
  # Initialize combined data matrix and sample size vector
  X.all <- data_target
  n.vec <- rep(0, length(subtype_list))
  n.vec[1] <- n_target
  
  i <- 1
  for (s_type in source_types) {
    i <- i + 1
    data_source <- npyLoad(sprintf('./processed_data/subtype_%s.npy', s_type))
    X.all <- rbind(X.all, data_source)
    n.vec[i] <- nrow(data_source)
  }
  
  nA <- sum(n.vec[-1])  # Total number of source samples
  
  # ---------------- Trans-CLIME Estimation ---------------- #
  const.v <- seq(1, 0, by = -0.02)
  for (const in const.v) {
    # Step 1: Initial estimator (CLIME on target only)
    Theta.re0 <- Myfastclime.s(
      X = X.all[1:n.vec[1], ],
      Bmat = diag(1, p),
      lambda = const * 2 * sqrt(log(p) / n.vec[1])
    )
    Theta.hat0 <- Theta.re0$Theta.hat
    
    # Step 2: Oracle Trans-CLIME
    Omega.otl <- Trans.CLIME(
      X = X.all[1:n.vec[1], ],
      X.A = X.all[(n.vec[1] + 1):(n.vec[1] + nA), ],
      const = const,
      Theta.cl = Theta.hat0,
      agg = FALSE
    )
    
    # Stop early if sparsity condition is met
    if (count_nonzero_offdiag(Omega.otl) >= 40) {
      break
    }
  }
  
  # ---------------- Save Results ---------------- #
  adj_mat <- top20_binary_matrix(Omega.otl)
  
  np$save(sprintf("result_transclime/subtype_%s_precision_matrix.npy", target_type), Omega.otl)
  np$save(sprintf("result_transclime/subtype_%s_adjacency_matrix.npy", target_type), adj_mat)
  
  cat(sprintf("Saved results for subtype %s\n", target_type))
}
