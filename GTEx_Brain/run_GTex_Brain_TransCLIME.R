# -----------------------------------------------------------
# run_GTex_Brain_transclime.R
#
# This script evaluates the Trans-CLIME method on GTEx brain 
# tissue gene expression data using 5-fold cross-validation.
#
# It computes prediction error for each fold and outputs:
#   - CV errors:    ./result/<tissue>_cv_error_transclime.csv
#   - Final Omega:  ./result/<tissue>_precision_transclime.csv
#
# Usage (from terminal):
#   Rscript run_GTex_Brain_transclime.R i_tissue=3
#
# Arguments:
#   i_tissue : Integer in 1 to 13 (R indexing) representing the
#              target tissue's position in tissue_name_list.
#
# Example:
#   Rscript run_GTex_Brain_transclime.R i_tissue=7
# -----------------------------------------------------------


# ------------------ Parse Arguments ------------------ #
args <- commandArgs(TRUE)
for (i in seq_along(args)) {
  eval(parse(text = args[[i]]))  # expects `i_tissue` to be defined
}

# ------------------ Libraries ------------------ #
source('./CLIME-opt-0330.R')
library(RcppCNPy)

# ------------------ Utility Function ------------------ #
prediction_error <- function(prec_mat, test_data, min_eigen = 1e-3) {
  # Compute prediction error (normalized negative log-likelihood)
  d <- ncol(prec_mat)
  
  Omega <- 0.5 * (prec_mat + t(prec_mat))  # symmetrize
  ev <- eigen(Omega)
  Omega <- ev$vectors %*% diag(pmax(ev$values, min_eigen)) %*% t(ev$vectors)
  
  emp_cov <- cov(test_data)
  log_det <- determinant(Omega, logarithm = TRUE)$modulus[1]
  
  (sum(diag(emp_cov %*% Omega)) - log_det) / (2 * d) + log(2 * pi) / 2
}

# ------------------ Configuration ------------------ #
n_fold <- 5
tissue_name_list <- c(
  'brain_amygdala', 'brain_anterior_cingulate_cortex_ba24', 'brain_caudate_basal_ganglia', 
  'brain_cerebellar_hemisphere', 'brain_cerebellum', 'brain_cortex', 
  'brain_frontal_cortex_ba9', 'brain_hippocampus', 'brain_hypothalamus', 
  'brain_nucleus_accumbens_basal_ganglia', 'brain_putamen_basal_ganglia', 
  'brain_spinal_cord_cervical_c-1', 'brain_substantia_nigra'
)

tissue_name <- tissue_name_list[i_tissue]
cat("Method: Trans-CLIME\n")
cat(sprintf("Target tissue: %s\n", tissue_name))

# ------------------ Load Data ------------------ #
target_data <- npyLoad(paste0('./processed_data/', tissue_name, '.npy'))
d <- ncol(target_data)
n_target <- nrow(target_data)

source_data <- do.call(rbind, lapply(seq_along(tissue_name_list), function(j) {
  if (j != i_tissue) npyLoad(paste0('./processed_data/', tissue_name_list[j], '.npy')) else NULL
}))
nA <- nrow(source_data)

# ------------------ Load Shuffled Index ------------------ #
shuffled_index <- npyLoad(paste0('./shuffled_index/shuffled_index_', tissue_name, '_R.npy'), type = 'numeric') + 1

# ------------------ Generate Fold Indices ------------------ #
n_sample_fold <- floor(n_target / n_fold)
cut_points <- c(seq(1, by = n_sample_fold, length.out = n_fold), n_target + 1)

# ------------------ Cross-Validation ------------------ #
cv_error <- numeric(n_fold)

for (k_fold in 1:n_fold) {
  cat(sprintf("\nStarting fold %d of %d...\n", k_fold, n_fold))
  
  test_idx <- shuffled_index[cut_points[k_fold]:(cut_points[k_fold + 1] - 1)]
  test_mask <- rep(FALSE, n_target)
  test_mask[test_idx] <- TRUE
  train_mask <- !test_mask
  
  target_train <- target_data[train_mask, ]
  target_test  <- target_data[test_mask, ]
  
  # Dantzig selector parameter via 10-fold CV
  const <- cv.clime(target_train, nfold = 10)
  
  # Initial CLIME estimate
  Theta.re0 <- Myfastclime.s(
    X = target_train,
    Bmat = diag(1, d),
    lambda = const * 2 * sqrt(log(d) / nrow(target_train))
  )
  Theta.hat0 <- Theta.re0$Theta.hat
  
  # Trans-CLIME estimate
  Omega.otl <- Trans.CLIME(
    X = target_train,
    X.A = source_data,
    const = const,
    Theta.cl = Theta.hat0,
    agg = FALSE
  )
  
  # Compute prediction error
  cv_error[k_fold] <- prediction_error(Omega.otl, target_test)
  cat(sprintf("Fold %d | CV Prediction Error: %.3f\n", k_fold, cv_error[k_fold]))
}

# ---- Print average CV error ---- #
mean_cv_error <- mean(cv_error)
cat(sprintf("\nAverage CV Prediction Error (Trans-CLIME): %.3f\n", mean_cv_error))

# ------------------ Save Results ------------------ #
# Ensure output directory exists
if (!dir.exists('./result')) {
  dir.create('./result', recursive = TRUE)
}

cv_result_path <- paste0('./result/', tissue_name, '_cv_error_transclime.csv')
omega_result_path <- paste0('./result/', tissue_name, '_precision_transclime.csv')

write.table(cv_error, file = cv_result_path, row.names = FALSE, col.names = FALSE, sep = ",")
write.matrix(Omega.otl, file = omega_result_path, sep = ",")
