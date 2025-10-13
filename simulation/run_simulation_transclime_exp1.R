#!/usr/bin/env Rscript

# ---------------------------------------------------------------------
# run_simulation_transclime_exp1.R
#
# This script runs Experiment 1 of the Trans-CLIME simulation suite.
# In this experiment, the target sample size is varied while the source
# sample size is fixed for each model. The script evaluates performance
# over 30 random seeds internally.
#
# USAGE:
#   Rscript run_simulation_transclime_exp1.R model_id=0 n_target=150
#
# ARGUMENTS:
#   model_id  : Integer in {0, 1, 2, 3}, selects model1–model4
#   n_target  : Target sample size (integer)
#
# OUTPUT:
#   - Results saved to ./result/<model_name>/<exp_name>/
# ---------------------------------------------------------------------

args <- commandArgs(TRUE)
for (i in seq_along(args)) {
  eval(parse(text = args[[i]]))
}

library(RcppCNPy)
source('./CLIME-opt-0330.R')

# Model configuration
model_list <- c("model1", "model2", "model3", "model4")
n_source_list <- c(1000, 2000, 1000, 1000)
model_name <- model_list[model_id + 1]
n_source <- n_source_list[model_id + 1]
exp_name <- "exp1"
K <- 5
A.size <- K
n_rep <- 30

cat("===============================================\n")
cat("Running Trans-CLIME: Model =", model_name, "\n")
cat("Target sample size  =", n_target, "\n")
cat("Source sample size  =", n_source, "\n")
cat("Number of seeds     =", n_rep, "\n")
cat("===============================================\n\n")

# Load the true precision matrix
Theta0_path <- paste0("./models/Theta0_", model_name, ".npy")
Theta0 <- npyLoad(Theta0_path)
p <- dim(Theta0)[1]

# Sample size vector: first for target, then K sources
n.vec <- c(n_target, rep(n_source, K))

# Output directory
result_dir <- paste0("./result/", model_name, "/")
if (!dir.exists(result_dir)) {
  dir.create(result_dir, showWarnings = FALSE, recursive = TRUE)
}
result_path <- paste0(result_dir, "transclime_", model_name, "_exp1_","ntarget=", n_target, ".csv")


# Initialize results
frob_err <- numeric(n_rep)
frob_err_rela <- numeric(n_rep)

# Run simulation across seeds
for (r in 0:(n_rep - 1)) {
  cat(sprintf(">>> Iteration %d of %d\n", r + 1, n_rep))

  # Load simulated data
  data_path <- paste0("./simulation_data/", model_name, "/", exp_name, "/simulation_data_ntarget=", n_target, "_irand=", r, ".npy")
  X.all <- npyLoad(data_path)

  # Step 1: Cross-validated lambda for CLIME
  const <- cv.clime(X.all[1:n.vec[1], ], nfold = 10)

  # Step 2: Estimate initial CLIME on target data
  Theta.re0 <- Myfastclime.s(
    X = X.all[1:n.vec[1], ],
    Bmat = diag(1, p),
    lambda = const * 2 * sqrt(log(p) / n.vec[1])
  )
  Theta.hat0 <- Theta.re0$Theta.hat

  # Step 3: Oracle Trans-CLIME
  nA <- sum(n.vec[2:(A.size + 1)])
  Omega.otl <- Trans.CLIME(
    X = X.all[1:n.vec[1], ],
    X.A = X.all[(n.vec[1] + 1):(n.vec[1] + nA), ],
    const = const,
    Theta.cl = Theta.hat0,
    agg = FALSE
  )

  # Step 4: Compute errors
  frob_err[r + 1] <- norm(Omega.otl - Theta0, type = "F")
  frob_err_rela[r + 1] <- frob_err[r + 1] / norm(Theta0, type = "F")
}

# Save results
simulation_result <- data.frame(Frob = frob_err, Frob_relative = frob_err_rela)
write.table(simulation_result, result_path, col.names = FALSE, row.names = FALSE, sep = ",")

# Summary print
cat("\n===============================================\n")
cat("Simulation completed for", model_name, "\n")
cat("Results saved to:", result_path, "\n")
cat("Average Frobenius norm error      :", round(mean(frob_err), 4), "\n")
cat("Average relative Frobenius error :", round(mean(frob_err_rela), 4), "\n")
cat("===============================================\n")
