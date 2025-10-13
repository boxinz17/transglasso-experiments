#!/usr/bin/env Rscript

# ---------------------------------------------------------------------
# run_simulation_transclime_unknownA.R
#
# This script runs the Trans-CLIME simulation for the unknown A setting.
# In this experiment, the support set A is unknown and varied in size (KA).
# Model-specific sample sizes are fixed. Evaluation is performed across 30 seeds.
#
# USAGE:
#   Rscript run_simulation_transclime_unknownA.R model_id=0 KA=3
#
# ARGUMENTS:
#   model_id : Integer in {0, 1, 2}, selects model1–model3
#   KA       : Number of selected source domains (1 ≤ KA ≤ 5)
#
# OUTPUT:
#   - Results saved to ../simulation_unknownA/result/step2/<model_name>/transclime_<model_name>_unknownA_KA=<KA>.csv
# ---------------------------------------------------------------------

args <- commandArgs(TRUE)
for (i in seq_along(args)) {
  eval(parse(text = args[[i]]))
}

library(RcppCNPy)
source('./CLIME-opt-0330.R')

# Model setup
model_list <- c("model1", "model2", "model3")
n_target_list <- c(500, 750, 100)
n_source_list <- c(1500, 2500, 500)

model_name <- model_list[model_id + 1]
n_target <- n_target_list[model_id + 1]
n_source <- n_source_list[model_id + 1]
exp_name <- "unknownA"
n_rep <- 30
A.size <- 5

cat("===============================================\n")
cat("Running Trans-CLIME: Model =", model_name, "\n")
cat("Number of selected sources (KA) =", KA, "\n")
cat("Target sample size  =", n_target, "\n")
cat("Source sample size  =", n_source, "\n")
cat("Number of seeds     =", n_rep, "\n")
cat("===============================================\n\n")

# Load seeds and true precision matrix
rd_seed_array <- npyLoad("./rd_seed_array.npy", type = "numeric")
Theta0_path <- paste0("./models/simulation_unknownA_", model_name, "_true_target.npy")
Theta0 <- npyLoad(Theta0_path)
p <- dim(Theta0)[1]

# Sample size vector
n.vec <- c(n_target, rep(n_source, A.size))

# Output directory
result_dir <- paste0("./result/", model_name, "/")
if (!dir.exists(result_dir)) {
  dir.create(result_dir, showWarnings = FALSE, recursive = TRUE)
}
result_path <- paste0(result_dir, "transclime_", model_name, "_", exp_name, "_KA=", KA, ".csv")

# Initialize results
frob_err <- numeric(n_rep)
frob_err_rela <- numeric(n_rep)

# Run simulation across seeds
for (r in 0:(n_rep - 1)) {
  cat(sprintf(">>> Iteration %d of %d\n", r + 1, n_rep))
  seed <- rd_seed_array[r + 1]

  # Load data
  data_path <- paste0("./simulation_data/", model_name, "/unknownA/", model_name,
                      "_", exp_name, "_KA=", KA, "_seed=", seed, ".npy")
  X.all <- npyLoad(data_path)

  # Step 1: Original clime for initialization
  const <- cv.clime(X.all[1:n.vec[1], ], nfold = 10)
  Theta.re0 <- Myfastclime.s(
    X = X.all[1:n.vec[1], ],
    Bmat = diag(1, p),
    lambda = const * 2 * sqrt(log(p) / n.vec[1])
  )
  Theta.hat0 <- Theta.re0$Theta.hat

  # Step 2: Oracle Trans-CLIME
  nA <- sum(n.vec[2:(A.size+1)])
  Omega.otl <- Trans.CLIME(
    X = X.all[1:n.vec[1], ],
    X.A = X.all[(n.vec[1] + 1):(n.vec[1] + nA), ],
    const = const,
    Theta.cl = Theta.hat0,
    agg = FALSE
  )

  # Step 3: Compute errors
  frob_err[r + 1] <- norm(Omega.otl - Theta0, type = "F")
  frob_err_rela[r + 1] <- frob_err[r + 1] / norm(Omega.otl, type = "F")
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
