import numpy as np
from transglasso.transmtglasso import TransMTGLasso

def simulate_and_run_transmtglasso():
    # ---------------------- Simulate Precision Matrices ---------------------- #
    K = 3  # number of source domains
    d = 10  # dimension of the precision matrices
    n_target = 300
    n_source = 1000

    rng = np.random.default_rng(seed=0)

    # Create shared component (banded structure)
    shared = np.diag(np.ones(d))
    for i in range(d - 1):
        shared[i, i+1] = shared[i+1, i] = 0.4

    # Create differential components for each task
    diffs = np.zeros((K + 1, d, d))
    for k in range(K + 1):
        mask = rng.choice([0, 1], size=(d, d), p=[0.9, 0.1])
        noise = rng.normal(scale=0.1, size=(d, d)) * mask
        noise = np.triu(noise, 1)
        diffs[k] = noise + noise.T

    # Generate precision matrices and ensure they are PD
    precs = np.zeros((K + 1, d, d))
    for k in range(K + 1):
        prec_k = shared + diffs[k]
        prec_k += (0.1 + np.abs(np.min(np.linalg.eigvalsh(prec_k)))) * np.eye(d)
        precs[k] = prec_k

    # ---------------------- Generate Empirical Covariances ---------------------- #
    covs = np.zeros((K + 1, d, d))
    covs[0] = np.cov(rng.multivariate_normal(np.zeros(d), np.linalg.inv(precs[0]), size=n_target).T)
    for k in range(K):
        covs[k+1] = np.cov(rng.multivariate_normal(np.zeros(d), np.linalg.inv(precs[k+1]), size=n_source).T)

    # ---------------------- Run Trans-MT-Glasso ---------------------- #
    alphas = np.array([n_target] + [n_source] * K, dtype=float)
    alphas /= alphas.sum()

    penal_param_lasso = 0.1 * np.sqrt(np.log(d) / (n_target + K * n_source))
    model = TransMTGLasso(
        covs=covs,
        penal_param_lasso=penal_param_lasso,
        alphas=alphas,
        penal_param_admm=1.0,
        eps_abs=1e-4,
        eps_rel=1e-4,
        max_iter=5000
    )
    model.train(print_info=True)

    # ---------------------- Evaluate Estimation Error ---------------------- #
    estimated = model.precision_matrices
    error_mat = estimated - precs
    frob_err_sq = sum(alphas[k] * np.linalg.norm(error_mat[k], "fro")**2 for k in range(K + 1))
    frob_err = np.sqrt(frob_err_sq)
    rel_frob_err = frob_err / np.sqrt(np.sum([alphas[k] * np.linalg.norm(precs[k], 'fro')**2 for k in range(K + 1)]))

    print("\nEvaluation Results")
    print("------------------")
    print(f"Frobenius norm error: {frob_err:.4f}")
    print(f"Relative Frobenius error: {rel_frob_err:.4f}")
    print(f"Time used: {model.time_used:.2f} seconds")

if __name__ == "__main__":
    simulate_and_run_transmtglasso()
