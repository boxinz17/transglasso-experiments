import numpy as np
from transglasso.transglasso import TransGLasso, TransGLassoMS

def simulate_and_run_transglasso():
    rng = np.random.default_rng(seed=12345)

    # Problem setup
    K = 3                # number of source domains
    d = 30               # number of variables
    n_target = 200       # sample size for target
    n_source = 600       # sample size for each source

    # Generate shared precision matrix (banded)
    shared_precision = np.eye(d)
    for i in range(d - 1):
        shared_precision[i, i + 1] = shared_precision[i + 1, i] = 0.4
    for i in range(d - 2):
        shared_precision[i, i + 2] = shared_precision[i + 2, i] = 0.2

    # Generate differential structures for sources
    true_precisions = np.zeros((K + 1, d, d))
    true_precisions[0] = shared_precision.copy()  # target

    for k in range(1, K + 1):
        diff = np.zeros((d, d))
        indices = rng.choice(np.arange(d**2), size=int(0.05 * d**2), replace=False)
        for idx in indices:
            i, j = divmod(idx, d)
            if i != j:
                val = rng.uniform(-0.3, 0.3)
                diff[i, j] = diff[j, i] = val
        true_precisions[k] = shared_precision + diff

    # Ensure all precision matrices have min eigenvalue >= 0.1
    eig_min_global = min(np.min(np.linalg.eigvalsh(true_precisions[k])) for k in range(K + 1))
    if eig_min_global < 1e-1:
        shift = (1e-1 - eig_min_global + 1e-6)
        identity_shift = np.eye(d) * shift
        for k in range(K + 1):
            true_precisions[k] += identity_shift

    # Invert to get covariances
    covs_true = np.linalg.inv(true_precisions)

    # Simulate data
    target_data = rng.multivariate_normal(np.zeros(d), covs_true[0], size=n_target)
    source_data = [rng.multivariate_normal(np.zeros(d), covs_true[k+1], size=n_source) for k in range(K)]

    # Compute empirical covariances
    covs_empirical = np.zeros((K + 1, d, d))
    covs_empirical[0] = np.cov(target_data.T)
    for k in range(K):
        covs_empirical[k + 1] = np.cov(source_data[k].T)

    # Compute alphas
    alphas = np.array([n_target] + [n_source] * K, dtype=float)
    alphas /= alphas.sum()

    # Run TransGLasso
    penal_param_dtrace = np.ones(K) * 0.5 * np.sqrt(np.log(d) / min(n_target, n_source))
    penal_param_transmtglasso = 0.05 * np.sqrt(np.log(d) / (n_target + K * n_source))
    model = TransGLasso(covs=covs_empirical,
                        penal_param_dtrace=penal_param_dtrace,
                        penal_param_transmtglasso=penal_param_transmtglasso,
                        alphas=alphas,
                        penal_param_admm=1.0)
    model.train()

    # Evaluate TransGLasso
    frob_err_transglasso = np.linalg.norm(model.precision_matrix_target - true_precisions[0])
    rel_frob_err_transglasso = frob_err_transglasso / np.linalg.norm(true_precisions[0])
    print()
    print("TransGLasso Frobenius error: {:.4f}".format(frob_err_transglasso))
    print("TransGLasso Relative Frobenius error: {:.4f}".format(rel_frob_err_transglasso))
    print()  # extra space

    # Run TransGLassoMS (model selection)
    penal_param_dtrace_list = np.array([10.0, 1.0, 0.1, 0.01]) * np.sqrt(np.log(d) / min(n_target, n_source))
    penal_param_transmtglasso_list = np.array([1.0, 0.1, 0.01, 0.001]) * np.sqrt(np.log(d) / (n_target + K * n_source))

    model_ms = TransGLassoMS(target_data=target_data,
                              source_data=source_data,
                              penal_param_dtrace_list=penal_param_dtrace_list,
                              penal_param_transmtglasso_list=penal_param_transmtglasso_list,
                              penal_param_admm=1.0)
    model_ms.model_selction(method="BIC")

    frob_err_ms = np.linalg.norm(model_ms.precision_matrix_target - true_precisions[0])
    rel_frob_err_ms = frob_err_ms / np.linalg.norm(true_precisions[0])
    print()
    print("TransGLassoMS (BIC) Frobenius error: {:.4f}".format(frob_err_ms))
    print("TransGLassoMS (BIC) Relative Frobenius error: {:.4f}".format(rel_frob_err_ms))


if __name__ == "__main__":
    simulate_and_run_transglasso()