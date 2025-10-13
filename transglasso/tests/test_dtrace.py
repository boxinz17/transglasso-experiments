import numpy as np
import matplotlib.pyplot as plt
from numpy.random import default_rng
from transglasso.dtrace import DTraceSolver, DTraceBIC, DTraceCV

def test_dtrace_all():
    d = 50
    n_target = 300
    n_source = 1000
    sparsity = 0.05
    seed = 12345
    rng = default_rng(seed)

    def generate_sparse_precision(d, sparsity, strength_range=(0.3, 0.6)):
        precision = np.eye(d)
        num_entries = int(sparsity * d * (d - 1) / 2)
        indices = rng.choice(d * (d - 1) // 2, size=num_entries, replace=False)

        tril_indices = np.tril_indices(d, k=-1)
        flat_idx = np.ravel_multi_index(tril_indices, (d, d))
        selected_pairs = np.unravel_index(flat_idx[indices], (d, d))

        for i, j in zip(*selected_pairs):
            value = rng.uniform(*strength_range) * rng.choice([-1, 1])
            precision[i, j] = precision[j, i] = value

        min_eig = np.min(np.linalg.eigvalsh(precision))
        if min_eig <= 0:
            precision += (abs(min_eig) + 0.1) * np.eye(d)
        return precision

    omega_target = generate_sparse_precision(d, sparsity)
    delta = generate_sparse_precision(d, sparsity)
    omega_source = omega_target + delta

    cov_target = np.linalg.inv(omega_target)
    cov_source = np.linalg.inv(omega_source)
    X_target = rng.multivariate_normal(np.zeros(d), cov_target, size=n_target)
    X_source = rng.multivariate_normal(np.zeros(d), cov_source, size=n_source)

    S_target = np.cov(X_target.T)
    S_source = np.cov(X_source.T)

    penal_param_list = np.array([10.0, 5.0, 1.0, 0.5, 0.1, 0.05, 0.01])
    penal_param_list *= np.sqrt(np.log(d) / min(n_target, n_source))

    # 1. Fixed Penalty
    print("==== DTraceSolver ====")
    fixed_penalty = penal_param_list[2]
    solver = DTraceSolver(cov_target=S_target, cov_source=S_source, penal_param=fixed_penalty)
    solver.train(print_info=True)

    est = solver.diff_network
    true = delta
    support_est = (np.abs(est) > 1e-6)
    support_true = (np.abs(true) > 1e-6)

    print("\n[Fixed Penalty Evaluation]")
    print(f"Frobenius norm error: {np.linalg.norm(est - true):.4f}")
    print(f"Relative error: {np.linalg.norm(est - true) / np.linalg.norm(true):.4f}")
    print(f"Hamming distance: {(support_est != support_true).sum()}")
    print(f"True positive edges: {(support_est & support_true).sum()}")
    print(f"Estimated sparsity: {support_est.sum()}, True sparsity: {support_true.sum()}")

    plt.plot(solver.loss)
    plt.title("D-Trace Loss (Fixed Penalty)")
    plt.xlabel("Iteration")
    plt.ylabel("Loss")
    plt.tight_layout()
    plt.grid(True)
    plt.show()

    # 2. BIC
    print("\n==== DTraceBIC ====")
    bic_solver = DTraceBIC(X_target, X_source, penal_param_list)
    bic_solver.bic(print_info=True)

    est_bic = bic_solver.best_model
    support_est_bic = (np.abs(est_bic) > 1e-6)

    print("\n[BIC Evaluation]")
    print(f"Frobenius norm error: {np.linalg.norm(est_bic - true):.4f}")
    print(f"Relative error: {np.linalg.norm(est_bic - true) / np.linalg.norm(true):.4f}")
    print(f"Hamming distance: {(support_est_bic != support_true).sum()}")
    print(f"True positive edges: {(support_est_bic & support_true).sum()}")
    print(f"Estimated sparsity: {support_est_bic.sum()}, True sparsity: {support_true.sum()}")

    plt.plot(penal_param_list, bic_solver.bic_error, marker='o')
    plt.xscale("log")
    plt.title("BIC Error vs Penalty")
    plt.xlabel("Penalty Parameter")
    plt.ylabel("BIC Error")
    plt.grid(True)
    plt.tight_layout()
    plt.show()

    # 3. CV
    print("\n==== DTraceCV ====")
    n_folds = 5
    cv_solver = DTraceCV(X_target, X_source, n_fold=n_folds, penal_param_list=penal_param_list)
    cv_solver.cv(print_info=True)

    cov_target_full = np.cov(X_target.T)
    cov_source_full = np.cov(X_source.T)
    solver_cv = DTraceSolver(cov_target=cov_target_full, cov_source=cov_source_full, penal_param=cv_solver.penal_param_cv)
    solver_cv.train(print_info=True)
    est_cv = solver_cv.diff_network
    support_est_cv = (np.abs(est_cv) > 1e-6)

    print("\n[CV Evaluation]")
    print(f"Frobenius norm error: {np.linalg.norm(est_cv - true):.4f}")
    print(f"Relative error: {np.linalg.norm(est_cv - true) / np.linalg.norm(true):.4f}")
    print(f"Hamming distance: {(support_est_cv != support_true).sum()}")
    print(f"True positive edges: {(support_est_cv & support_true).sum()}")
    print(f"Estimated sparsity: {support_est_cv.sum()}, True sparsity: {support_true.sum()}")

    plt.plot(cv_solver.cv_error.mean(0), marker="o")
    plt.title("CV Error vs Penalty (Avg over folds)")
    plt.xlabel("Penalty Index")
    plt.ylabel("CV Error")
    plt.tight_layout()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    test_dtrace_all()
