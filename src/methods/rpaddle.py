import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def calculate_inverse_sqrt_covariance(covariance_matrix, eps=1e-1, clamp=1e-10):
    """
    Calculate the inverse square root of a covariance matrix using SVD.
    
    Args:
        covariance_matrix (torch.Tensor): Covariance matrix of shape (n_features, n_features).
        support multiple matrices with shape (..., n_features, n_features).
    Returns:
        torch.Tensor: Inverse square root of the covariance matrix.
    """
    
    assert covariance_matrix.shape[-1] == covariance_matrix.shape[-2], f"Input must be square matrices, got {covariance_matrix.shape}"

    A_sym = 0.5 * (covariance_matrix + covariance_matrix.transpose(-1, -2))

    # A_sym += eps * torch.eye(A_sym.size(-1), device=A_sym.device)

    eigvals, eigvecs = torch.linalg.eigh(A_sym)
    
    eigvals = torch.clamp(eigvals, min=clamp)
    
    D_inv_sqrt = torch.diag_embed(eigvals.pow(-0.5))

    # A^{-1/2} = Q Λ^{-1/2} Q^T
    A_inv_sqrt = eigvecs @ D_inv_sqrt @ eigvecs.transpose(-1, -2)
    
    return A_inv_sqrt

import time

import torch
import torch.nn.functional as F

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
)


# ============================================================
# Low-rank Q construction
# ============================================================

def build_low_rank_q(
    support_set_all,
    support_labels,
    N_way,
    K_shot,
    D,
    cov_coef,
    q_estimation,
    device,
    eigenvalue_floor=1e-9,
    alpha_trace = 1.0
):
    """
    Construct an implicit representation of

        Q_k = C_hat_k^{-1/2}

    without explicitly constructing D x D covariance matrices
    or D x D precision-root matrices for low-rank variants.

    Supported q_estimation
    ----------------------
    "identity"
        Q_k = I.

    "diagonal"
        C_hat_k =
            (1-gamma) diag(C_k^S) + gamma I.

    "full"
        Current RPADDLE covariance:
            C_hat_k =
            (1-gamma) C_k^S + gamma I.

    "trace_class"
        Class-specific trace shrinkage:
            C_hat_k =
            (1-gamma) C_k^S
            + gamma * tr(C_k^S) / D * I.

    "trace_global"
        Shared trace shrinkage:
            C_hat_k =
            (1-gamma) C_k^S
            + gamma
              * tr(sum_j C_j^S) / (N_way * D)
              * I.

    Returns
    -------
    q_repr : dict
        Implicit representation of Q.

    logdet_Q : Tensor, shape [N_way]
        log det(Q_k).
    """

    dtype = torch.float64

    valid_modes = {
        "identity",
        "diagonal",
        "full",
        "trace_class",
        "trace_global",
    }

    if q_estimation not in valid_modes:
        raise ValueError(
            f"Unknown q_estimation='{q_estimation}'. "
            f"Available options are: {sorted(valid_modes)}"
        )

    # ========================================================
    # Identity
    # ========================================================

    if q_estimation == "identity" or K_shot == 1:

        q_repr = {
            "type": "identity",
        }

        logdet_Q = torch.zeros(
            N_way,
            device=device,
            dtype=dtype,
        )

        return q_repr, logdet_Q

    # ========================================================
    # Centered support features
    #
    # X_k : [K_shot, D]
    #
    # C_k = X_k^T X_k / (K_shot - 1)
    #
    # We never explicitly construct C_k here.
    # ========================================================

    centered_supports = []

    for k in range(N_way):

        features_k = support_set_all[
            support_labels == k
        ].to(
            device=device,
            dtype=dtype,
        )

        if features_k.shape[0] < 2:
            raise ValueError(
                f"Class {k} has fewer than 2 support samples."
            )

        centered_k = (
            features_k
            - features_k.mean(
                dim=0,
                keepdim=True,
            )
        )

        centered_supports.append(
            centered_k
        )

    # ========================================================
    # Diagonal Q
    #
    # No SVD is required.
    # ========================================================

    if q_estimation == "diagonal":

        q_diag_list = []
        logdet_list = []

        for centered_k in centered_supports:

            # ------------------------------------------------
            # Diagonal of sample covariance:
            #
            # diag(C_k)
            # =
            # sum_i (x_i - mean)^2 / (K-1)
            # ------------------------------------------------

            variance_k = (
                centered_k.pow(2).sum(dim=0)
                / (
                    centered_k.shape[0] - 1
                )
            )

            # ------------------------------------------------
            # Current diagonal shrinkage:
            #
            # (1-gamma) diag(C_k) + gamma I
            # ------------------------------------------------

            regularized_variance = (
                (1.0 - cov_coef)
                * variance_k
                + cov_coef
            )

            # Eigenvalue clipping
            regularized_variance = (
                regularized_variance.clamp_min(
                    eigenvalue_floor
                )
            )

            # ------------------------------------------------
            # Q = C_hat^{-1/2}
            # ------------------------------------------------

            q_diag_k = (
                regularized_variance.rsqrt()
            )

            q_diag_list.append(
                q_diag_k
            )

            # ------------------------------------------------
            # log det(Q)
            # ------------------------------------------------

            logdet_k = (
                torch.log(
                    q_diag_k
                ).sum()
            )

            logdet_list.append(
                logdet_k
            )

        q_diag = torch.stack(
            q_diag_list,
            dim=0,
        )

        logdet_Q = torch.stack(
            logdet_list,
            dim=0,
        )

        q_repr = {
            "type": "diagonal",
            "q_diag": q_diag,
        }

        return q_repr, logdet_Q

    # ========================================================
    # Low-rank covariance variants
    #
    # Thin SVD:
    #
    # X_k = U_k S_k V_k^T
    #
    # therefore
    #
    # C_k
    # =
    # V_k diag(S_k^2/(K_shot-1)) V_k^T.
    #
    # Since K_shot << D, only a K_shot x D SVD is needed.
    # ========================================================

    V_list = []
    covariance_eigenvalue_list = []
    covariance_trace_list = []

    for centered_k in centered_supports:

        # ----------------------------------------------------
        # centered_k:
        #
        # [K_shot, D]
        #
        # full_matrices=False prevents construction of a
        # full D x D basis.
        # ----------------------------------------------------

        _, singular_values, Vh = torch.linalg.svd(
            centered_k,
            full_matrices=False,
        )

        # ----------------------------------------------------
        # Nonzero / low-rank covariance eigenvalues
        #
        # lambda_i(C)
        # =
        # sigma_i(X)^2 / (K_shot - 1)
        # ----------------------------------------------------

        covariance_eigenvalues = (
            singular_values.pow(2)
            / (
                centered_k.shape[0] - 1
            )
        )

        # ----------------------------------------------------
        # V_k
        #
        # [D, r]
        #
        # with r <= K_shot
        # ----------------------------------------------------

        V_k = Vh.transpose(
            -2,
            -1,
        )

        V_list.append(
            V_k
        )

        covariance_eigenvalue_list.append(
            covariance_eigenvalues
        )

        # tr(C) = sum eigenvalues
        covariance_trace_list.append(
            covariance_eigenvalues.sum()
        )

    # ========================================================
    # Stack classes
    # ========================================================

    V = torch.stack(
        V_list,
        dim=0,
    )

    covariance_eigenvalues = torch.stack(
        covariance_eigenvalue_list,
        dim=0,
    )

    covariance_traces = torch.stack(
        covariance_trace_list,
        dim=0,
    )

    # Shapes:
    #
    # V:
    # [N_way, D, r]
    #
    # covariance_eigenvalues:
    # [N_way, r]
    #
    # covariance_traces:
    # [N_way]

    r = covariance_eigenvalues.shape[-1]

    # ========================================================
    # Isotropic part of regularized covariance
    #
    # General form:
    #
    # C_hat =
    # (1-gamma) C
    # + lambda_k I
    # ========================================================

    if q_estimation == "full":

        # ----------------------------------------------------
        # C_hat =
        # (1-gamma) C
        # + gamma I
        # ----------------------------------------------------

        isotropic_term = torch.full(
            (N_way,),
            float(cov_coef),
            device=device,
            dtype=dtype,
        )

    elif q_estimation == "trace_class":

        # ----------------------------------------------------
        # C_hat =
        # (1-gamma) C
        # +
        # gamma tr(C_k)/D I
        # ----------------------------------------------------

        isotropic_term = (
            cov_coef
            * covariance_traces
            / D
        )

    elif q_estimation == "trace_global":

        # ----------------------------------------------------
        # Global scale:
        #
        # tr(sum_k C_k)
        # ----------------
        #   N_way * D
        # ----------------------------------------------------

        global_trace_scale = (
            covariance_traces.sum()
            / (
                N_way * D
            )
        )

        isotropic_term = (
            torch.ones(
                N_way,
                device=device,
                dtype=dtype,
            )
            * cov_coef
            * global_trace_scale
            * alpha_trace
        )

    else:
        raise RuntimeError(
            f"Unexpected q_estimation mode: "
            f"{q_estimation}"
        )

    # ========================================================
    # Eigenvalue clipping for orthogonal complement
    # ========================================================

    isotropic_term_clipped = (
        isotropic_term.clamp_min(
            eigenvalue_floor
        )
    )

    # ========================================================
    # Eigenvalues inside support-derived subspace
    #
    # lambda_hat_ki =
    #
    # (1-gamma) lambda_ki(C)
    # + lambda_k
    # ========================================================

    regularized_eigenvalues = (
        (1.0 - cov_coef)
        * covariance_eigenvalues
        + isotropic_term.unsqueeze(-1)
    )

    regularized_eigenvalues = (
        regularized_eigenvalues.clamp_min(
            eigenvalue_floor
        )
    )

    # ========================================================
    # Low-rank formula for Q
    #
    # Q_k =
    #
    # q0_k I
    # +
    # V_k diag(delta_k) V_k^T
    #
    # where
    #
    # q0_k =
    # lambda_k^{-1/2}
    #
    # delta_ki =
    #
    # lambda_hat_ki^{-1/2}
    # -
    # lambda_k^{-1/2}
    # ========================================================

    q0 = (
        isotropic_term_clipped.rsqrt()
    )

    delta = (
        regularized_eigenvalues.rsqrt()
        - q0.unsqueeze(-1)
    )

    # ========================================================
    # Analytical log determinant
    #
    # Since
    #
    # Q = C_hat^{-1/2},
    #
    # log |Q|
    #
    # =
    # -1/2 log |C_hat|.
    #
    # Therefore:
    #
    # log |Q_k|
    #
    # =
    # -1/2 [
    #
    #   (D-r) log(lambda_k)
    #
    #   +
    #
    #   sum_i log(lambda_hat_ki)
    #
    # ]
    #
    # This removes torch.linalg.slogdet(Q).
    # ========================================================

    logdet_Q = -0.5 * (
        (D - r)
        * torch.log(
            isotropic_term_clipped
        )
        + torch.log(
            regularized_eigenvalues
        ).sum(
            dim=-1
        )
    )

    q_repr = {
        "type": "low_rank",
        "V": V,
        "q0": q0,
        "delta": delta,
    }

    return (
        q_repr,
        logdet_Q,
    )


# ============================================================
# Apply Q_k to all samples
# ============================================================

def apply_q_to_all_samples(
    x,
    q_repr,
    N_way,
):
    """
    Compute

        x_n Q_k

    for every sample n and every class k.

    Input
    -----
    x:
        [N, D]

    Output
    ------
    zQ:
        [N, N_way, D]
    """

    q_type = q_repr["type"]

    # ========================================================
    # Identity
    # ========================================================

    if q_type == "identity":

        return (
            x.unsqueeze(1)
            .expand(
                -1,
                N_way,
                -1,
            )
        )

    # ========================================================
    # Diagonal
    # ========================================================

    if q_type == "diagonal":

        q_diag = q_repr[
            "q_diag"
        ]

        return (
            x.unsqueeze(1)
            * q_diag.unsqueeze(0)
        )

    # ========================================================
    # Low-rank
    #
    # Q_k =
    #
    # q0_k I
    # +
    # V_k Delta_k V_k^T
    #
    #
    # Therefore:
    #
    # x Q_k
    #
    # =
    # q0_k x
    # +
    # (x V_k) Delta_k V_k^T
    # ========================================================

    if q_type == "low_rank":

        V = q_repr[
            "V"
        ]

        q0 = q_repr[
            "q0"
        ]

        delta = q_repr[
            "delta"
        ]

        # ----------------------------------------------------
        # Projection:
        #
        # [N,D]
        # x
        # [K,D,r]
        #
        # ->
        #
        # [N,K,r]
        # ----------------------------------------------------

        projection = torch.einsum(
            "nd,kdr->nkr",
            x,
            V,
        )

        # Apply low-rank eigenvalue correction
        projection = (
            projection
            * delta.unsqueeze(0)
        )

        # ----------------------------------------------------
        # Back projection:
        #
        # [N,K,r]
        # x
        # [K,D,r]
        #
        # ->
        #
        # [N,K,D]
        # ----------------------------------------------------

        correction = torch.einsum(
            "nkr,kdr->nkd",
            projection,
            V,
        )

        # ----------------------------------------------------
        # Isotropic component:
        #
        # q0_k * x
        # ----------------------------------------------------

        base = (
            x.unsqueeze(1)
            * q0.view(
                1,
                -1,
                1,
            )
        )

        return (
            base
            + correction
        )

    raise RuntimeError(
        f"Unknown Q representation type: "
        f"{q_type}"
    )


# ============================================================
# Apply Q_k to each corresponding class prototype
# ============================================================

def apply_q_to_class_means(
    means,
    q_repr,
):
    """
    Compute

        mean_k Q_k

    for each class k.

    Input
    -----
    means:
        [N_way, D]

    Output
    ------
        [N_way, D]
    """

    q_type = q_repr["type"]

    # ========================================================
    # Identity
    # ========================================================

    if q_type == "identity":

        return means

    # ========================================================
    # Diagonal
    # ========================================================

    if q_type == "diagonal":

        return (
            means
            * q_repr["q_diag"]
        )

    # ========================================================
    # Low-rank
    # ========================================================

    if q_type == "low_rank":

        V = q_repr[
            "V"
        ]

        q0 = q_repr[
            "q0"
        ]

        delta = q_repr[
            "delta"
        ]

        # ----------------------------------------------------
        # mean_k V_k
        #
        # [K,D]
        # x
        # [K,D,r]
        #
        # ->
        #
        # [K,r]
        # ----------------------------------------------------

        projection = torch.einsum(
            "kd,kdr->kr",
            means,
            V,
        )

        projection = (
            projection
            * delta
        )

        # ----------------------------------------------------
        # Project back
        #
        # [K,r] x [K,D,r]
        #
        # ->
        #
        # [K,D]
        # ----------------------------------------------------

        correction = torch.einsum(
            "kr,kdr->kd",
            projection,
            V,
        )

        return (
            means
            * q0.unsqueeze(-1)
            + correction
        )

    raise RuntimeError(
        f"Unknown Q representation type: "
        f"{q_type}"
    )


# ============================================================
# RPADDLE
# ============================================================

def run_rpaddle(
    features,
    labels,
    outlier_mask,
    N_way=5,
    N_eff=5,
    K_shot=5,
    N_outliers=75,
    cov_coef=0.01,
    use_Q=True,
    beta=2.0,
    q_estimation="full",
    theta_init = 100.0,
    alpha_trace = 1.0
):
    """
    RPADDLE with low-rank precision-root computation.

    q_estimation
    ------------
    "identity"
        Q_k = I.

    "diagonal"
        Diagonal support covariance.

    "full"
        (1-gamma) C_k + gamma I.

    "trace_class"
        (1-gamma) C_k
        + gamma tr(C_k)/D I.

    "trace_global"
        (1-gamma) C_k
        + gamma tr(sum_j C_j)/(N_way D) I.
    """

    # ========================================================
    # Basic settings
    # ========================================================

    device = features.device
    dtype = torch.float64

    features = features.to(
        device=device,
        dtype=dtype,
    )

    labels = labels.to(
        device=device,
    )

    # ========================================================
    # IMPORTANT:
    #
    # No MinMaxScaler is used.
    #
    # RPADDLE optimization and covariance estimation now use
    # exactly the same original feature representation.
    # ========================================================

    z = features

    N_total = features.shape[0]
    D = features.shape[1]

    N_support = (
        N_way * K_shot
    )

    N_query = (
        N_total
        - N_support
    )

    support_set_all = (
        features[:N_support]
    )

    support_labels = (
        labels[:N_support]
    )

    # ========================================================
    # RPADDLE parameters
    # ========================================================

    eps = 1e-7

    alpha = 1.0
    kappab = 1.1

    kappa = (
        D
        * (
            1.0
            - 1.0 / beta
        )
        * kappab
    )

    eta = (
        1.0
        / (
            (alpha / kappa)
            ** (1.0 / alpha)
        )
    )

    c1 = (
        D
        - 2.0 * kappa
    )

    c2 = (
        D
        - 2.0 * kappa
    ) ** 2

    rho = lambda x: (
        torch.sum(
            x ** 2,
            dim=-1,
        )
        + eps
    )

    l = 1.0
    T = 1.0

    # ========================================================
    # Initialize u
    # ========================================================

    u = torch.zeros(
        N_total,
        N_way,
        device=device,
        dtype=dtype,
    )

    # Support labels are fixed
    u[:N_support, :] = F.one_hot(
        labels[:N_support],
        num_classes=N_way,
    ).to(
        device=device,
        dtype=dtype,
    )

    # Query assignments:
    # Dirichlet initialization
    dirichlet = (
        torch.distributions.Dirichlet(
            torch.ones(
                N_way,
                device=device,
                dtype=dtype,
            )
        )
    )

    u[N_support:, :] = (
        dirichlet.sample(
            (N_query,)
        )
    )

    u[N_support:, :] = 1.0 / N_way
    # ========================================================
    # Initial support prototypes
    # ========================================================

    mu = torch.zeros(
        N_way,
        D,
        device=device,
        dtype=dtype,
    )

    for k in range(N_way):

        features_k = (
            support_set_all[
                support_labels == k
            ]
        )

        if features_k.numel() == 0:
            raise ValueError(
                f"No support samples found for class {k}."
            )

        mu[k] = (
            features_k.mean(
                dim=0
            )
        )

    means_init = (
        mu.clone()
    )

    # ========================================================
    # Start timing BEFORE Q estimation
    #
    # Runtime now contains:
    #
    # 1. Q construction
    # 2. zQ calculation
    # 3. MM optimization
    # 4. prediction / score computation
    # ========================================================

    if features.is_cuda:
        torch.cuda.synchronize(
            features.device
        )

    start_time = (
        time.perf_counter()
    )

    # ========================================================
    # Construct Q
    # ========================================================

    if use_Q:

        q_repr, logdet_Q = (
            build_low_rank_q(
                support_set_all=(
                    support_set_all
                ),
                support_labels=(
                    support_labels
                ),
                N_way=N_way,
                K_shot=K_shot,
                D=D,
                cov_coef=cov_coef,
                q_estimation=q_estimation,
                device=device,
                eigenvalue_floor=1e-9,
                alpha_trace=alpha_trace
            )
        )

    else:

        q_repr = {
            "type": "identity",
        }

        logdet_Q = torch.zeros(
            N_way,
            device=device,
            dtype=dtype,
        )

    # ========================================================
    # Initialize theta
    # ========================================================

    the = torch.ones(
        N_total,
        1,
        device=device,
        dtype=dtype,
    )

    # Query-scale warm start
    the[N_support:] = theta_init

    # ========================================================
    # Q is FIXED during first-stage optimization.
    #
    # Compute zQ once.
    #
    # This avoids repeating:
    #
    # torch.einsum("nd,kde->nke", z, Q)
    #
    # at every MM iteration.
    # ========================================================

    zQ = apply_q_to_all_samples(
        z,
        q_repr,
        N_way,
    )

    # Initial transformed support prototype
    means_init_Q = (
        apply_q_to_class_means(
            means_init,
            q_repr,
        )
    )

    max_iter_outer = 20

    # ========================================================
    # MM optimization
    # ========================================================

    for q_outer in range(
        max_iter_outer
    ):

        # ====================================================
        # Update class centers
        # ====================================================

        if q_outer == 0:

            mu = (
                means_init_Q.clone()
            )

        else:

            diff = (
                zQ
                - mu.unsqueeze(0)
            )

            rho_val = (
                rho(diff)
            )

            den_den = (
                rho_val ** (
                    1.0
                    - beta / 2.0
                )
                * the ** (
                    beta - 1.0
                )
            )

            # Numerical protection
            den_den = (
                den_den.clamp_min(
                    eps
                )
            )

            a_nk = (
                (beta / 4.0)
                * u
                / den_den
            )

            denominator = (
                a_nk.sum(
                    dim=0
                )
                .unsqueeze(-1)
                .clamp_min(
                    eps
                )
            )

            mu = (
                torch.einsum(
                    "nk,nkd->kd",
                    a_nk,
                    zQ,
                )
                / denominator
            )

        # ====================================================
        # Update soft assignments
        # ====================================================

        diff = (
            zQ
            - mu.unsqueeze(0)
        )

        rho_val = (
            rho(diff)
        )

        class_mass = (
            u.sum(
                dim=0
            )
            / N_total
        )

        class_mass = (
            class_mass.clamp_min(
                eps
            )
        )

        # ----------------------------------------------------
        # No torch.linalg.slogdet(Q) here.
        #
        # logdet_Q has already been obtained analytically from
        # the low-rank covariance eigenvalues.
        # ----------------------------------------------------

        u_tmp = (
            -rho_val ** (
                beta / 2.0
            )
            / (
                2.0
                * the ** (
                    beta - 1.0
                )
            )
            + logdet_Q.unsqueeze(0)
            + l
            * (
                1.0
                + torch.log(
                    class_mass
                )
            )
        ) / T

        # Keep support assignment fixed.
        # Only update query samples.
        u[N_support:] = (
            F.softmax(
                u_tmp[
                    N_support:
                ],
                dim=-1,
            )
        )

        # ====================================================
        # Update sample scales theta
        # ====================================================

        # mu has changed, therefore residuals need to be
        # updated.
        #
        # zQ does NOT change because Q is fixed.

        diff = (
            zQ
            - mu.unsqueeze(0)
        )

        rho_val = (
            rho(diff)
        )

        dist = (
            u
            * rho_val
        ).sum(
            dim=-1,
            keepdim=True,
        )

        dist = (
            dist.clamp_min(
                eps
            )
        )

        the = (
            beta
            * dist
            * the
            / (
                2.0 * D
            )
        ) ** (
            1.0 / beta
        )

    # ========================================================
    # Final predictions
    # ========================================================

    cls_res_first_stage = (
        u.argmax(
            dim=-1
        )
    )

    query_predictions = (
        cls_res_first_stage[
            N_support:
        ]
    )

    query_labels = (
        labels[
            N_support:
        ]
    )

    # ========================================================
    # Validate outlier mask
    # ========================================================

    outlier_mask = (
        outlier_mask
        .reshape(-1)
        .bool()
    )

    if (
        outlier_mask.numel()
        != N_query
    ):

        raise ValueError(
            f"outlier_mask length mismatch: "
            f"expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = (
        outlier_mask.to(
            device
        )
    )

    inlier_mask = (
        ~outlier_mask_device
    )

    # ========================================================
    # Inlier classification accuracy
    # ========================================================

    if inlier_mask.any():

        acc_first_stage = (
            query_predictions[
                inlier_mask
            ]
            == query_labels[
                inlier_mask
            ]
        ).float().mean().item()

    else:

        acc_first_stage = (
            float("nan")
        )

    # ========================================================
    # Open-set score
    #
    # Optimized RPADDLE:
    #
    # larger theta
    # =>
    # more likely to be an outlier
    # ========================================================

    outlier_scores = (
        the[
            N_support:
        ]
        .squeeze(-1)
    )

    # ========================================================
    # AUROC / AUPR
    # ========================================================

    if (
        outlier_mask.any()
        and
        (~outlier_mask).any()
    ):

        y_true = (
            outlier_mask
            .detach()
            .cpu()
            .numpy()
        )

        y_score = (
            outlier_scores
            .detach()
            .cpu()
            .numpy()
        )

        auroc = roc_auc_score(
            y_true,
            y_score,
        )

        aupr = (
            average_precision_score(
                y_true,
                y_score,
            )
        )

    else:

        auroc = 0.5
        aupr = 0.5

    # ========================================================
    # End timing
    # ========================================================

    if features.is_cuda:
        torch.cuda.synchronize(
            features.device
        )

    runtime = (
        time.perf_counter()
        - start_time
    )

    return (
        acc_first_stage,
        auroc,
        aupr,
        runtime,
    )

def run_rpaddle_grad(
    features,
    labels,
    outlier_mask,
    N_way=5,
    N_eff=5,
    K_shot=5,
    N_outliers=75,
    cov_coef=0.01,
    use_Q=True
):
    # Synchronize CUDA before timing
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    start_time = time.perf_counter()

    device = features.device
    z = features

    # z = F.normalize(z, p=2, dim=-1)

    N_total = features.shape[0]
    D = features.shape[1]
    N_support = N_way * K_shot
    N_query = N_total - N_support

    support_set_all = features[:N_support]
    support_labels = labels[:N_support]

    # R-PADDLE parameters
    eps = 1e-7

    # Model parameters
    beta = 2.0
    alpha = 1.0
    kappab = 1.1
    kappa = D * (1.0 - 1.0 / beta) * kappab
    eta = 1.0 / ((alpha / kappa) ** (1.0 / alpha))
    c1 = D - 2.0 * kappa
    c2 = (D - 2.0 * kappa) ** 2

    rho = lambda x: torch.sum(x ** 2, dim=-1) + eps

    l = 1.0
    T = 1.0

    # Initialize optimization variables
    u = torch.zeros(
        N_total,
        N_way,
        device=device,
        dtype=torch.float64
    )

    u[:N_support, :] = F.one_hot(
        labels[:N_support],
        num_classes=N_way
    ).to(
        device=device,
        dtype=torch.float64
    )

    dirichlet = torch.distributions.Dirichlet(
        torch.ones(
            N_way,
            device=device,
            dtype=torch.float64
        )
    )

    u[N_support:, :] = dirichlet.sample(
        (N_total - N_support,)
    )

    mu = torch.zeros(
        N_way,
        D,
        device=device,
        dtype=torch.float64
    )

    # Initialize precision-root matrices
    if use_Q:
        if K_shot == 1:
            Q = torch.eye(
                D,
                device=device,
                dtype=torch.float64
            ).repeat(N_way, 1, 1)

        else:
            Q = torch.zeros(
                N_way,
                D,
                D,
                device=device,
                dtype=torch.float64
            )

            for n in range(N_way):
                features_i = support_set_all[
                    support_labels == n
                ]

                mu[n] = features_i.mean(dim=0)

                cov_i = torch.cov(features_i.T)

                cov_i = (
                    (1.0 - cov_coef) * cov_i
                    + cov_coef
                    * torch.eye(
                        D,
                        device=device,
                        dtype=torch.float64
                    )
                )

                Q[n] = calculate_inverse_sqrt_covariance(
                    cov_i
                )

    else:
        Q = torch.eye(
            D,
            device=device,
            dtype=torch.float64
        ).repeat(N_way, 1, 1)

    means_init = mu.clone()

    the = torch.ones(
        N_total,
        1,
        device=device,
        dtype=torch.float64
    )

    the[N_support:] = 100.0

    max_iter_outer = 20

    for q_outer in range(max_iter_outer):
        # Update class centers
        if q_outer == 0:
            mu = torch.einsum(
                "kdj,kd->kj",
                Q,
                means_init
            )

        else:
            zQ = torch.einsum(
                "nd,kde->nke",
                z,
                Q
            )

            diff = zQ - mu.unsqueeze(0)
            rho_val = rho(diff)

            den_den = (
                rho_val ** (1.0 - beta / 2.0)
                * the ** (beta - 1.0)
            )

            a_nk = (beta / 4.0) * u / den_den

            mu = (
                torch.einsum(
                    "nk,nkd->kd",
                    a_nk,
                    zQ
                )
                / a_nk.sum(dim=0).unsqueeze(-1)
            )

        # Update soft assignments
        zQ = torch.einsum(
            "nd,kde->nke",
            z,
            Q
        )

        diff = zQ - mu.unsqueeze(0)
        rho_val = rho(diff)

        u_tmp = (
            -rho_val ** (beta / 2.0)
            / (2.0 * the ** (beta - 1.0))
            + torch.linalg.slogdet(Q)[1]
            + l
            * (
                1.0
                + torch.log(
                    u.sum(dim=0) / N_total
                )
            )
        ) / T

        u[N_support:] = F.softmax(
            u_tmp,
            dim=-1
        )[N_support:]

        # Update sample scales
        zQ = torch.einsum(
            "nd,kde->nke",
            z,
            Q
        )

        diff = zQ - mu.unsqueeze(0)
        rho_val = rho(diff)

        dist = (
            u * rho_val
        ).sum(
            dim=-1,
            keepdim=True
        )

        the_new = (
            beta * dist * the / (2.0 * D)
        ) ** (1.0 / beta)

        num_selected = min(
            10 * (q_outer + 1),
            N_query
        )

        _, indices = torch.topk(
            the_new[N_support:].squeeze(-1),
            k=num_selected,
            largest=False
        )

        update_mask = torch.ones_like(
            the_new,
            dtype=torch.bool
        )

        update_mask[N_support + indices] = False

        # Update selected query samples
        the[~update_mask] = the_new[~update_mask]

        # Increase unselected sample scales
        the[update_mask] = the[update_mask] * 1.5

        # Always update support sample scales
        the[:N_support] = the_new[:N_support]

    cls_res_first_stage = u.argmax(dim=-1)

    query_predictions = cls_res_first_stage[N_support:]
    query_labels = labels[N_support:]

    # Validate the query-level outlier mask
    outlier_mask = outlier_mask.reshape(-1).bool()

    if outlier_mask.numel() != N_query:
        raise ValueError(
            f"outlier_mask length mismatch: expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = outlier_mask.to(device)
    inlier_mask = ~outlier_mask_device

    # Compute classification accuracy on inlier queries
    if inlier_mask.any():
        acc_first_stage = (
            query_predictions[inlier_mask]
            == query_labels[inlier_mask]
        ).float().mean().item()
    else:
        acc_first_stage = 0.5

    # Use theta as the outlier score
    outlier_scores = the[N_support:].squeeze(-1)

    # Compute AUROC and AUPR with outliers as the positive class
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = (
            outlier_mask
            .detach()
            .cpu()
            .numpy()
        )

        y_score = (
            outlier_scores
            .detach()
            .cpu()
            .numpy()
        )

        auroc = roc_auc_score(
            y_true,
            y_score
        )

        aupr = average_precision_score(
            y_true,
            y_score
        )
    else:
        auroc = 0.5
        aupr = 0.5

    # Synchronize CUDA before stopping the timer
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    runtime = time.perf_counter() - start_time

    return acc_first_stage, auroc, aupr, runtime

def run_rpaddle_without_theta(
    features,
    labels,
    outlier_mask,
    N_way=5,
    N_eff=5,
    K_shot=5,
    N_outliers=75,
    cov_coef=0.0,
    use_Q=True,
    beta = 2.0
):
    # Synchronize CUDA before timing
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    start_time = time.perf_counter()

    device = features.device
    z = features

    # z = F.normalize(z, p=2, dim=-1)

    N_total = features.shape[0]
    D = features.shape[1]
    N_support = N_way * K_shot
    N_query = N_total - N_support

    support_set_all = features[:N_support]
    support_labels = labels[:N_support]

    # R-PADDLE parameters
    eps = 1e-7

    # Model parameters
    rho = lambda x: torch.sum(x ** 2, dim=-1) + eps
    l = 1.0
    T = 1.0

    # Initialize optimization variables
    u = torch.zeros(
        N_total,
        N_way,
        device=device,
        dtype=torch.float64
    )

    u[:N_support, :] = F.one_hot(
        labels[:N_support],
        num_classes=N_way
    ).to(
        device=device,
        dtype=torch.float64
    )

    dirichlet = torch.distributions.Dirichlet(
        torch.ones(
            N_way,
            device=device,
            dtype=torch.float64
        )
    )

    u[N_support:, :] = dirichlet.sample(
        (N_total - N_support,)
    )

    mu = torch.zeros(
        N_way,
        D,
        device=device,
        dtype=torch.float64
    )

    # Initialize precision-root matrices
    if use_Q:
        if K_shot == 1:
            Q = torch.eye(
                D,
                device=device,
                dtype=torch.float64
            ).repeat(N_way, 1, 1)

        else:
            Q = torch.zeros(
                N_way,
                D,
                D,
                device=device,
                dtype=torch.float64
            )

            for n in range(N_way):
                features_i = support_set_all[
                    support_labels == n
                ]

                mu[n] = features_i.mean(dim=0)

                cov_i = torch.cov(features_i.T)

                cov_i = (
                    (1.0 - cov_coef) * cov_i
                    + cov_coef
                    * torch.eye(
                        D,
                        device=device,
                        dtype=torch.float64
                    )
                )

                Q[n] = calculate_inverse_sqrt_covariance(
                    cov_i
                )

    else:
        Q = torch.eye(
            D,
            device=device,
            dtype=torch.float64
        ).repeat(N_way, 1, 1)

    means_init = mu.clone()

    # Fix all sample scales to one
    the = torch.ones(
        N_total,
        1,
        device=device,
        dtype=torch.float64
    )

    max_iter_outer = 20

    for q_outer in range(max_iter_outer):
        # Update class centers
        if q_outer == 0:
            mu = torch.einsum(
                "kdj,kd->kj",
                Q,
                means_init
            )

        else:
            zQ = torch.einsum(
                "nd,kde->nke",
                z,
                Q
            )

            diff = zQ - mu.unsqueeze(0)
            rho_val = rho(diff)

            den_den = (
                rho_val ** (1.0 - beta / 2.0)
                * the ** (beta - 1.0)
            )

            a_nk = (beta / 4.0) * u / den_den

            mu = (
                torch.einsum(
                    "nk,nkd->kd",
                    a_nk,
                    zQ
                )
                / (
                    a_nk.sum(dim=0).unsqueeze(-1)
                    + eps
                )
            )

        # Update soft assignments
        zQ = torch.einsum(
            "nd,kde->nke",
            z,
            Q
        )

        diff = zQ - mu.unsqueeze(0)
        rho_val = rho(diff)

        u_tmp = (
            -rho_val ** (beta / 2.0)
            / (2.0 * the ** (beta - 1.0))
            + torch.linalg.slogdet(Q)[1]
            + l
            * (
                1.0
                + torch.log(
                    u.sum(dim=0) / N_total
                )
            )
        ) / T

        u[N_support:] = F.softmax(
            u_tmp,
            dim=-1
        )[N_support:]

    # Compute final predictions
    cls_res_first_stage = u.argmax(dim=-1)

    query_predictions = cls_res_first_stage[N_support:]
    query_labels = labels[N_support:]

    # Validate the query-level outlier mask
    outlier_mask = outlier_mask.reshape(-1).bool()

    if outlier_mask.numel() != N_query:
        raise ValueError(
            f"outlier_mask length mismatch: expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = outlier_mask.to(device)
    inlier_mask = ~outlier_mask_device

    # Compute classification accuracy on inlier queries
    if inlier_mask.any():
        acc_first_stage = (
            query_predictions[inlier_mask]
            == query_labels[inlier_mask]
        ).float().mean().item()
    else:
        acc_first_stage = float("nan")

    # Recompute the final class energies
    zQ = torch.einsum(
        "nd,kde->nke",
        z,
        Q
    )

    diff = zQ - mu.unsqueeze(0)
    rho_val = rho(diff)

    class_energies = (
        rho_val ** (beta / 2.0)
        / (2.0 * the ** (beta - 1.0))
        - torch.linalg.slogdet(Q)[1]
    )

    # Use the minimum class energy as the outlier score
    outlier_scores = class_energies[
        N_support:
    ].min(dim=-1).values

    # Compute AUROC and AUPR with outliers as the positive class
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = outlier_mask.detach().cpu().numpy()
        y_score = outlier_scores.detach().cpu().numpy()

        auroc = roc_auc_score(
            y_true,
            y_score
        )

        aupr = average_precision_score(
            y_true,
            y_score
        )
    else:
        auroc = 0.5
        aupr = 0.5

    # Synchronize CUDA before stopping the timer
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    runtime = time.perf_counter() - start_time

    return acc_first_stage, auroc, aupr, runtime

def run_rpaddle_fixed_scale(
    features,
    labels,
    outlier_mask,
    N_way=5,
    N_eff=5,
    K_shot=5,
    N_outliers=75,
    cov_coef=0.01,
    use_Q=True,
    beta=2.0,
    q_estimation="full",
    theta_init=1.0
):
    """
    Fixed-scale RPADDLE with low-rank precision-root computation.

    Theta is fixed to 1 throughout optimization.

    q_estimation
    ------------
    "identity"
        Q_k = I.

    "diagonal"
        Diagonal support covariance:
            C_hat_k =
            (1-gamma) diag(C_k) + gamma I.

    "full"
        Original RPADDLE covariance:
            C_hat_k =
            (1-gamma) C_k + gamma I.

    "trace_class"
        Class-specific trace shrinkage:
            C_hat_k =
            (1-gamma) C_k
            + gamma tr(C_k)/D I.

    "trace_global"
        Global trace shrinkage:
            C_hat_k =
            (1-gamma) C_k
            + gamma tr(sum_j C_j)/(N_way D) I.

    Open-set score
    --------------
    Uses the final assignment-weighted residual:

        d_n =
        sum_k u_nk *
        rho(Q_k z_n - mu_k)^(beta/2)

    Larger d_n means more likely to be an outlier.
    """

    # ========================================================
    # Basic settings
    # ========================================================

    device = features.device
    dtype = torch.float64

    features = features.to(
        device=device,
        dtype=dtype,
    )

    labels = labels.to(
        device=device,
    )

    # ========================================================
    # No MinMaxScaler.
    #
    # Q estimation and MM optimization use the same original
    # feature representation.
    # ========================================================

    z = features

    N_total = features.shape[0]
    D = features.shape[1]

    N_support = (
        N_way * K_shot
    )

    N_query = (
        N_total - N_support
    )

    support_set_all = (
        features[:N_support]
    )

    support_labels = (
        labels[:N_support]
    )

    # ========================================================
    # RPADDLE parameters
    # ========================================================

    eps = 1e-7

    rho = lambda x: (
        torch.sum(
            x ** 2,
            dim=-1,
        )
        + eps
    )

    l = 1.0
    T = 1.0

    # ========================================================
    # Initialize assignments u
    # ========================================================

    u = torch.zeros(
        N_total,
        N_way,
        device=device,
        dtype=dtype,
    )

    # --------------------------------------------------------
    # Support assignments are fixed one-hot labels
    # --------------------------------------------------------

    u[:N_support, :] = F.one_hot(
        labels[:N_support],
        num_classes=N_way,
    ).to(
        device=device,
        dtype=dtype,
    )

    # --------------------------------------------------------
    # Query assignment initialization
    # --------------------------------------------------------

    dirichlet = (
        torch.distributions.Dirichlet(
            torch.ones(
                N_way,
                device=device,
                dtype=dtype,
            )
        )
    )

    u[N_support:, :] = (
        dirichlet.sample(
            (N_query,)
        )
    )

    u[N_support:, :] = 1.0 / N_way

    # ========================================================
    # Initial support prototypes
    # ========================================================

    mu = torch.zeros(
        N_way,
        D,
        device=device,
        dtype=dtype,
    )

    for k in range(N_way):

        features_k = (
            support_set_all[
                support_labels == k
            ]
        )

        if features_k.numel() == 0:
            raise ValueError(
                f"No support samples found for class {k}."
            )

        mu[k] = (
            features_k.mean(
                dim=0
            )
        )

    means_init = (
        mu.clone()
    )

    # ========================================================
    # Start timing BEFORE Q estimation
    #
    # Runtime includes:
    #
    # 1. Q estimation
    # 2. zQ computation
    # 3. MM optimization
    # 4. final prediction and outlier scoring
    # ========================================================

    if features.is_cuda:
        torch.cuda.synchronize(
            features.device
        )

    start_time = (
        time.perf_counter()
    )

    # ========================================================
    # Construct Q
    # ========================================================

    if use_Q:

        q_repr, logdet_Q = (
            build_low_rank_q(
                support_set_all=(
                    support_set_all
                ),
                support_labels=(
                    support_labels
                ),
                N_way=N_way,
                K_shot=K_shot,
                D=D,
                cov_coef=cov_coef,
                q_estimation=q_estimation,
                device=device,
                eigenvalue_floor=1e-9,
            )
        )

    else:

        q_repr = {
            "type": "identity",
        }

        logdet_Q = torch.zeros(
            N_way,
            device=device,
            dtype=dtype,
        )

    # ========================================================
    # Fixed theta
    #
    # theta_n = 1 for ALL samples and throughout ALL MM
    # iterations.
    # ========================================================

    the = torch.ones(
        N_total,
        1,
        device=device,
        dtype=dtype,
    ) * theta_init

    # ========================================================
    # Q is fixed.
    #
    # Therefore compute zQ only once.
    # ========================================================

    zQ = apply_q_to_all_samples(
        z,
        q_repr,
        N_way,
    )

    # ========================================================
    # Initial transformed prototypes
    # ========================================================

    means_init_Q = (
        apply_q_to_class_means(
            means_init,
            q_repr,
        )
    )

    max_iter_outer = 20

    # ========================================================
    # Fixed-scale MM optimization
    # ========================================================

    for q_outer in range(
        max_iter_outer
    ):

        # ====================================================
        # Update class centers
        # ====================================================

        if q_outer == 0:

            mu = (
                means_init_Q.clone()
            )

        else:

            diff = (
                zQ
                - mu.unsqueeze(0)
            )

            rho_val = (
                rho(diff)
            )

            # ------------------------------------------------
            # General RPADDLE expression:
            #
            # rho^(1-beta/2) * theta^(beta-1)
            #
            # theta = 1 here.
            # ------------------------------------------------

            den_den = (
                rho_val ** (
                    1.0
                    - beta / 2.0
                )
                * the ** (
                    beta - 1.0
                )
            )

            den_den = (
                den_den.clamp_min(
                    eps
                )
            )

            a_nk = (
                (beta / 4.0)
                * u
                / den_den
            )

            denominator = (
                a_nk.sum(
                    dim=0
                )
                .unsqueeze(-1)
                .clamp_min(
                    eps
                )
            )

            mu = (
                torch.einsum(
                    "nk,nkd->kd",
                    a_nk,
                    zQ,
                )
                / denominator
            )

        # ====================================================
        # Update soft assignments
        # ====================================================

        diff = (
            zQ
            - mu.unsqueeze(0)
        )

        rho_val = (
            rho(diff)
        )

        class_mass = (
            u.sum(
                dim=0
            )
            / N_total
        )

        class_mass = (
            class_mass.clamp_min(
                eps
            )
        )

        # ----------------------------------------------------
        # Fixed-scale assignment update.
        #
        # theta = 1
        #
        # No torch.linalg.slogdet(Q):
        # logdet_Q is obtained analytically.
        # ----------------------------------------------------

        u_tmp = (
            -rho_val ** (
                beta / 2.0
            )
            / (
                2.0
                * the ** (
                    beta - 1.0
                )
            )
            + logdet_Q.unsqueeze(0)
            + l
            * (
                1.0
                + torch.log(
                    class_mass
                )
            )
        ) / T

        # ----------------------------------------------------
        # Keep support assignments fixed.
        # Only query assignments are updated.
        # ----------------------------------------------------

        u[N_support:] = (
            F.softmax(
                u_tmp[
                    N_support:
                ],
                dim=-1,
            )
        )

        # ====================================================
        # NO theta update here.
        #
        # theta remains exactly 1.
        # ====================================================

    # ========================================================
    # Final classification
    # ========================================================

    cls_res_first_stage = (
        u.argmax(
            dim=-1
        )
    )

    query_predictions = (
        cls_res_first_stage[
            N_support:
        ]
    )

    query_labels = (
        labels[
            N_support:
        ]
    )

    # ========================================================
    # Validate outlier mask
    # ========================================================

    outlier_mask = (
        outlier_mask
        .reshape(-1)
        .bool()
    )

    if (
        outlier_mask.numel()
        != N_query
    ):

        raise ValueError(
            f"outlier_mask length mismatch: "
            f"expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = (
        outlier_mask.to(
            device
        )
    )

    inlier_mask = (
        ~outlier_mask_device
    )

    # ========================================================
    # Inlier classification accuracy
    # ========================================================

    if inlier_mask.any():

        acc_first_stage = (
            query_predictions[
                inlier_mask
            ]
            == query_labels[
                inlier_mask
            ]
        ).float().mean().item()

    else:

        acc_first_stage = (
            float("nan")
        )

    # ========================================================
    # Controlled fixed-scale outlier score
    #
    # IMPORTANT:
    #
    # Do NOT use:
    #
    #     min_k class_energy
    #
    # Instead use:
    #
    # d_n =
    # sum_k
    # u_nk *
    # rho(Q_k z_n - mu_k)^(beta/2)
    #
    # This is the assignment-weighted residual required by the
    # controlled fixed-scale comparison.
    # ========================================================

    # --------------------------------------------------------
    # zQ was already computed.
    #
    # Only mu needs to be the FINAL optimized prototype.
    # --------------------------------------------------------

    diff = (
        zQ
        - mu.unsqueeze(0)
    )

    rho_val = (
        rho(diff)
    )

    # --------------------------------------------------------
    # Per-class residual:
    #
    # r_nk =
    # rho(Q_k z_n - mu_k)^(beta/2)
    # --------------------------------------------------------

    class_residuals = (
        rho_val ** (
            beta / 2.0
        )
    )

    # --------------------------------------------------------
    # Assignment-weighted distance:
    #
    # d_n =
    # sum_k u_nk r_nk
    # --------------------------------------------------------

    weighted_distance = (
        u
        * class_residuals
    ).sum(
        dim=-1
    )

    # --------------------------------------------------------
    # Query samples only.
    #
    # Larger residual = more likely outlier.
    # --------------------------------------------------------

    outlier_scores = (
        weighted_distance[
            N_support:
        ]
    )

    # ========================================================
    # AUROC / AUPR
    # ========================================================

    if (
        outlier_mask.any()
        and
        (~outlier_mask).any()
    ):

        y_true = (
            outlier_mask
            .detach()
            .cpu()
            .numpy()
        )

        y_score = (
            outlier_scores
            .detach()
            .cpu()
            .numpy()
        )

        auroc = (
            roc_auc_score(
                y_true,
                y_score,
            )
        )

        aupr = (
            average_precision_score(
                y_true,
                y_score,
            )
        )

    else:

        auroc = 0.5
        aupr = 0.5

    # ========================================================
    # End runtime
    # ========================================================

    if features.is_cuda:
        torch.cuda.synchronize(
            features.device
        )

    runtime = (
        time.perf_counter()
        - start_time
    )

    return (
        acc_first_stage,
        auroc,
        aupr,
        runtime,
    )