import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


from torch import Tensor


def compute_prototypes_torch(
    features: Tensor,
    labels: Tensor,
) -> Tensor:
    """
    Args:
        features: (N, D)
        labels:   (N,)

    Returns:
        prototypes: (C, D)
        class_labels: (C,)
    """
    class_labels = torch.unique(labels, sorted=True)

    prototypes = []
    for c in class_labels:
        prototypes.append(features[labels == c].mean(dim=0, keepdim=True))

    prototypes = torch.cat(prototypes, dim=0)
    return prototypes, class_labels


def cosine_logits(
    query_features: Tensor,
    prototypes: Tensor,
    eps: float = 1e-12,
) -> Tensor:
    """
    Args:
        query_features: (N_q, D)
        prototypes:     (C, D)

    Returns:
        logits: (N_q, C)
    """
    query_features = F.normalize(query_features, dim=-1, eps=eps)
    prototypes = F.normalize(prototypes, dim=-1, eps=eps)

    return query_features @ prototypes.T




def run_oslo(
    features,
    labels,
    outlier_mask,
    N_way: int = 5,
    K_shot: int = 5,
    N_outliers: int = 75,
    inference_steps: int = 20,
    lambda_s: float = 1.0,
    lambda_z: float = 1.0,
    ema_weight: float = 1.0,
    use_inlier_latent: bool = True,
    normalize: bool = True,
    eps: float = 1e-12
):
    # Synchronize CUDA before timing
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    start_time = time.perf_counter()

    N_support = N_way * K_shot
    N_query = features.shape[0] - N_support

    # Split support and query samples
    support = features[:N_support]
    query = features[N_support:]

    y_s = labels[:N_support]
    y_q = labels[N_support:]

    device = support.device

    support_features = support.float()
    query_features = query.float()
    support_labels = y_s.long().to(device)

    # Normalize support and query features
    if normalize:
        support_features = F.normalize(
            support_features,
            dim=-1,
            eps=eps
        )
        query_features = F.normalize(
            query_features,
            dim=-1,
            eps=eps
        )

    # Initialize class prototypes
    prototypes, class_labels = compute_prototypes_torch(
        support_features,
        support_labels
    )

    num_classes = class_labels.numel()
    query_size = query_features.size(0)
    support_size = support_features.size(0)

    # Convert support labels to one-hot assignments
    one_hot_labels = F.one_hot(
        torch.searchsorted(class_labels, support_labels),
        num_classes=num_classes
    ).float()

    # Initialize query soft assignments
    soft_assignments = torch.full(
        size=(query_size, num_classes),
        fill_value=1.0 / num_classes,
        device=device,
        dtype=query_features.dtype
    )

    # Initialize query inlier probabilities
    inlier_scores = 0.5 * torch.ones(
        query_size,
        1,
        device=device,
        dtype=query_features.dtype
    )

    for _ in range(inference_steps):
        logits_q = cosine_logits(
            query_features=query_features,
            prototypes=prototypes,
            eps=eps
        )

        # Update inlier scores
        new_inlier_scores = (
            soft_assignments * logits_q / lambda_s
        ).sum(dim=-1, keepdim=True).sigmoid()

        inlier_scores = (
            ema_weight * new_inlier_scores
            + (1.0 - ema_weight) * inlier_scores
        )

        # Update query soft assignments
        if use_inlier_latent:
            new_soft_assignments = (
                inlier_scores * logits_q / lambda_z
            ).softmax(dim=-1)
        else:
            new_soft_assignments = (
                logits_q / lambda_z
            ).softmax(dim=-1)

        soft_assignments = (
            ema_weight * new_soft_assignments
            + (1.0 - ema_weight) * soft_assignments
        )

        # Concatenate support and query features
        all_features = torch.cat(
            [support_features, query_features],
            dim=0
        )

        # Concatenate support and query assignments
        all_assignments = torch.cat(
            [one_hot_labels, soft_assignments],
            dim=0
        )

        # Construct inlier weights
        if use_inlier_latent:
            all_inlier_scores = torch.cat(
                [
                    torch.ones(
                        support_size,
                        1,
                        device=device,
                        dtype=query_features.dtype
                    ),
                    inlier_scores
                ],
                dim=0
            )
        else:
            all_inlier_scores = torch.ones(
                support_size + query_size,
                1,
                device=device,
                dtype=query_features.dtype
            )

        weights = all_inlier_scores * all_assignments

        # Update class prototypes
        new_prototypes = (
            weights.T @ all_features
            / (weights.sum(dim=0).unsqueeze(1) + eps)
        )

        prototypes = (
            ema_weight * new_prototypes
            + (1.0 - ema_weight) * prototypes
        )

    # Compute final query predictions
    logits_q = cosine_logits(
        query_features=query_features,
        prototypes=prototypes,
        eps=eps
    )

    query_probs = logits_q.softmax(dim=-1)

    # Compute outlier scores
    if inference_steps == 0:
        outlier_scores = (
            1.0
            - (
                soft_assignments * logits_q / lambda_s
            ).sum(dim=-1, keepdim=True).sigmoid()
        )
    else:
        outlier_scores = 1.0 - inlier_scores

    outlier_scores = outlier_scores.squeeze(-1)

    pred_idx = query_probs.argmax(dim=-1)
    out = class_labels[pred_idx]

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
        acc = (
            out[inlier_mask]
            == y_q[inlier_mask]
        ).float().mean().item()
    else:
        acc = 0.5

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

    return acc, auroc, aupr, runtime