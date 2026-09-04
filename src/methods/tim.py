import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def compute_prototypes(features, labels):
    """
    Args:
        features: (N, D)
        labels:   (N,)

    Returns:
        prototypes:   (C, D)
        class_labels: (C,)
    """
    class_labels = torch.unique(labels, sorted=True)

    prototypes = []
    for c in class_labels:
        prototypes.append(features[labels == c].mean(dim=0, keepdim=True))

    prototypes = torch.cat(prototypes, dim=0)
    return prototypes, class_labels


def get_logits(samples, weights, temp=1.0):
    """
    Squared Euclidean classifier logits.

    Args:
        samples: (N, D)
        weights: (C, D)

    Returns:
        logits: (N, C)
    """
    logits = temp * (
        samples @ weights.T
        - 0.5 * (weights ** 2).sum(dim=1).view(1, -1)
        - 0.5 * (samples ** 2).sum(dim=1).view(-1, 1)
    )

    return logits


def shannon_entropy(probs, eps=1e-12):
    return -(probs * torch.log(probs + eps)).sum(dim=-1)


def marginal_entropy(probs, eps=1e-12):
    """
    Entropy of mean query prediction.
    """
    mean_probs = probs.mean(dim=0)
    return -(mean_probs * torch.log(mean_probs + eps)).sum()


def conditional_entropy(probs, eps=1e-12):
    """
    Mean entropy of query predictions.
    """
    return shannon_entropy(probs, eps=eps).mean()


def run_tim(
    features,
    labels,
    outlier_mask,
    N_way=5,
    K_shot=5,
    N_outliers=75,
    iter=50,
    lr=1e-4,
    temp=15.0,
    loss_weights=(1.0, 0.3, 1.0),
    normalize=True,
    eps=1e-12
):
    # Synchronize before timing CUDA operations
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    start_time = time.perf_counter()

    N_support = N_way * K_shot
    N_query = features.shape[0] - N_support

    support = features[:N_support]
    query = features[N_support:]

    y_s = labels[:N_support]
    y_q = labels[N_support:]

    support = support.float()
    query = query.float()
    support_labels = y_s.long().to(support.device)

    if normalize:
        support = F.normalize(
            support,
            p=2,
            dim=-1,
            eps=eps
        )
        query = F.normalize(
            query,
            p=2,
            dim=-1,
            eps=eps
        )

    prototypes, class_labels = compute_prototypes(
        support,
        support_labels
    )

    weights = prototypes.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [weights],
        lr=lr
    )

    # Map original labels to 0, ..., C-1
    label_to_index = {
        int(c.item()): i
        for i, c in enumerate(class_labels)
    }

    y_index = torch.tensor(
        [
            label_to_index[int(y.item())]
            for y in support_labels
        ],
        device=support.device,
        dtype=torch.long
    )

    lambda_ce, lambda_ent, lambda_cond_ent = loss_weights

    for _ in range(iter):
        logits_s = get_logits(
            support,
            weights,
            temp=temp
        )

        logits_q = get_logits(
            query,
            weights,
            temp=temp
        )

        ce = F.cross_entropy(
            logits_s,
            y_index
        )

        q_probs = logits_q.softmax(dim=-1)

        q_ent = marginal_entropy(
            q_probs,
            eps=eps
        )

        q_cond_ent = conditional_entropy(
            q_probs,
            eps=eps
        )

        loss = (
            lambda_ce * ce
            - lambda_ent * q_ent
            + lambda_cond_ent * q_cond_ent
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        logits_q = get_logits(
            query,
            weights,
            temp=temp
        )

        pred_idx = logits_q.argmax(dim=-1)
        out = class_labels[pred_idx]

        # Higher score means more likely to be an outlier
        outlier_score = -logits_q.max(dim=-1).values

    # ---------------------------------------------------------
    # Validate outlier mask
    # Expected shape: [N_query]
    # False = inlier, True = outlier
    # ---------------------------------------------------------
    outlier_mask = outlier_mask.reshape(-1).bool()

    if outlier_mask.numel() != N_query:
        raise ValueError(
            f"outlier_mask length mismatch: expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = outlier_mask.to(out.device)
    inlier_mask = ~outlier_mask_device

    # ---------------------------------------------------------
    # Classification accuracy on inlier query samples
    # ---------------------------------------------------------
    if inlier_mask.any():
        acc = (
            out[inlier_mask]
            == y_q[inlier_mask]
        ).float().mean().item()
    else:
        acc = 0.5

    # ---------------------------------------------------------
    # AUROC and AUPR
    # Positive class: outlier
    # ---------------------------------------------------------
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = (
            outlier_mask
            .detach()
            .cpu()
            .numpy()
        )

        y_score = (
            outlier_score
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

    # Synchronize before stopping the timer
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    runtime = time.perf_counter() - start_time

    return acc, auroc, aupr, runtime

