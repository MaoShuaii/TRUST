import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from .tim import compute_prototypes, get_logits, shannon_entropy, marginal_entropy, conditional_entropy

def alpha_entropy(probs, alpha, dim=-1, eps=1e-12):
    """
    Alpha entropy used in ALPHA-TIM.
    """
    probs = probs.clamp_min(eps)
    return (1.0 - probs.pow(alpha).sum(dim=dim)) / (alpha - 1.0)

def run_alpha_tim(
    features,
    labels,
    outlier_mask,
    N_way=5,
    K_shot=5,
    N_outliers=75,
    iter=50,
    lr=1e-4,
    temp=15.0,
    loss_weights=(1.0, 1.0, 1.0),
    entropies=("Shannon", "Shannon", "Shannon"),
    alpha_values=(5.0, 7.0, 5.0),
    normalize=True,
    eps=1e-12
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

    support = support.float()
    query = query.float()
    support_labels = y_s.long().to(support.device)

    # Normalize support and query features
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

    # Initialize class prototypes
    prototypes, class_labels = compute_prototypes(
        support,
        support_labels
    )

    weights = prototypes.clone().detach().requires_grad_(True)

    optimizer = torch.optim.Adam(
        [weights],
        lr=lr
    )

    # Map original labels to consecutive class indices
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

    y_one_hot = F.one_hot(
        y_index,
        num_classes=len(class_labels)
    ).float()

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

        p_s = logits_s.softmax(dim=-1)
        p_q = logits_q.softmax(dim=-1)

        # Compute the supervised cross-entropy term
        if entropies[0] == "Shannon":
            ce = -(
                y_one_hot * torch.log(p_s + eps)
            ).sum(dim=-1).mean()

        elif entropies[0] == "Alpha":
            alpha = alpha_values[0]

            ce = (
                1.0
                - (
                    y_one_hot.pow(alpha)
                    * p_s.clamp_min(eps).pow(1.0 - alpha)
                ).sum(dim=-1)
            ) / (alpha - 1.0)

            ce = ce.mean()

        else:
            raise ValueError(
                "entropies[0] must be 'Shannon' or 'Alpha'."
            )

        # Compute the marginal entropy term
        mean_q = p_q.mean(dim=0)

        if entropies[1] == "Shannon":
            q_ent = -(
                mean_q * torch.log(mean_q + eps)
            ).sum()

        elif entropies[1] == "Alpha":
            q_ent = alpha_entropy(
                mean_q,
                alpha_values[1],
                dim=0,
                eps=eps
            )

        else:
            raise ValueError(
                "entropies[1] must be 'Shannon' or 'Alpha'."
            )

        # Compute the conditional entropy term
        if entropies[2] == "Shannon":
            q_cond_ent = -(
                p_q * torch.log(p_q + eps)
            ).sum(dim=-1).mean()

        elif entropies[2] == "Alpha":
            q_cond_ent = alpha_entropy(
                p_q,
                alpha_values[2],
                dim=-1,
                eps=eps
            ).mean()

        else:
            raise ValueError(
                "entropies[2] must be 'Shannon' or 'Alpha'."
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

        # Use the negative maximum logit as the outlier score
        outlier_score = -logits_q.max(dim=-1).values

    # Validate the query-level outlier mask
    outlier_mask = outlier_mask.reshape(-1).bool()

    if outlier_mask.numel() != N_query:
        raise ValueError(
            f"outlier_mask length mismatch: expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = outlier_mask.to(out.device)
    inlier_mask = ~outlier_mask_device

    # Compute classification accuracy on inlier queries
    if inlier_mask.any():
        acc = (
            out[inlier_mask]
            == y_q[inlier_mask]
        ).float().mean().item()
    else:
        acc = float("nan")

    # Compute AUROC and AUPR with outliers as the positive class
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = outlier_mask.detach().cpu().numpy()
        y_score = outlier_score.detach().cpu().numpy()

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