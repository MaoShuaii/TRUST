import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MinMaxScaler(object):
    """MinMax Scaler
 
    Transforms each channel to the range [a, b].
 
    Parameters
    ----------
    feature_range : tuple
        Desired range of transformed data.
    """
 
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)
 
    def __call__(self, query, support):
 
        dist = (query.max(dim=1, keepdim=True)[0] - query.min(dim=1, keepdim=True)[0])
        dist[dist==0.] = 1.
        scale = 1.0 /  dist
        ratio = query.min(dim=1, keepdim=True)[0]
        query.sub_(ratio).mul_(scale)
        support.sub_(ratio).mul_(scale)
        return query, support

def run_paddle(
    features,
    labels,
    outlier_mask,
    N_way=5,
    N_eff=5,
    K_shot=5,
    N_outliers=75,
    iterations=100,
    alpha=75
):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    N_total = features.shape[0]
    N_support = N_way * K_shot
    N_query = features.shape[0] - N_support

    support = features[:N_support]
    query = features[N_support:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    query, support = scaler(
        query.unsqueeze(0),
        support.unsqueeze(0)
    )
    query, support = query.squeeze(0), support.squeeze(0)

    y_s_one_hot = F.one_hot(
        labels[:N_support],
        num_classes=N_way
    ).to(device).double()

    weights = (
        y_s_one_hot.transpose(0, 1)
        @ features[:N_support]
    )  # [N_way, D]

    counts = y_s_one_hot.sum(dim=0)  # [N_way]
    w = weights / counts.unsqueeze(-1)  # [N_way, D]

    v = torch.zeros(
        N_way,
        device=device
    ).double()

    for _ in range(iterations):
        # Update u
        logits = (
            query.matmul(w.transpose(0, 1))
            - 1 / 2 * (w ** 2).sum(dim=-1)
            - 1 / 2 * (query ** 2).sum(dim=-1, keepdim=True)
        )

        u = (
            logits
            + alpha
            * v.unsqueeze(0).repeat(N_query, 1)
            / N_query
        )

        u = u.softmax(dim=-1)

        # Update v
        v = torch.log(
            u.sum(dim=0) / N_query + 1e-6
        ) + 1

        # Update w
        num = (
            torch.einsum(
                'kq,qd->kd',
                u.transpose(0, 1),
                query
            )
            + torch.einsum(
                'kq,qd->kd',
                y_s_one_hot.transpose(0, 1),
                support
            )
        )

        den = (
            u.sum(dim=0).unsqueeze(-1)
            + y_s_one_hot.sum(dim=0).unsqueeze(-1)
            + 1e-6
        )

        w = num / den

    # ---------------------------------------------------------
    # Validate outlier mask
    # outlier_mask should correspond only to query samples
    # False = inlier, True = outlier
    # ---------------------------------------------------------
    outlier_mask = outlier_mask.reshape(-1).bool()

    if outlier_mask.numel() != N_query:
        raise ValueError(
            f"outlier_mask length mismatch: expected {N_query}, "
            f"got {outlier_mask.numel()}."
        )

    outlier_mask_device = outlier_mask.to(u.device)
    inlier_mask = ~outlier_mask_device

    # ---------------------------------------------------------
    # Classification accuracy on inlier queries
    # ---------------------------------------------------------
    cls_res = u.argmax(dim=-1)
    query_labels = labels[N_support:]

    if inlier_mask.any():
        acc = (
            cls_res[inlier_mask]
            == query_labels[inlier_mask]
        ).float().mean().item()
    else:
        acc = float("nan")

    # ---------------------------------------------------------
    # Outlier score
    # Lower maximum class probability means more likely outlier
    # ---------------------------------------------------------
    outlier_score = 1.0 - u.max(dim=-1).values

    # ---------------------------------------------------------
    # AUROC and AUPR
    # Positive class: outlier
    # ---------------------------------------------------------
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

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time

    return acc, auroc, aupr, elapsed_time