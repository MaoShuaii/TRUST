import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from .paddle import MinMaxScaler

# Lack training mean and std, so we simply apply min-max normalization to both support and query features. This is not ideal but can be a simple workaround for testing.
def proto_rectification(support, support_labels, query, temp = 50.0):
    device = support.device
    dtype = support.dtype

    class_labels = torch.unique(support_labels, sorted=True)
    num_classes = len(class_labels)

    # Align query distribution to support distribution
    eta = support.mean(dim = 0, keepdim=True) - query.mean(dim = 0, keepdim=True)
    query_shift = query + eta

    query_aug = torch.cat([support, query_shift], dim = 0)
    
    init_prototypes = []
    for c in class_labels:
        cls_support = support[support_labels == c]
        init_prototypes.append(cls_support.mean(dim=0, keepdim=True))

    init_prototypes = torch.cat(init_prototypes, dim=0)

    query_aug_norm = F.normalize(query_aug, dim=-1)
    proto_norm = F.normalize(init_prototypes, dim=-1)
    cos_sim = query_aug_norm @ proto_norm.T
    pred_idx = torch.argmax(cos_sim, dim=-1)

    W = F.softmax(temp * cos_sim, dim=-1)

    rectified_prototypes = []

    for i in range(num_classes):
        mask = pred_idx == i
        if mask.sum() == 0:
            rectified_prototypes.append(init_prototypes[i:i+1])
        else:
            weighted_samples = W[mask][:, i:i+1] * query_aug[mask]
            proto = weighted_samples.mean(dim=0, keepdim=True)
            rectified_prototypes.append(proto)
    
    rectified_prototypes = torch.cat(rectified_prototypes, dim=0)

    if rectified_prototypes.shape[0] != num_classes:
        print("Warning: Number of rectified prototypes does not match number of classes.")
        print(f"Expected {num_classes}, got {rectified_prototypes.shape[0]}")
        rectified_prototypes = init_prototypes
    return rectified_prototypes, class_labels


def run_bdcspn(
    features,
    labels,
    outlier_mask,
    N_way=5,
    K_shot=5,
    N_outliers=75,
    num_NN=1
):
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    start_time = time.perf_counter()

    N_support = N_way * K_shot
    N_query = features.shape[0] - N_support

    support = features[:N_support]
    query = features[N_support:]

    y_s = labels[:N_support]
    y_q = labels[N_support:]

    scaler = MinMaxScaler(feature_range=(0, 1))
    query, support = scaler(
        query.unsqueeze(0),
        support.unsqueeze(0)
    )
    query, support = query.squeeze(0), support.squeeze(0)

    prototypes, class_labels = proto_rectification(
        support,
        y_s,
        query
    )

    # [N_prototypes, N_query]
    distance = torch.cdist(prototypes, query)

    k = min(num_NN, prototypes.shape[0])

    idx = torch.topk(
        distance,
        k=k,
        dim=0,
        largest=False
    ).indices

    nearest_labels = class_labels[idx]

    if k == 1:
        out = nearest_labels.squeeze(0)
    else:
        out = torch.mode(nearest_labels, dim=0).values

    # ---------------------------------------------------------
    # Validate outlier mask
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
            out[inlier_mask] == y_q[inlier_mask]
        ).float().mean().item()
    else:
        acc = float("nan")

    # ---------------------------------------------------------
    # Outlier score: distance to the nearest prototype
    # Higher score means more likely to be an outlier
    # ---------------------------------------------------------
    outlier_score = distance.min(dim=0).values

    # ---------------------------------------------------------
    # AUROC and AUPR
    # Positive class: outlier
    # ---------------------------------------------------------
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = outlier_mask.detach().cpu().numpy()
        y_score = outlier_score.detach().cpu().numpy()

        auroc = roc_auc_score(y_true, y_score)
        aupr = average_precision_score(y_true, y_score)
    else:
        auroc = 0.5
        aupr = 0.5
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    end_time = time.perf_counter()
    elapsed_time = end_time - start_time
    return acc, auroc, aupr, elapsed_time