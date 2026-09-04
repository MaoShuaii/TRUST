import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


from scipy import sparse
from sklearn.neighbors import NearestNeighbors
from numpy import linalg as LA

def normalize_features_laplacian(
    support,
    query,
    norm_type="L2N",
    train_mean=None,
    eps=1e-12,
):
    """
    Args:
        support: (N_s, D)
        query:   (N_q, D)
    """
    if norm_type == "CL2N":
        if train_mean is None:
            raise ValueError("train_mean must be provided when norm_type='CL2N'.")

        support = support - train_mean
        query = query - train_mean

        support = F.normalize(support, p=2, dim=-1, eps=eps)
        query = F.normalize(query, p=2, dim=-1, eps=eps)

    elif norm_type == "L2N":
        support = F.normalize(support, p=2, dim=-1, eps=eps)
        query = F.normalize(query, p=2, dim=-1, eps=eps)

    return support, query


def compute_prototypes_torch(features, labels):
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


def proto_rectification_laplacian(
    support,
    support_labels,
    query,
    temp=10.0,
    eps=1e-12,
):
    """
    Single-task prototype rectification.

    Args:
        support: (N_s, D)
        support_labels: (N_s,)
        query: (N_q, D)

    Returns:
        rectified_prototypes: (C, D)
        class_labels: (C,)
    """
    class_labels = torch.unique(support_labels, sorted=True)
    num_classes = len(class_labels)

    # initial prototypes
    init_prototypes = []
    for c in class_labels:
        init_prototypes.append(
            support[support_labels == c].mean(dim=0, keepdim=True)
        )
    init_prototypes = torch.cat(init_prototypes, dim=0)  # (C, D)

    # query shift
    eta = support.mean(dim=0, keepdim=True) - query.mean(dim=0, keepdim=True)
    query_shifted = query + eta

    # augmented set
    query_aug = torch.cat([support, query_shifted], dim=0)  # (N_s + N_q, D)

    # cosine assignment
    aug_norm = F.normalize(query_aug, p=2, dim=-1, eps=eps)
    proto_norm = F.normalize(init_prototypes, p=2, dim=-1, eps=eps)

    cos_sim = aug_norm @ proto_norm.T  # (N_s + N_q, C)
    pred_idx = torch.argmax(cos_sim, dim=1)

    W = F.softmax(temp * cos_sim, dim=1)

    rectified_prototypes = []

    for i in range(num_classes):
        mask = pred_idx == i

        if mask.sum() == 0:
            rectified_prototypes.append(init_prototypes[i:i + 1])
        else:
            weights = W[mask, i:i + 1]
            samples = query_aug[mask]

            proto = (weights * samples).sum(dim=0, keepdim=True) / (
                weights.sum(dim=0, keepdim=True) + eps
            )

            rectified_prototypes.append(proto)

    rectified_prototypes = torch.cat(rectified_prototypes, dim=0)

    if rectified_prototypes.shape[0] != num_classes:
        rectified_prototypes = init_prototypes

    return rectified_prototypes, class_labels


def create_affinity(X, knn=3):
    """
    Args:
        X: numpy array, shape (N_q, D)

    Returns:
        W: sparse affinity matrix, shape (N_q, N_q)
    """
    N, D = X.shape

    knn = min(knn, N)

    nbrs = NearestNeighbors(n_neighbors=knn).fit(X)
    _, knnind = nbrs.kneighbors(X)

    row = np.repeat(np.arange(N), knn - 1)
    col = knnind[:, 1:].reshape(-1)
    data = np.ones(N * (knn - 1), dtype=np.float32)

    W = sparse.csc_matrix(
        (data, (row, col)),
        shape=(N, N),
        dtype=np.float32,
    )

    return W


def softmax_np(Y_in):
    """
    Row-wise softmax.
    """
    Y_in = Y_in - np.max(Y_in, axis=1, keepdims=True)
    Y_out = np.exp(Y_in)
    Y_out = Y_out / np.sum(Y_out, axis=1, keepdims=True)
    return Y_out


def entropy_energy(Y, unary, kernel, lmd, eps=1e-20):
    """
    Args:
        Y:      (N_q, C)
        unary:  (N_q, C)
        kernel: sparse matrix, (N_q, N_q)
    """
    pairwise = kernel.dot(Y)
    temp = unary * Y - lmd * pairwise * Y
    E = (Y * np.log(np.maximum(Y, eps)) + temp).sum()
    return E


def bound_update(
    unary,
    kernel,
    lmd=0.7,
    bound_iteration=20,
    tol=1e-6,
):
    """
    Args:
        unary:  (N_q, C)
        kernel: sparse matrix, (N_q, N_q)

    Returns:
        pred_idx: (N_q,)
        energy_list: list
    """
    old_E = float("inf")

    Y = softmax_np(-unary)
    energy_list = []

    for i in range(bound_iteration):
        additive = -unary

        mul_kernel = kernel.dot(Y)
        Y_pairwise = -lmd * mul_kernel

        additive = additive - Y_pairwise
        Y = softmax_np(additive)

        E = entropy_energy(
            Y=Y,
            unary=unary,
            kernel=kernel,
            lmd=lmd,
        )

        energy_list.append(E)

        if i > 1 and abs(E - old_E) <= tol * abs(old_E):
            break

        old_E = E

    pred_idx = np.argmax(Y, axis=1)

    return pred_idx, energy_list



def run_laplacianshot(
    features,
    labels,
    outlier_mask,
    N_way=5,
    K_shot=5,
    N_outliers=75,
    knn=3,
    lmd=0.7,
    iter=20,
    norm_type="L2N",
    train_mean=None,
    proto_rect=False,
    temp=100.0,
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

    device = support.device

    support = support.float()
    query = query.float()
    support_labels = y_s.long().to(device)

    if train_mean is not None:
        train_mean = train_mean.to(device).float()

    # Normalize support and query features
    support, query = normalize_features_laplacian(
        support=support,
        query=query,
        norm_type=norm_type,
        train_mean=train_mean,
        eps=eps
    )

    # Compute or rectify class prototypes
    if proto_rect:
        prototypes, class_labels = proto_rectification_laplacian(
            support=support,
            support_labels=support_labels,
            query=query,
            temp=temp,
            eps=eps
        )
    else:
        prototypes, class_labels = compute_prototypes_torch(
            features=support,
            labels=support_labels
        )

    # Convert features to NumPy for LaplacianShot optimization
    support_np = prototypes.detach().cpu().numpy()
    query_np = query.detach().cpu().numpy()

    # Compute Euclidean distances from queries to prototypes
    distance = LA.norm(
        support_np[:, None, :] - query_np[None, :, :],
        ord=2,
        axis=-1
    )

    # Construct unary potentials using squared distances
    unary = distance.T ** 2

    # Use the minimum unary potential as the outlier score
    outlier_scores = unary.min(axis=1)

    # Construct the query affinity graph
    W = create_affinity(
        X=query_np,
        knn=knn
    )

    # Perform LaplacianShot inference
    pred_idx, energy_list = bound_update(
        unary=unary,
        kernel=W,
        lmd=lmd,
        bound_iteration=iter
    )

    pred_idx = torch.from_numpy(pred_idx).long().to(device)
    out = class_labels.to(device)[pred_idx]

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
        acc = float("nan")

    # Compute AUROC and AUPR with outliers as the positive class
    if outlier_mask.any() and (~outlier_mask).any():
        y_true = outlier_mask.detach().cpu().numpy()

        auroc = roc_auc_score(
            y_true,
            outlier_scores
        )

        aupr = average_precision_score(
            y_true,
            outlier_scores
        )
    else:
        auroc = 0.5
        aupr = 0.5

    # Synchronize CUDA before stopping the timer
    if features.is_cuda:
        torch.cuda.synchronize(features.device)

    runtime = time.perf_counter() - start_time

    return acc, auroc, aupr, runtime