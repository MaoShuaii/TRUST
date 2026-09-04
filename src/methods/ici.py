import time
import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score, average_precision_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


import math
import numpy as np
import torch
import torch.nn.functional as F

from sklearn.svm import SVC
from sklearn.linear_model import LogisticRegression, ElasticNet


def label2onehot(label, num_class):
    result = np.zeros((label.shape[0], num_class), dtype=np.float32)
    for ind, num in enumerate(label):
        result[ind, int(num)] = 1.0
    return result


def build_embedder(reduce="none", d=64):
    reduce = reduce.lower()
    assert reduce in ["isomap", "ltsa", "mds", "lle", "se", "pca", "none"]

    if reduce == "none":
        return lambda x: x

    if reduce == "isomap":
        from sklearn.manifold import Isomap
        embed = Isomap(n_components=d)
    elif reduce == "ltsa":
        from sklearn.manifold import LocallyLinearEmbedding
        embed = LocallyLinearEmbedding(n_components=d, n_neighbors=5, method="ltsa")
    elif reduce == "mds":
        from sklearn.manifold import MDS
        embed = MDS(n_components=d, metric=False)
    elif reduce == "lle":
        from sklearn.manifold import LocallyLinearEmbedding
        embed = LocallyLinearEmbedding(
            n_components=d,
            n_neighbors=5,
            eigen_solver="dense",
        )
    elif reduce == "se":
        from sklearn.manifold import SpectralEmbedding
        embed = SpectralEmbedding(n_components=d)
    elif reduce == "pca":
        from sklearn.decomposition import PCA
        embed = PCA(n_components=d)

    return lambda x: embed.fit_transform(x)


def build_classifier(classifier="lr", C=1.0):
    assert classifier in ["lr", "svm"]

    if classifier == "svm":
        return SVC(
            C=C,
            gamma="auto",
            kernel="linear",
            probability=True,
        )

    return LogisticRegression(
        C=C,
        solver="lbfgs",
        max_iter=1000,
    )


def expand_ici(
    support_set,
    X_hat,
    y_hat,
    way,
    num_support,
    pseudo_y,
    elasticnet,
    step,
):
    _, coefs, _ = elasticnet.path(
        X_hat,
        y_hat,
        l1_ratio=1.0,
    )

    coefs = np.sum(
        np.abs(coefs.transpose(2, 1, 0)[::-1, num_support:, :]),
        axis=2,
    )

    selected = np.zeros(way)

    for gamma in coefs:
        for i, g in enumerate(gamma):
            if (
                g == 0.0
                and (i + num_support not in support_set)
                and (selected[int(pseudo_y[i])] < step)
            ):
                support_set.append(i + num_support)
                selected[int(pseudo_y[i])] += 1

        if np.sum(selected >= step) == way:
            break

    return support_set
    


def run_ici(
    features,
    labels,
    outlier_mask,
    N_way=5,
    K_shot=5,
    N_outliers=75,
    step=5,
    max_iter=100,
    reduce="pca",
    d=5,
    C=10,
    classifier="lr",
    normalize=True,
    eps=1e-12,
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
    support_labels = y_s.long()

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

    # Convert tensors to NumPy arrays for sklearn
    support_X = support.detach().cpu().numpy()
    query_X = query.detach().cpu().numpy()
    support_y_raw = support_labels.detach().cpu().numpy()

    # Map original labels to consecutive class indices
    class_labels = torch.unique(
        support_labels,
        sorted=True
    )
    way = len(class_labels)

    label_to_index = {
        int(c.item()): i
        for i, c in enumerate(class_labels)
    }

    support_y = np.array(
        [
            label_to_index[int(y)]
            for y in support_y_raw
        ]
    )

    # Determine the number of pseudo-labeling iterations
    if max_iter == "fix":
        num_iter = math.ceil(
            query_X.shape[0] / max(step * way, 1)
        )
    elif max_iter == "auto":
        num_iter = query_X.shape[0]
    else:
        num_iter = int(max_iter)

    # Initialize the classifier
    clf = build_classifier(
        classifier=classifier,
        C=C
    )

    train_X = support_X.copy()
    train_y = support_y.copy()

    unused_mask = np.ones(
        query_X.shape[0],
        dtype=bool
    )

    clf.fit(
        train_X,
        train_y
    )

    # Iteratively select high-confidence query samples
    for _ in range(num_iter):
        if unused_mask.sum() == 0:
            break

        remaining_X = query_X[unused_mask]
        remaining_indices = np.where(unused_mask)[0]

        probs = clf.predict_proba(remaining_X)
        pseudo_y = probs.argmax(axis=1)
        confidence = probs.max(axis=1)

        selected = []

        # Select the most confident samples for each class
        for c in range(way):
            idx_c = np.where(pseudo_y == c)[0]

            if len(idx_c) == 0:
                continue

            top_idx_c = idx_c[
                np.argsort(-confidence[idx_c])[:step]
            ]
            selected.extend(top_idx_c.tolist())

        if len(selected) == 0:
            break

        selected = np.asarray(
            selected,
            dtype=np.int64
        )

        selected_query_indices = remaining_indices[selected]

        new_X = query_X[selected_query_indices]
        new_y = pseudo_y[selected]

        # Add selected query samples to the training set
        train_X = np.concatenate(
            [train_X, new_X],
            axis=0
        )
        train_y = np.concatenate(
            [train_y, new_y],
            axis=0
        )

        unused_mask[selected_query_indices] = False

        clf.fit(
            train_X,
            train_y
        )

    # Compute final query predictions and probabilities
    query_probs = clf.predict_proba(query_X)
    pred_idx = query_probs.argmax(axis=1)

    # Use low maximum class probability as the outlier score
    outlier_scores = 1.0 - query_probs.max(axis=1)

    pred_idx = torch.from_numpy(
        pred_idx
    ).long().to(device)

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
        acc = 0.5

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




