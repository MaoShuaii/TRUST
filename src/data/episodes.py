import torch

def sample_support_and_query(
        features, 
        labels_all, 
        classes, 
        class_idx_list, 
        N_way = 20, 
        N_eff = 5, 
        K_shot = 5, 
        N_query_per_class = 15, 
        N_outliers_per_class = 15):
    
    N_query = N_query_per_class * N_eff
    N_outliers = N_outliers_per_class * N_eff

    N_support = K_shot * N_way
    N_total = N_support + N_query + N_outliers

    device = features.device
    outlier_mask = torch.zeros(N_total - N_support, dtype=torch.bool, device=device)
    outlier_mask[N_query:N_total - N_support] = True

    support_classes = classes[torch.randperm(len(classes))[:N_way]]
    query_classes = support_classes[torch.randperm(N_way)[:N_eff]]
    
    # Get indices of inliers per support class
    inlier_idx = [class_idx_list[c] for c in support_classes]
    query_idx_list = [class_idx_list[c] for c in query_classes]
    # Sample support indices
    support_idx = [idx[torch.randperm(len(idx))[:K_shot]] for idx in inlier_idx]
    support_set = [features[idx, :] for idx in support_idx]
    support_set_all = torch.vstack(support_set)
    support_labels = torch.tensor([torch.where(support_classes == x)[0][0] for x in labels_all[torch.cat(support_idx)]]).to(device)

    # Sample query indices outside of support set
    all_query_idx = torch.cat(query_idx_list)
    excluded = torch.cat(support_idx)
    query_idx = all_query_idx[~torch.isin(all_query_idx, excluded)]
    query_idx = query_idx[torch.randperm(len(query_idx))[:N_query]]
    query_set = features[query_idx, :]
    query_labels = torch.tensor([torch.where(query_classes == x)[0][0] for x in labels_all[query_idx]]).to(device)

    # Sample outlier indices
    outlier_classes = classes[~torch.isin(classes, support_classes)]
    outlier_idx_list = [class_idx_list[c] for c in outlier_classes]
    outlier_idx_pool = torch.cat(outlier_idx_list)
    outlier_idx = outlier_idx_pool[torch.randperm(len(outlier_idx_pool))[:N_outliers]]
    outlier_set = features[outlier_idx, :]

    support_labels = labels_all[torch.cat(support_idx)]
    query_labels = labels_all[query_idx]
    support_labels_new = torch.zeros_like(support_labels)
    query_labels_new = torch.zeros_like(query_labels)
    for i, cls in enumerate(support_classes):
        support_labels_new[support_labels == cls] = i
        query_labels_new[query_labels == cls] = i
    support_labels = support_labels_new.to(device)
    query_labels = query_labels_new.to(device)

    outlier_labels = torch.full((N_outliers,), -1, dtype=torch.long, device=device)
    z = torch.vstack([support_set_all, query_set, outlier_set])  # feature vectors
    labels = torch.cat([support_labels, query_labels, outlier_labels])  # true labels for support and query

    return z, labels, outlier_mask