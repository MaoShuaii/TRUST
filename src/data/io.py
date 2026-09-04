from pathlib import Path
import torch


def load_feature_file(pt_path, device=None):
    """Load features and labels from a .pt feature file."""
    pt_path = Path(pt_path)
    data = torch.load(pt_path, map_location=device)

    if isinstance(data, dict):
        feature_key = next((k for k in ("features", "feats", "x") if k in data), None)
        label_key = next((k for k in ("labels", "labels_all", "y") if k in data), None)

        if feature_key is None:
            raise KeyError(
                f"{pt_path} does not contain one of: features / feats / x."
            )
        if label_key is None:
            raise KeyError(
                f"{pt_path} does not contain one of: labels / labels_all / y."
            )

        features = data[feature_key]
        labels = data[label_key]

    elif isinstance(data, (tuple, list)) and len(data) >= 2:
        features, labels = data[0], data[1]

    else:
        raise TypeError(
            f"Unsupported format in {pt_path}. Expected a dict or (features, labels)."
        )

    features = features.float()
    labels = labels.long()

    if device is not None:
        features = features.to(device)
        labels = labels.to(device)

    return features, labels
