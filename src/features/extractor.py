from __future__ import annotations

import json
import pickle
import os
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import ImageFolder
from tqdm import tqdm

from .models import MODEL_CONFIGS


IMAGE_EXTENSIONS = [
    ".JPEG", ".jpeg", ".jpg", ".JPG", ".png", ".PNG",
    ".bmp", ".BMP", ".webp", ".WEBP",
]


class SplitListDataset(Dataset):
    """
    Dataset backed by a list of samples from a JSON split.

    Supported sample formats
    ------------------------
    1. Sequence form used by the original extraction code:
           [relative_image_path, label_id, label_name]

    2. Mapping form:
           {
               "filename": "class_x/image.jpg",
               "label": "class_x"
           }

       The path key and label key are configurable.
    """

    def __init__(
        self,
        root: str | Path,
        samples: list[Any],
        path_col: str = "filename",
        label_col: str = "label",
    ):
        self.root = Path(root)
        self.path_col = path_col
        self.label_col = label_col

        parsed = [
            self._parse_sample(sample)
            for sample in samples
        ]

        class_names = sorted({
            str(class_name)
            for _, class_name in parsed
        })

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(class_names)
        }
        self.idx_to_class = {
            index: class_name
            for class_name, index in self.class_to_idx.items()
        }

        self.samples = []

        for rel_path, class_name in parsed:
            image_path = resolve_image_path(
                root=self.root,
                rel_path=rel_path,
                class_name=str(class_name),
            )
            label = self.class_to_idx[str(class_name)]
            self.samples.append((str(image_path), label))

    def _parse_sample(self, sample):
        if isinstance(sample, dict):
            if self.path_col not in sample:
                raise ValueError(
                    f"JSON sample is missing path field {self.path_col!r}: "
                    f"{sample}"
                )
            if self.label_col not in sample:
                raise ValueError(
                    f"JSON sample is missing label field {self.label_col!r}: "
                    f"{sample}"
                )
            return str(sample[self.path_col]), str(sample[self.label_col])

        if isinstance(sample, (list, tuple)):
            if len(sample) >= 3:
                # Original format:
                # [relative_image_path, label_id, label_name]
                return str(sample[0]), str(sample[2])

            if len(sample) == 2:
                # Also accept [relative_image_path, label]
                return str(sample[0]), str(sample[1])

        raise ValueError(
            "Unsupported JSON sample format. Expected either "
            "[relative_path, label_id, label_name], "
            "[relative_path, label], or a mapping with path/label fields. "
            f"Got: {sample!r}"
        )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return Image.open(path).convert("RGB"), label


class CSVDataset(Dataset):
    """
    CSV-backed dataset.

    Two modes are supported without changing the legacy behavior:

    1) single CSV with a split column (original generic extractor):
         filename,label,split
         img1.jpg,class_a,train

       `split_name` selects rows through `split_col`.

    2) one CSV per split (new convenience mode):
       when `filter_by_split=False`, the already-selected file is used
       as-is. Both header-based CSV and the original two-column
       no-header [label, filename] format are accepted.
    """

    def __init__(
        self,
        root,
        split_file,
        split_name=None,
        path_col="filename",
        label_col="label",
        split_col="split",
        csv_header="auto",
        filter_by_split=True,
    ):
        self.root = Path(root)
        self.split_file = Path(split_file)

        if not self.split_file.exists():
            raise FileNotFoundError(
                f"CSV split file does not exist: {self.split_file}"
            )

        df = self._read_csv(
            path_col=path_col,
            label_col=label_col,
            split_col=split_col,
            csv_header=csv_header,
            filter_by_split=filter_by_split,
        )

        if (
            filter_by_split
            and split_name is not None
            and split_name != "all"
        ):
            if split_col not in df.columns:
                raise ValueError(
                    f"CSV split column {split_col!r} was not found. "
                    f"Available columns: {list(df.columns)}"
                )

            df = df[
                df[split_col]
                .astype(str)
                .str.lower()
                .eq(str(split_name).lower())
            ]

        self.df = df.reset_index(drop=True)

        if len(self.df) == 0:
            raise ValueError(
                f"No samples found for split={split_name}"
            )

        if path_col not in self.df.columns:
            raise ValueError(
                f"CSV path column {path_col!r} was not found. "
                f"Available columns: {list(self.df.columns)}"
            )

        if label_col not in self.df.columns:
            raise ValueError(
                f"CSV label column {label_col!r} was not found. "
                f"Available columns: {list(self.df.columns)}"
            )

        labels = sorted(
            self.df[label_col]
            .astype(str)
            .unique()
            .tolist()
        )

        self.class_to_idx = {
            class_name: index
            for index, class_name in enumerate(labels)
        }
        self.idx_to_class = {
            index: class_name
            for class_name, index in self.class_to_idx.items()
        }

        self.samples = []

        for _, row in self.df.iterrows():
            rel_path = str(row[path_col])
            class_name = str(row[label_col])
            label = self.class_to_idx[class_name]

            image_path = resolve_image_path(
                root=self.root,
                rel_path=rel_path,
                class_name=class_name,
            )

            self.samples.append(
                (str(image_path), label)
            )

    def _read_csv(
        self,
        path_col,
        label_col,
        split_col,
        csv_header,
        filter_by_split,
    ):
        if csv_header not in {"auto", "none", "header"}:
            raise ValueError(
                "csv_header must be one of: auto, none, header"
            )

        if csv_header == "header":
            return pd.read_csv(self.split_file)

        if csv_header == "none":
            df = pd.read_csv(
                self.split_file,
                header=None,
            )
            if df.shape[1] != 2:
                raise ValueError(
                    "A no-header CSV must contain exactly two columns "
                    f"(label, filename), got shape={df.shape}."
                )
            df = df.copy()
            df.columns = [
                label_col,
                path_col,
            ]
            return df

        # auto
        header_df = pd.read_csv(
            self.split_file
        )

        required_header_columns = {
            path_col,
            label_col,
        }

        # For the original single-CSV logic, a split column is also
        # required when split filtering is enabled.
        if filter_by_split:
            required_header_columns.add(
                split_col
            )

        if required_header_columns.issubset(
            set(header_df.columns)
        ):
            return header_df

        # Fallback to the original simple two-column, no-header CSV.
        no_header_df = pd.read_csv(
            self.split_file,
            header=None,
        )

        if no_header_df.shape[1] != 2:
            raise ValueError(
                "Could not interpret CSV. Expected either a header-based "
                f"CSV with columns {sorted(required_header_columns)} or "
                "a two-column no-header CSV (label, filename)."
            )

        no_header_df = no_header_df.copy()
        no_header_df.columns = [
            label_col,
            path_col,
        ]
        return no_header_df

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return Image.open(path).convert("RGB"), label



def normalize_two_column_csv(
    df: pd.DataFrame,
    path_col: str,
    label_col: str,
) -> pd.DataFrame:
    if df.shape[1] != 2:
        raise ValueError(
            "A no-header CSV split must contain exactly two columns "
            f"(label, filename), got shape={df.shape}."
        )

    out = df.copy()
    out.columns = [label_col, path_col]
    return out.reset_index(drop=True)


def validate_named_columns(
    df: pd.DataFrame,
    path_col: str,
    label_col: str,
) -> None:
    missing = [
        column
        for column in (path_col, label_col)
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"CSV is missing required columns {missing}. "
            f"Available columns: {list(df.columns)}"
        )


def resolve_image_path(
    root: str | Path,
    rel_path: str | Path,
    class_name: str | None = None,
) -> Path:
    """
    Preserve the path-search behavior of the original extractor while
    also supporting paths already containing class subdirectories.
    """
    root = Path(root)
    rel_path = Path(rel_path)

    candidates = [
        root / rel_path,
        root / "images" / rel_path,
    ]

    if class_name is not None:
        candidates.extend([
            root / class_name / rel_path,
            root / class_name / "images" / rel_path,
        ])

    for path in candidates:
        if path.exists():
            return path

    # Preserve the original extension-case fallback.
    stem_path = rel_path.with_suffix("")

    for extension in IMAGE_EXTENSIONS:
        candidate_rel = Path(
            str(stem_path) + extension
        )

        candidates = [
            root / candidate_rel,
            root / "images" / candidate_rel,
        ]

        if class_name is not None:
            candidates.extend([
                root / class_name / candidate_rel,
                root / class_name / "images" / candidate_rel,
            ])

        for path in candidates:
            if path.exists():
                return path

    raise FileNotFoundError(
        f"Cannot find image: rel_path={rel_path}, "
        f"class_name={class_name}, root={root}"
    )


def load_json_split(
    split_file: str | Path,
    split_name: str,
) -> list[Any]:
    split_file = Path(split_file)

    if not split_file.exists():
        raise FileNotFoundError(
            f"JSON split file does not exist: {split_file}"
        )

    with open(
        split_file,
        "r",
        encoding="utf-8",
    ) as file:
        data = json.load(file)

    if not isinstance(data, dict):
        raise ValueError(
            "JSON split file must contain a mapping such as "
            "{'train': [...], 'val': [...], 'test': [...]}."
        )

    if split_name not in data:
        raise ValueError(
            f"Cannot find split {split_name!r} in JSON file "
            f"{split_file}. Available splits: {sorted(data)}"
        )

    samples = data[split_name]

    if not isinstance(samples, list):
        raise ValueError(
            f"JSON split {split_name!r} must contain a list."
        )

    return samples



def load_pickle_split(
    split_file: str | Path,
    split_name: str,
):
    split_file = Path(split_file)

    if not split_file.exists():
        raise FileNotFoundError(
            f"Pickle split file does not exist: {split_file}"
        )

    with open(split_file, "rb") as file:
        data = pickle.load(file)

    if split_name not in data:
        raise ValueError(
            f"Cannot find split {split_name!r} in pickle file "
            f"{split_file}."
        )

    return data[split_name]


def build_dataset(
    dataset_type: str,
    dataset_path: str | Path,
    split_file: str | Path | None = None,
    split_name: str = "all",
    path_col: str = "filename",
    label_col: str = "label",
    split_col: str = "split",
    csv_header: str = "auto",
):
    """
    Behavior-preserving superset of the original generic extractor.

    Supported dataset_type values
    -----------------------------
    imagefolder
        torchvision ImageFolder.

    csv
        One header-based CSV containing a split column. This preserves
        the original generic extractor behavior.

    csv_files
        Separate train/val/test CSV files. The selected CSV is already
        resolved by the dataset config and is therefore not filtered by
        split_col. Two-column no-header CSVs remain supported.

    json_split
        One JSON mapping with train/val/test keys.

    pickle_split
        One pickle mapping with train/val/test keys.
    """
    if dataset_type == "imagefolder":
        dataset = ImageFolder(dataset_path)
        dataset.idx_to_class = {
            value: key
            for key, value in dataset.class_to_idx.items()
        }
        return dataset

    if dataset_type == "csv":
        if split_file is None:
            raise ValueError(
                "split_file is required for dataset_type='csv'."
            )

        return CSVDataset(
            root=dataset_path,
            split_file=split_file,
            split_name=split_name,
            path_col=path_col,
            label_col=label_col,
            split_col=split_col,
            csv_header="header",
            filter_by_split=True,
        )

    if dataset_type == "csv_files":
        if split_file is None:
            raise ValueError(
                "split_file is required for dataset_type='csv_files'."
            )

        return CSVDataset(
            root=dataset_path,
            split_file=split_file,
            split_name=split_name,
            path_col=path_col,
            label_col=label_col,
            split_col=split_col,
            csv_header=csv_header,
            filter_by_split=False,
        )

    if dataset_type == "json_split":
        if split_file is None:
            raise ValueError(
                "split_file is required for dataset_type='json_split'."
            )

        samples = load_json_split(
            split_file=split_file,
            split_name=split_name,
        )

        return SplitListDataset(
            root=dataset_path,
            samples=samples,
            path_col=path_col,
            label_col=label_col,
        )

    if dataset_type == "pickle_split":
        if split_file is None:
            raise ValueError(
                "split_file is required for dataset_type='pickle_split'."
            )

        samples = load_pickle_split(
            split_file=split_file,
            split_name=split_name,
        )

        return SplitListDataset(
            root=dataset_path,
            samples=samples,
            path_col=path_col,
            label_col=label_col,
        )

    raise ValueError(
        f"Unknown dataset_type={dataset_type!r}. "
        "Use imagefolder, csv, csv_files, json_split, or pickle_split."
    )



def collate_fn(batch):
    images, labels = zip(*batch)
    return list(images), torch.tensor(
        labels,
        dtype=torch.long,
    )


def get_paths_from_dataset(dataset):
    return [
        sample[0]
        for sample in dataset.samples
    ]


@torch.no_grad()
def extract_batch_features(
    model,
    inputs,
    pooling,
    model_name,
):
    outputs = model(
        **inputs,
        output_hidden_states=False,
    )

    name = model_name.lower()

    if pooling == "cls":
        if not hasattr(
            outputs,
            "last_hidden_state",
        ):
            raise ValueError(
                f"{model_name} does not provide last_hidden_state."
            )

        features = (
            outputs.last_hidden_state[:, 0]
        )

    elif pooling == "mean":
        if not hasattr(
            outputs,
            "last_hidden_state",
        ):
            raise ValueError(
                f"{model_name} does not provide last_hidden_state."
            )

        hidden = outputs.last_hidden_state

        if "distilled" in name:
            features = hidden[:, 2:].mean(
                dim=1
            )
        elif (
            "deit" in name
            or "vit" in name
            or "dinov2" in name
        ):
            features = hidden[:, 1:].mean(
                dim=1
            )
        else:
            features = hidden.mean(
                dim=1
            )

    elif pooling == "gap":
        if (
            hasattr(outputs, "pooler_output")
            and outputs.pooler_output is not None
        ):
            features = outputs.pooler_output

            if features.ndim == 4:
                features = features.mean(
                    dim=(-2, -1)
                )

        elif hasattr(
            outputs,
            "last_hidden_state",
        ):
            hidden = outputs.last_hidden_state

            if hidden.ndim == 4:
                features = hidden.mean(
                    dim=(-2, -1)
                )
            elif hidden.ndim == 3:
                features = hidden.mean(
                    dim=1
                )
            else:
                raise ValueError(
                    "Unsupported last_hidden_state "
                    f"shape: {hidden.shape}"
                )
        else:
            raise ValueError(
                "Cannot extract GAP features "
                f"from {model_name}."
            )

    else:
        raise ValueError(
            f"Unknown pooling method: {pooling}"
        )

    return features


def get_remaining_poolings(
    output_dir,
    prefix,
    poolings,
    overwrite=False,
):
    os.makedirs(
        output_dir,
        exist_ok=True,
    )

    if overwrite:
        return list(poolings)

    remaining = []

    for pooling in poolings:
        save_path = (
            Path(output_dir)
            / f"{prefix}_{pooling}.pt"
        )

        if save_path.exists():
            print(
                "Found existing file, "
                f"skip: {save_path}"
            )
        else:
            remaining.append(
                pooling
            )

    return remaining


def extract_features_for_model(
    dataset_type,
    dataset_path,
    output_dir,
    model_key,
    split_file=None,
    split_name="test",
    path_col="filename",
    label_col="label",
    split_col="split",
    csv_header="auto",
    batch_size=64,
    num_workers=4,
    device="cuda",
    normalize=True,
    overwrite=False,
    dataset_name=None,
):
    config = MODEL_CONFIGS[model_key]
    model_name = config["name"]
    poolings = config["poolings"]

    prefix = f"{split_name}_{model_key}"

    poolings = get_remaining_poolings(
        output_dir=output_dir,
        prefix=prefix,
        poolings=poolings,
        overwrite=overwrite,
    )

    if len(poolings) == 0:
        print(
            f"Skipping {prefix}: "
            "all outputs exist."
        )
        return

    print(
        f"\nModel: {model_key} | {model_name}"
    )
    print(
        f"Dataset type: {dataset_type}"
    )
    print(
        f"Split: {split_name}"
    )
    print(
        f"Poolings: {poolings}"
    )

    # Import Hugging Face only when actual feature extraction is run.
    # Dataset/split parsing can therefore be validated without the
    # optional transformers dependency.
    from transformers import AutoModel, AutoImageProcessor

    processor = (
        AutoImageProcessor.from_pretrained(
            model_name
        )
    )

    model = (
        AutoModel.from_pretrained(
            model_name
        )
    )

    model.eval().to(device)

    dataset = build_dataset(
        dataset_type=dataset_type,
        dataset_path=dataset_path,
        split_file=split_file,
        split_name=split_name,
        path_col=path_col,
        label_col=label_col,
        split_col=split_col,
        csv_header=csv_header,
    )

    print(
        f"Dataset size: {len(dataset)}"
    )
    print(
        "Number of classes: "
        f"{len(dataset.class_to_idx)}"
    )

    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=str(device).startswith(
            "cuda"
        ),
    )

    all_labels = []
    all_paths = get_paths_from_dataset(
        dataset
    )

    feature_buffers = {
        pooling: []
        for pooling in poolings
    }

    for images, labels in tqdm(
        dataloader,
        desc=f"Extracting {prefix}",
    ):
        inputs = processor(
            images=images,
            return_tensors="pt",
        )

        inputs = {
            key: value.to(
                device,
                non_blocking=True,
            )
            for key, value in inputs.items()
        }

        for pooling in poolings:
            features = extract_batch_features(
                model=model,
                inputs=inputs,
                pooling=pooling,
                model_name=model_name,
            )

            if normalize:
                features = F.normalize(
                    features,
                    p=2,
                    dim=-1,
                )

            feature_buffers[
                pooling
            ].append(
                features.cpu()
            )

        all_labels.append(
            labels
        )

    labels = torch.cat(
        all_labels,
        dim=0,
    )

    for pooling in poolings:
        features = torch.cat(
            feature_buffers[pooling],
            dim=0,
        )

        save_path = (
            Path(output_dir)
            / f"{prefix}_{pooling}.pt"
        )

        torch.save(
            {
                "features": features,
                "labels": labels,
                "paths": all_paths,
                "class_to_idx": dataset.class_to_idx,
                "idx_to_class": dataset.idx_to_class,
                "dataset_name": dataset_name,
                "dataset_type": dataset_type,
                "dataset_path": str(dataset_path),
                "split_file": (
                    str(split_file)
                    if split_file is not None
                    else None
                ),
                "split_name": split_name,
                "model_key": model_key,
                "model_family": config.get(
                    "family"
                ),
                "model_name": model_name,
                "paper_model": bool(
                    config.get(
                        "paper",
                        False,
                    )
                ),
                "pooling": pooling,
                "representation_name": (
                    f"{prefix}_{pooling}"
                ),
                "paper_representation": bool(
                    config.get(
                        "paper",
                        False,
                    )
                ),
                "normalize": normalize,
                "feature_dim": features.shape[1],
                "path_col": path_col,
                "label_col": label_col,
                "split_col": split_col,
                "csv_header": csv_header,
            },
            save_path,
        )

        print(
            f"Saved: {save_path}"
        )
        print(
            f"Feature shape: "
            f"{features.shape}"
        )

    del model

    if str(device).startswith("cuda"):
        torch.cuda.empty_cache()
