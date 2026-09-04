from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.features.models import (
    MODEL_CONFIGS,
    PAPER_MODEL_KEYS,
    PAPER_REPRESENTATIONS,
)
from src.features.extractor import (
    extract_features_for_model,
)


def load_yaml(path: Path) -> dict:
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def resolve_models(
    feature_cfg: dict,
    cli_models,
):
    if cli_models is not None:
        if (
            len(cli_models) == 1
            and cli_models[0] == "paper"
        ):
            return list(
                PAPER_MODEL_KEYS
            )

        unknown = [
            model
            for model in cli_models
            if model not in MODEL_CONFIGS
        ]

        if unknown:
            raise ValueError(
                f"Unknown model(s): {unknown}. "
                f"Available: "
                f"{sorted(MODEL_CONFIGS)}"
            )

        return cli_models

    model_set = feature_cfg.get(
        "model_set",
        "paper",
    )

    if model_set == "paper":
        return list(
            PAPER_MODEL_KEYS
        )

    if model_set == "custom":
        models = feature_cfg.get(
            "models"
        )

        if not models:
            raise ValueError(
                "model_set='custom' requires "
                "a non-empty models list."
            )

        return list(models)

    raise ValueError(
        f"Unknown model_set={model_set!r}."
    )


def resolve_dataset_entry(
    dataset_cfg: dict,
    dataset_name: str,
    split_name: str | None,
) -> dict:
    datasets = dataset_cfg.get(
        "datasets",
        {},
    )

    if dataset_name not in datasets:
        raise ValueError(
            f"Unknown dataset {dataset_name!r}. "
            f"Configured: "
            f"{sorted(datasets)}"
        )

    entry = datasets[dataset_name]

    split_name = (
        split_name
        if split_name is not None
        else dataset_cfg.get(
            "default_split",
            "test",
        )
    )

    dataset_type = entry.get(
        "split_type",
        "csv_files",
    )

    if dataset_type not in {
        "csv",
        "csv_files",
        "json_split",
        "pickle_split",
        "imagefolder",
    }:
        raise ValueError(
            f"Dataset {dataset_name!r} has "
            f"unsupported split_type="
            f"{dataset_type!r}."
        )

    root = entry.get("root")

    if root is None:
        raise ValueError(
            f"No root configured for "
            f"{dataset_name!r}."
        )

    if dataset_type == "csv":
        split_file = entry.get(
            "split_file"
        )

        if split_file is None:
            raise ValueError(
                f"No CSV split_file configured "
                f"for {dataset_name!r}."
            )

        csv_cfg = entry.get(
            "csv",
            {},
        )

        path_col = csv_cfg.get(
            "path_col",
            "filename",
        )

        label_col = csv_cfg.get(
            "label_col",
            "label",
        )

        split_col = csv_cfg.get(
            "split_col",
            "split",
        )

        csv_header = "header"

    elif dataset_type == "csv_files":
        split_file = (
            entry.get(
                "splits",
                {},
            )
            .get(split_name)
        )

        if split_file is None:
            raise ValueError(
                f"No CSV split configured for "
                f"{dataset_name!r}, "
                f"split={split_name!r}."
            )

        csv_cfg = entry.get(
            "csv",
            {},
        )

        path_col = csv_cfg.get(
            "path_col",
            "filename",
        )

        label_col = csv_cfg.get(
            "label_col",
            "label",
        )

        split_col = csv_cfg.get(
            "split_col",
            "split",
        )

        csv_header = csv_cfg.get(
            "header",
            "auto",
        )

    elif dataset_type == "json_split":
        split_file = entry.get(
            "split_file"
        )

        if split_file is None:
            raise ValueError(
                f"No JSON split_file configured "
                f"for {dataset_name!r}."
            )

        json_cfg = entry.get(
            "json",
            {},
        )

        path_col = json_cfg.get(
            "path_col",
            "filename",
        )

        label_col = json_cfg.get(
            "label_col",
            "label",
        )

        split_col = "split"
        csv_header = "auto"

    elif dataset_type == "pickle_split":
        split_file = entry.get(
            "split_file"
        )

        if split_file is None:
            raise ValueError(
                f"No pickle split_file configured "
                f"for {dataset_name!r}."
            )

        path_col = "filename"
        label_col = "label"
        split_col = "split"
        csv_header = "auto"

    else:
        split_file = None
        path_col = "filename"
        label_col = "label"
        split_col = "split"
        csv_header = "auto"

    feature_root = (
        entry.get("feature_root")
        or entry.get("output_dir")
    )

    if feature_root is None:
        raise ValueError(
            f"No feature_root configured "
            f"for {dataset_name!r}."
        )

    # Store each split in its own directory while preserving
    # the original <split>_<model>_<pooling>.pt filename.
    output_dir = str(
        Path(feature_root)
        / split_name
    )

    return {
        "dataset_name": dataset_name,
        "dataset_type": dataset_type,
        "dataset_path": root,
        "split_name": split_name,
        "split_file": split_file,
        "output_dir": output_dir,
        "path_col": path_col,
        "label_col": label_col,
        "split_col": split_col,
        "csv_header": csv_header,
    }


def resolve_datasets(
    dataset_cfg: dict,
    requested: list[str] | None,
    split_name: str | None,
) -> list[dict]:
    configured = dataset_cfg.get(
        "datasets",
        {},
    )

    if not configured:
        raise ValueError(
            "No datasets are configured."
        )

    names = (
        list(configured)
        if requested is None
        else list(requested)
    )

    unknown = [
        name
        for name in names
        if name not in configured
    ]

    if unknown:
        raise ValueError(
            f"Unknown dataset(s): {unknown}. "
            f"Configured: "
            f"{sorted(configured)}"
        )

    return [
        resolve_dataset_entry(
            dataset_cfg=dataset_cfg,
            dataset_name=name,
            split_name=split_name,
        )
        for name in names
    ]


def apply_single_dataset_overrides(
    datasets: list[dict],
    *,
    dataset_type=None,
    dataset_path=None,
    split_file=None,
    output_dir=None,
    path_col=None,
    label_col=None,
    split_col=None,
    csv_header=None,
):
    override_values = [
        dataset_type,
        dataset_path,
        split_file,
        output_dir,
        path_col,
        label_col,
        split_col,
        csv_header,
    ]

    if not any(
        value is not None
        for value in override_values
    ):
        return datasets

    if len(datasets) != 1:
        raise ValueError(
            "Dataset-specific path/format "
            "overrides can only be used "
            "when exactly one dataset is "
            "selected."
        )

    dataset = dict(
        datasets[0]
    )

    if dataset_type is not None:
        dataset["dataset_type"] = (
            dataset_type
        )

    if dataset_path is not None:
        dataset["dataset_path"] = (
            dataset_path
        )

    if split_file is not None:
        dataset["split_file"] = (
            split_file
        )

    if output_dir is not None:
        dataset["output_dir"] = (
            output_dir
        )

    if path_col is not None:
        dataset["path_col"] = (
            path_col
        )

    if label_col is not None:
        dataset["label_col"] = (
            label_col
        )

    if split_col is not None:
        dataset["split_col"] = (
            split_col
        )

    if csv_header is not None:
        dataset["csv_header"] = (
            csv_header
        )

    return [dataset]


def print_dataset_config(
    dataset_cfg: dict,
):
    default_split = dataset_cfg.get(
        "default_split",
        "test",
    )

    print(
        f"Default split: "
        f"{default_split}\n"
    )

    for name, entry in (
        dataset_cfg.get(
            "datasets",
            {},
        ).items()
    ):
        split_type = entry.get(
            "split_type",
            "csv_files",
        )

        print(name)
        print(
            f"  root       : "
            f"{entry.get('root')}"
        )
        print(
            f"  split_type : "
            f"{split_type}"
        )
        print(
            f"  feature_root: "
            f"{entry.get('feature_root', entry.get('output_dir'))}"
        )

        if split_type == "csv_files":
            print("  splits:")

            for split, path in (
                entry.get(
                    "splits",
                    {},
                ).items()
            ):
                print(
                    f"    {split:<5}: "
                    f"{path}"
                )

        elif split_type in {"csv", "json_split", "pickle_split"}:
            print(
                f"  split_file : "
                f"{entry.get('split_file')}"
            )

        print()


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Extract Hugging Face image "
            "features for one or multiple "
            "configured datasets."
        )
    )

    parser.add_argument(
        "--feature-config",
        type=Path,
        default=Path(
            "configs/features.yaml"
        ),
    )

    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=Path(
            "configs/datasets.yaml"
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "One or more configured "
            "dataset names. Default: all."
        ),
    )

    parser.add_argument(
        "--split",
        choices=[
            "train",
            "val",
            "test",
        ],
        default=None,
        help=(
            "Split to process for every "
            "selected dataset. Default: "
            "datasets.yaml default_split."
        ),
    )

    parser.add_argument(
        "--splits",
        nargs="+",
        choices=[
            "train",
            "val",
            "test",
        ],
        default=None,
        help=(
            "Process multiple splits sequentially, e.g. "
            "--splits train val test. When supplied, this "
            "takes precedence over --split."
        ),
    )

    # Single-dataset format/path overrides.
    parser.add_argument(
        "--dataset-type",
        choices=[
            "csv",
            "csv_files",
            "json_split",
            "pickle_split",
            "imagefolder",
        ],
        default=None,
    )

    parser.add_argument(
        "--dataset-path",
        default=None,
    )

    parser.add_argument(
        "--split-file",
        default=None,
    )

    parser.add_argument(
        "--output-dir",
        default=None,
    )

    parser.add_argument(
        "--path-col",
        default=None,
    )

    parser.add_argument(
        "--label-col",
        default=None,
    )

    parser.add_argument(
        "--split-col",
        default=None,
    )

    parser.add_argument(
        "--csv-header",
        choices=[
            "auto",
            "none",
            "header",
        ],
        default=None,
    )

    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--num-workers",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--device",
        default=None,
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
    )

    parser.add_argument(
        "--no-normalize",
        action="store_true",
    )

    parser.add_argument(
        "--list-datasets",
        action="store_true",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
    )

    parser.add_argument(
        "--list-paper-representations",
        action="store_true",
    )

    args = parser.parse_args()

    feature_cfg = load_yaml(
        args.feature_config
    )
    dataset_cfg = load_yaml(
        args.dataset_config
    )

    if args.list_datasets:
        print_dataset_config(
            dataset_cfg
        )
        return

    if args.list_models:
        for key, model_cfg in (
            MODEL_CONFIGS.items()
        ):
            tag = (
                "paper"
                if model_cfg.get(
                    "paper",
                    False,
                )
                else "optional"
            )

            print(
                f"{key:<20} "
                f"{model_cfg['family']:<10} "
                f"{model_cfg['poolings']!s:<18} "
                f"[{tag}] "
                f"{model_cfg['name']}"
            )
        return

    if args.list_paper_representations:
        for name in (
            PAPER_REPRESENTATIONS
        ):
            print(name)

        print(
            f"\nTotal: "
            f"{len(PAPER_REPRESENTATIONS)}"
        )
        return

    requested_splits = (
        args.splits
        if args.splits is not None
        else [
            (
                args.split
                if args.split is not None
                else dataset_cfg.get(
                    "default_split",
                    "test",
                )
            )
        ]
    )

    resolved_by_split = []

    for split_name in requested_splits:
        split_datasets = resolve_datasets(
            dataset_cfg=dataset_cfg,
            requested=args.datasets,
            split_name=split_name,
        )

        split_datasets = (
            apply_single_dataset_overrides(
                split_datasets,
                dataset_type=args.dataset_type,
                dataset_path=args.dataset_path,
                split_file=args.split_file,
                output_dir=args.output_dir,
                path_col=args.path_col,
                label_col=args.label_col,
                split_col=args.split_col,
                csv_header=args.csv_header,
            )
        )

        resolved_by_split.extend(
            split_datasets
        )

    datasets = resolved_by_split

    models = resolve_models(
        feature_cfg,
        args.models,
    )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else feature_cfg.get(
            "batch_size",
            64,
        )
    )

    num_workers = (
        args.num_workers
        if args.num_workers is not None
        else feature_cfg.get(
            "num_workers",
            4,
        )
    )

    device = (
        args.device
        if args.device is not None
        else feature_cfg.get(
            "device",
            "cuda",
        )
    )

    normalize = (
        False
        if args.no_normalize
        else feature_cfg.get(
            "normalize",
            True,
        )
    )

    overwrite = (
        args.overwrite
        or feature_cfg.get(
            "overwrite",
            False,
        )
    )

    print("Feature extraction")
    print("==================")
    print(
        "Datasets: "
        f"{[d['dataset_name'] for d in datasets]}"
    )
    print(
        "Splits  : "
        f"{sorted({d['split_name'] for d in datasets})}"
    )
    print(
        f"Models  : {models}"
    )
    print(
        f"Device  : {device}"
    )

    for dataset_index, dataset in enumerate(
        datasets,
        start=1,
    ):
        print(
            "\n" + "=" * 80
        )
        print(
            f"[{dataset_index}/"
            f"{len(datasets)}] "
            f"{dataset['dataset_name']}"
        )
        print(
            f"Type       : "
            f"{dataset['dataset_type']}"
        )
        print(
            f"Root       : "
            f"{dataset['dataset_path']}"
        )
        print(
            f"Split      : "
            f"{dataset['split_name']}"
        )
        print(
            f"Split file : "
            f"{dataset['split_file']}"
        )
        print(
            f"Output     : "
            f"{dataset['output_dir']}"
        )
        print(
            "=" * 80
        )

        for model_key in models:
            extract_features_for_model(
                dataset_name=dataset[
                    "dataset_name"
                ],
                dataset_type=dataset[
                    "dataset_type"
                ],
                dataset_path=dataset[
                    "dataset_path"
                ],
                output_dir=dataset[
                    "output_dir"
                ],
                model_key=model_key,
                split_file=dataset[
                    "split_file"
                ],
                split_name=dataset[
                    "split_name"
                ],
                path_col=dataset[
                    "path_col"
                ],
                label_col=dataset[
                    "label_col"
                ],
                split_col=dataset[
                    "split_col"
                ],
                csv_header=dataset[
                    "csv_header"
                ],
                batch_size=batch_size,
                num_workers=num_workers,
                device=device,
                normalize=normalize,
                overwrite=overwrite,
            )

    print(
        "\nAll requested feature "
        "extractions completed."
    )


if __name__ == "__main__":
    main()
