from __future__ import annotations

import argparse
from pathlib import Path
import sys

import pandas as pd
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.evaluation.bootstrap import (
    compute_paired_bootstrap_results,
    compute_paired_bootstrap_after_outlier_average,
)


def build_method_pairs(
    csv_path,
    reference_method,
    compare_with,
):
    df = pd.read_csv(csv_path)

    available_methods = sorted(
        df["method"]
        .dropna()
        .astype(str)
        .unique()
    )

    if reference_method not in available_methods:
        raise ValueError(
            f"Reference method {reference_method!r} was not found. "
            f"Available methods: {available_methods}"
        )

    if compare_with == "all":
        target_methods = [
            method
            for method in available_methods
            if method != reference_method
        ]
    else:
        target_methods = list(
            compare_with
        )

        missing = sorted(
            set(target_methods)
            - set(available_methods)
        )

        if missing:
            raise ValueError(
                f"Comparison methods not found: {missing}. "
                f"Available methods: {available_methods}"
            )

        target_methods = [
            method
            for method in target_methods
            if method != reference_method
        ]

    return [
        (reference_method, method)
        for method in target_methods
    ]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Paired bootstrap analysis over common few-shot episodes "
            "using YAML defaults with command-line overrides."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path(
            "configs/paired_analysis.yaml"
        ),
    )
    parser.add_argument(
        "--csv-path",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--reference-method",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--compare-with",
        nargs="+",
        default=None,
        help=(
            "Methods compared against the reference, or use "
            "'all'."
        ),
    )
    parser.add_argument(
        "--metrics",
        nargs="+",
        choices=[
            "accuracy",
            "auroc",
            "aupr",
        ],
        default=None,
    )
    parser.add_argument(
        "--mode",
        choices=[
            "after_outlier_average",
            "per_outlier",
        ],
        default=None,
    )
    parser.add_argument(
        "--accuracy-outliers",
        nargs="+",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--detection-outliers",
        nargs="+",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=None,
        help="Number of bootstrap resamples.",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="Confidence level, e.g. 0.95.",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=None,
    )

    dinov3_group = parser.add_mutually_exclusive_group()
    dinov3_group.add_argument(
        "--exclude-dinov3",
        dest="exclude_dinov3",
        action="store_true",
    )
    dinov3_group.add_argument(
        "--include-dinov3",
        dest="exclude_dinov3",
        action="store_false",
    )
    parser.set_defaults(
        exclude_dinov3=None
    )

    args = parser.parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as f:
        cfg = yaml.safe_load(f)

    csv_path = (
        args.csv_path
        if args.csv_path is not None
        else Path(cfg["csv_path"])
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(cfg["output_dir"])
    )

    reference_method = (
        args.reference_method
        if args.reference_method is not None
        else cfg["reference_method"]
    )

    if args.compare_with is None:
        compare_with = cfg.get(
            "compare_with",
            "all",
        )
    elif (
        len(args.compare_with) == 1
        and args.compare_with[0] == "all"
    ):
        compare_with = "all"
    else:
        compare_with = args.compare_with

    metrics = (
        args.metrics
        if args.metrics is not None
        else cfg.get(
            "metrics",
            ["accuracy", "auroc", "aupr"],
        )
    )

    mode = (
        args.mode
        if args.mode is not None
        else cfg.get(
            "mode",
            "after_outlier_average",
        )
    )

    accuracy_outliers = (
        args.accuracy_outliers
        if args.accuracy_outliers is not None
        else cfg.get(
            "accuracy_outlier_levels",
            [0, 5, 10, 15],
        )
    )

    detection_outliers = (
        args.detection_outliers
        if args.detection_outliers is not None
        else cfg.get(
            "detection_outlier_levels",
            [5, 10, 15],
        )
    )

    n_bootstrap = int(
        args.bootstrap
        if args.bootstrap is not None
        else cfg.get(
            "n_bootstrap",
            10000,
        )
    )

    confidence_level = float(
        args.confidence
        if args.confidence is not None
        else cfg.get(
            "confidence_level",
            0.95,
        )
    )

    random_state = int(
        args.random_state
        if args.random_state is not None
        else cfg.get(
            "random_state",
            42,
        )
    )

    exclude_dinov3 = (
        args.exclude_dinov3
        if args.exclude_dinov3 is not None
        else bool(
            cfg.get(
                "exclude_dinov3",
                True,
            )
        )
    )

    method_pairs = build_method_pairs(
        csv_path=csv_path,
        reference_method=reference_method,
        compare_with=compare_with,
    )

    print("Paired-bootstrap configuration")
    print("------------------------------")
    print(f"CSV                : {csv_path}")
    print(f"Output             : {output_dir}")
    print(f"Reference          : {reference_method}")
    print(f"Compare with       : {compare_with}")
    print(f"Metrics            : {metrics}")
    print(f"Mode               : {mode}")
    print(f"Accuracy outliers  : {accuracy_outliers}")
    print(f"Detection outliers : {detection_outliers}")
    print(f"Bootstrap          : {n_bootstrap}")
    print(f"Confidence         : {confidence_level}")
    print(f"Exclude DINOv3     : {exclude_dinov3}")

    if mode == "after_outlier_average":
        compute_paired_bootstrap_after_outlier_average(
            csv_path=csv_path,
            method_pairs=method_pairs,
            metrics=tuple(metrics),
            accuracy_outlier_levels=tuple(
                accuracy_outliers
            ),
            detection_outlier_levels=tuple(
                detection_outliers
            ),
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            random_state=random_state,
            exclude_dinov3=exclude_dinov3,
            output_dir=output_dir,
        )

    else:
        compute_paired_bootstrap_results(
            csv_path=csv_path,
            method_pairs=method_pairs,
            metrics=tuple(metrics),
            n_bootstrap=n_bootstrap,
            confidence_level=confidence_level,
            random_state=random_state,
            exclude_dinov3=exclude_dinov3,
            output_dir=output_dir,
        )


if __name__ == "__main__":
    main()
