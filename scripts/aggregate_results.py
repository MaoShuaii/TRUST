from __future__ import annotations

import argparse
from pathlib import Path
import sys

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import src.evaluation.aggregation as aggregation


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Aggregate per-trial few-shot results using YAML defaults "
            "with command-line overrides."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/aggregation.yaml"),
    )
    parser.add_argument(
        "--parent-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        default=None,
        help="Shot settings to include.",
    )
    parser.add_argument(
        "--outliers",
        nargs="+",
        type=int,
        default=None,
        help="Outlier settings to include.",
    )
    parser.add_argument(
        "--exclude-backbones",
        nargs="*",
        default=None,
    )
    parser.add_argument(
        "--fixed-backbone",
        type=str,
        default=None,
    )

    args = parser.parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as f:
        cfg = yaml.safe_load(f)

    parent_dir = (
        args.parent_dir
        if args.parent_dir is not None
        else Path(cfg["parent_dir"])
    )

    output_dir = (
        args.output_dir
        if args.output_dir is not None
        else Path(cfg["output_dir"])
    )

    shots = (
        args.shots
        if args.shots is not None
        else cfg.get("shot_filter")
    )

    outliers = (
        args.outliers
        if args.outliers is not None
        else cfg.get("outlier_filter")
    )

    exclude_backbones = (
        args.exclude_backbones
        if args.exclude_backbones is not None
        else cfg.get(
            "exclude_backbones",
            [],
        )
    )

    fixed_backbone = (
        args.fixed_backbone
        if args.fixed_backbone is not None
        else cfg.get("fixed_backbone")
    )

    aggregation.SHOT_FILTER = (
        set(shots)
        if shots is not None
        else None
    )

    aggregation.OUTLIER_FILTER = (
        set(outliers)
        if outliers is not None
        else None
    )

    print("Aggregation configuration")
    print("-------------------------")
    print(f"Parent dir        : {parent_dir}")
    print(f"Output dir        : {output_dir}")
    print(f"Shots             : {shots}")
    print(f"Outliers          : {outliers}")
    print(f"Exclude backbones : {exclude_backbones}")
    print(f"Fixed backbone    : {fixed_backbone}")

    aggregation.save_all_outputs(
        parent_dir=parent_dir,
        output_dir=output_dir,
        exclude_backbones=exclude_backbones,
        fixed_backbone=fixed_backbone,
    )


if __name__ == "__main__":
    main()
