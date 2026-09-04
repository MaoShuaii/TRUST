from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def run_command(command, cwd=PROJECT_ROOT):
    print("\n$", " ".join(str(x) for x in command))

    subprocess.run(
        [str(x) for x in command],
        cwd=cwd,
        check=True,
    )


def make_synthetic_feature_file(
    output_path,
    *,
    seed,
    n_classes=6,
    samples_per_class=12,
    feature_dim=8,
):
    """
    Generate clustered features that are easy enough for a smoke test.
    """
    rng = np.random.default_rng(seed)

    centroids = rng.normal(
        size=(n_classes, feature_dim)
    )

    features = []
    labels = []

    for class_id in range(n_classes):
        class_features = (
            centroids[class_id]
            + 0.15
            * rng.normal(
                size=(
                    samples_per_class,
                    feature_dim,
                )
            )
        )

        features.append(class_features)
        labels.extend(
            [class_id] * samples_per_class
        )

    features = np.concatenate(
        features,
        axis=0,
    )

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    torch.save(
        {
            "features": torch.tensor(
                features,
                dtype=torch.float32,
            ),
            "labels": torch.tensor(
                labels,
                dtype=torch.long,
            ),
        },
        output_path,
    )


def write_experiment_config(
    path,
    *,
    dtd_feature_dir,
    pets_feature_dir,
    output_dir,
    n_outliers_per_class,
):
    config = {
        "seed": 123,
        "device": "auto",
        "experiment": {
            "num_trials": 3,
            "output_dir": str(output_dir),
        },
        "episode": {
            "N_way": 3,
            "N_eff": 2,
            "K_shot": 2,
            "N_query_per_class": 2,
            "N_outliers_per_class": (
                n_outliers_per_class
            ),
        },
        "data": {
            "datasets": {
                "DTD": str(dtd_feature_dir),
                "OxfordPets": str(
                    pets_feature_dir
                ),
            },
        },
        "methods": [
            {
                "name": "paddle",
                "function": "paddle",
                "enabled": True,
                "params": {
                    "iterations": 3,
                    "alpha": 10,
                },
            },
            {
                "name": "oslo",
                "function": "oslo",
                "enabled": True,
                "params": {
                    "inference_steps": 3,
                    "lambda_s": 1.0,
                    "lambda_z": 1.0,
                    "ema_weight": 1.0,
                    "use_inlier_latent": True,
                    "normalize": True,
                },
            },
            {
                "name": "rpaddle",
                "function": "rpaddle",
                "enabled": True,
                "params": {
                    "beta": 1.5,
                    "cov_coef": 0.01,
                    "q_estimation": "identity",
                },
            },
        ],
    }

    path.write_text(
        yaml.safe_dump(
            config,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


def assert_file(path):
    if not path.exists():
        raise AssertionError(
            f"Expected file was not generated: {path}"
        )


def validate_repository_imports():
    sys.path.insert(
        0,
        str(PROJECT_ROOT),
    )

    from src.features import MODEL_CONFIGS, PAPER_REPRESENTATIONS
    from src.runner import METHOD_REGISTRY
    from src.evaluation.bootstrap import (
        paired_bootstrap_ci,
    )

    required_methods = {
        "paddle",
        "oslo",
        "rpaddle",
    }

    missing = (
        required_methods
        - set(METHOD_REGISTRY)
    )

    if missing:
        raise AssertionError(
            f"Missing method registry entries: "
            f"{sorted(missing)}"
        )

    if not MODEL_CONFIGS:
        raise AssertionError(
            "MODEL_CONFIGS is empty."
        )

    if len(PAPER_REPRESENTATIONS) != 16:
        raise AssertionError(
            "The paper backbone registry must contain exactly "
            f"16 representations, got {len(PAPER_REPRESENTATIONS)}."
        )

    if "all_deit_base_cls" in PAPER_REPRESENTATIONS:
        raise AssertionError(
            "DeiT-Base must not be part of the paper representation set."
        )

    # Tiny direct bootstrap unit check.
    result = paired_bootstrap_ci(
        np.array(
            [0.8, 0.7, 0.75, 0.9]
        ),
        np.array(
            [0.7, 0.65, 0.70, 0.82]
        ),
        n_bootstrap=50,
        random_state=0,
    )

    if result is None:
        raise AssertionError(
            "paired_bootstrap_ci returned None."
        )


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Run a self-contained end-to-end "
            "repository smoke test."
        )
    )
    parser.add_argument(
        "--keep",
        action="store_true",
        help=(
            "Keep the generated workspace under "
            ".smoke_test/ instead of deleting it."
        ),
    )
    args = parser.parse_args()

    validate_repository_imports()

    if args.keep:
        workspace = (
            PROJECT_ROOT / ".smoke_test"
        )

        if workspace.exists():
            shutil.rmtree(workspace)

        workspace.mkdir(
            parents=True,
        )
        cleanup = False

    else:
        temp_dir = tempfile.TemporaryDirectory(
            prefix="rpaddle_smoke_"
        )
        workspace = Path(temp_dir.name)
        cleanup = True

    print(
        f"\nSmoke-test workspace: {workspace}"
    )

    try:
        # ----------------------------------------------------
        # Synthetic feature directories. Their names match the
        # production aggregation filename convention.
        # ----------------------------------------------------
        dtd_feature_root = (
            workspace
            / "features"
            / "DTD"
        )
        pets_feature_root = (
            workspace
            / "features"
            / "OxfordPets"
        )

        dtd_dir = (
            dtd_feature_root
            / "test"
        )
        pets_dir = (
            pets_feature_root
            / "test"
        )

        for backbone_index, backbone in enumerate(
            ["synthetic_backbone_a", "synthetic_backbone_b"]
        ):
            make_synthetic_feature_file(
                dtd_dir / f"test_{backbone}.pt",
                seed=100 + backbone_index,
            )

            make_synthetic_feature_file(
                pets_dir / f"test_{backbone}.pt",
                seed=200 + backbone_index,
            )

        experiments_root = (
            workspace / "experiments"
        )
        experiments_root.mkdir()

        config_dir = workspace / "configs"
        config_dir.mkdir()

        # ----------------------------------------------------
        # Run the experiment grid through CLI overrides.
        # This directly tests the YAML-default + CLI-grid design.
        # ----------------------------------------------------
        base_config_path = (
            config_dir / "experiment_defaults.yaml"
        )

        dataset_config_path = (
            config_dir / "datasets.yaml"
        )

        dataset_config = {
            "default_split": "test",
            "datasets": {
                "DTD": {
                    "root": str(
                        workspace / "data" / "DTD"
                    ),
                    "split_type": "imagefolder",
                    "feature_root": str(
                        dtd_feature_root
                    ),
                },
                "OxfordPets": {
                    "root": str(
                        workspace / "data" / "OxfordPets"
                    ),
                    "split_type": "imagefolder",
                    "feature_root": str(
                        pets_feature_root
                    ),
                },
            },
        }

        dataset_config_path.write_text(
            yaml.safe_dump(
                dataset_config,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        base_config = {
            "reproducibility": {
                "seed": 123,
            },
            "device": "auto",
            "experiment": {
                "num_trials": 100,
                "output_root": str(
                    experiments_root
                ),
                "shots": [5],
                "outliers": [0],
            },
            "episode": {
                "N_way": 3,
                "N_eff": 2,
                "N_query_per_class": 2,
            },
            "data": {
                "dataset_config": str(
                    dataset_config_path
                ),
            },
            "methods": [
                {
                    "name": "paddle",
                    "function": "paddle",
                    "enabled": True,
                    "params": {
                        "iterations": 3,
                        "alpha": 10,
                    },
                },
                {
                    "name": "oslo",
                    "function": "oslo",
                    "enabled": True,
                    "params": {
                        "inference_steps": 3,
                        "lambda_s": 1.0,
                        "lambda_z": 1.0,
                        "ema_weight": 1.0,
                        "use_inlier_latent": True,
                        "normalize": True,
                    },
                },
                {
                    "name": "rpaddle",
                    "function": "rpaddle",
                    "enabled": True,
                    "params": {
                        "beta": 1.5,
                        "cov_coef": 0.01,
                        "q_estimation": "identity",
                    },
                },
            ],
        }

        base_config_path.write_text(
            yaml.safe_dump(
                base_config,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        run_command(
            [
                sys.executable,
                PROJECT_ROOT
                / "run_experiments.py",
                "--config",
                base_config_path,
                "--datasets",
                "DTD",
                "OxfordPets",
                "--shots",
                "2",
                "--outliers",
                "0",
                "1",
                "--trials",
                "3",
                "--methods",
                "paddle",
                "oslo",
                "rpaddle",
                "--backbones",
                "test_synthetic_backbone_a",
                "test_synthetic_backbone_b",
                "--feature-split",
                "test",
                "--output-root",
                experiments_root,
            ]
        )

        for n_outlier in [0, 1]:
            experiment_dir = (
                experiments_root
                / (
                    "test_different_methods_"
                    f"N_eff_{n_outlier}outliers_2shots"
                )
            )

            assert_file(
                experiment_dir
                / (
                    "extracted_dtd_features_"
                    "per_trial_results.csv"
                )
            )

            assert_file(
                experiment_dir
                / (
                    "extracted_OxfordPets_features_"
                    "per_trial_results.csv"
                )
            )

            assert_file(
                experiment_dir
                / "resolved_config.yaml"
            )

        # ----------------------------------------------------
        # Aggregation
        # ----------------------------------------------------
        aggregated_dir = (
            workspace / "aggregated"
        )

        aggregation_cfg = {
            "parent_dir": str(
                experiments_root
            ),
            "output_dir": str(
                aggregated_dir
            ),
            "shot_filter": [2],
            "outlier_filter": [0, 1],
            "exclude_backbones": [],
            "fixed_backbone": (
                "test_synthetic_backbone_a"
            ),
        }

        aggregation_cfg_path = (
            config_dir / "aggregation.yaml"
        )

        aggregation_cfg_path.write_text(
            yaml.safe_dump(
                aggregation_cfg,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        run_command(
            [
                sys.executable,
                PROJECT_ROOT
                / "scripts"
                / "aggregate_results.py",
                "--config",
                aggregation_cfg_path,
            ]
        )

        combined_path = (
            aggregated_dir
            / "combined_results_filtered.csv"
        )

        assert_file(combined_path)
        assert_file(
            aggregated_dir
            / "table1_summary_long.csv"
        )
        assert_file(
            aggregated_dir
            / "table2_open_set_long.csv"
        )

        combined = pd.read_csv(
            combined_path
        )

        required_methods = {
            "paddle",
            "oslo",
            "rpaddle",
        }

        found_methods = set(
            combined["method"]
            .dropna()
            .astype(str)
            .unique()
        )

        if not required_methods.issubset(
            found_methods
        ):
            raise AssertionError(
                "Aggregated output is missing "
                f"methods: "
                f"{sorted(required_methods - found_methods)}"
            )

        # ----------------------------------------------------
        # Paired bootstrap
        # ----------------------------------------------------
        paired_dir = (
            workspace / "paired_bootstrap"
        )

        paired_cfg = {
            "csv_path": str(
                combined_path
            ),
            "output_dir": str(
                paired_dir
            ),
            "reference_method": "rpaddle",
            "compare_with": [
                "paddle",
                "oslo",
            ],
            "metrics": [
                "accuracy",
                "auroc",
                "aupr",
            ],
            "mode": (
                "after_outlier_average"
            ),
            "accuracy_outlier_levels": [
                0,
                1,
            ],
            "detection_outlier_levels": [
                1,
            ],
            "n_bootstrap": 100,
            "confidence_level": 0.95,
            "random_state": 42,
            "exclude_dinov3": False,
        }

        paired_cfg_path = (
            config_dir
            / "paired_analysis.yaml"
        )

        paired_cfg_path.write_text(
            yaml.safe_dump(
                paired_cfg,
                sort_keys=False,
            ),
            encoding="utf-8",
        )

        run_command(
            [
                sys.executable,
                PROJECT_ROOT
                / "scripts"
                / "paired_analysis.py",
                "--config",
                paired_cfg_path,
            ]
        )

        assert_file(
            paired_dir
            / (
                "paired_bootstrap_after_"
                "outlier_average_per_backbone.csv"
            )
        )

        assert_file(
            paired_dir
            / (
                "paired_bootstrap_after_"
                "outlier_average_summary.csv"
            )
        )

        manifest = {
            "status": "PASS",
            "workspace": str(
                workspace
            ),
            "methods": sorted(
                required_methods
            ),
            "n_rows_aggregated": int(
                len(combined)
            ),
        }

        manifest_path = (
            workspace
            / "smoke_test_manifest.json"
        )

        manifest_path.write_text(
            json.dumps(
                manifest,
                indent=2,
            ),
            encoding="utf-8",
        )

        print("\n" + "=" * 72)
        print("FULL PIPELINE SMOKE TEST: PASS")
        print("=" * 72)
        print(
            f"Aggregated rows: "
            f"{len(combined)}"
        )
        print(
            f"Manifest: {manifest_path}"
        )

        if args.keep:
            print(
                "Workspace kept for inspection."
            )

    finally:
        if cleanup:
            temp_dir.cleanup()


if __name__ == "__main__":
    main()
