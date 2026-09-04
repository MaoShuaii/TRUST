from __future__ import annotations

import argparse
import contextlib
import io
import copy
import random
import re
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

from src.data.io import load_feature_file
from src.runner import run_methods
from src.evaluation.result_io import (
    save_original_style_outputs,
)
from src.features.models import (
    PAPER_REPRESENTATIONS,
    is_paper_representation_stem,
)



class TrialProgressStream(io.TextIOBase):
    """
    Convert run_methods()' original `Trial x/y` messages into one
    tqdm progress bar while suppressing per-method text output.

    run_methods() is still called exactly once, so episode sampling,
    method order, and RNG progression are unchanged.
    """

    _TRIAL_PATTERN = re.compile(
        r"Trial\s+(\d+)\s*/\s*(\d+)"
    )

    def __init__(self, progress_bar):
        super().__init__()
        self.progress_bar = progress_bar
        self._buffer = ""
        self._last_started_trial = 0

    def writable(self):
        return True

    def write(self, message):
        if not message:
            return 0

        self._buffer += str(message)

        while "\n" in self._buffer:
            line, self._buffer = (
                self._buffer.split("\n", 1)
            )
            self._process_line(line)

        return len(message)

    def flush(self):
        if self._buffer:
            self._process_line(
                self._buffer
            )
            self._buffer = ""

    def _process_line(self, line):
        match = self._TRIAL_PATTERN.search(
            line
        )

        if match is None:
            return

        current_trial = int(
            match.group(1)
        )

        # `Trial x/y` is printed at the START of trial x.
        # Therefore, when trial x starts, x-1 trials are complete.
        completed_trials = max(
            0,
            current_trial - 1,
        )

        delta = (
            completed_trials
            - self.progress_bar.n
        )

        if delta > 0:
            self.progress_bar.update(
                delta
            )

        self._last_started_trial = (
            current_trial
        )

def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    return torch.device(value)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_yaml(path: str | Path) -> dict:
    with open(
        path,
        "r",
        encoding="utf-8",
    ) as file:
        return yaml.safe_load(file)


def resolve_dataset_feature_dirs(
    dataset_cfg: dict,
    feature_split: str,
) -> dict[str, Path]:
    """
    Resolve feature directories from configs/datasets.yaml.

    Preferred layout:
        features/<dataset>/<split>/

    Legacy `output_dir` entries are still accepted for backward
    compatibility.
    """
    configured = dataset_cfg.get(
        "datasets",
        {},
    )

    if not configured:
        raise KeyError(
            "No datasets are defined in the dataset configuration."
        )

    resolved = {}

    for dataset_name, entry in configured.items():
        feature_root = (
            entry.get("feature_root")
            or entry.get("output_dir")
        )

        if feature_root is None:
            raise KeyError(
                f"Dataset {dataset_name!r} has no feature_root."
            )

        feature_root = Path(
            feature_root
        )

        # New layout: features/<dataset>/<split>.
        split_dir = (
            feature_root
            if feature_split == "all"
            else feature_root / feature_split
        )

        # Backward compatibility:
        # if the split-specific directory does not exist but the
        # legacy root itself contains .pt files, use the root.
        if (
            feature_split != "all"
            and not split_dir.exists()
            and feature_root.exists()
            and any(feature_root.glob("*.pt"))
        ):
            split_dir = feature_root

        resolved[
            str(dataset_name)
        ] = split_dir

    return resolved



def dataset_result_prefix(
    dataset_name: str,
) -> str:
    """
    Preserve the per-dataset filenames expected by the original
    aggregation code, independently of the new feature directory layout.
    """
    normalized = (
        dataset_name
        .lower()
        .replace("_", "")
        .replace("-", "")
    )

    if normalized == "dtd":
        return "extracted_dtd_features"

    if normalized in {
        "oxfordpets",
        "oxfordiiitpet",
        "oxfordiiitpets",
    }:
        return "extracted_OxfordPets_features"

    return (
        "extracted_"
        f"{dataset_name}"
        "_features"
    )


def iter_feature_files(
    folder: str | Path,
    selected_backbones: set[str] | None = None,
    paper_only: bool = False,
    feature_split: str | None = "test",
) -> list[Path]:
    folder = Path(folder)

    if not folder.exists():
        raise FileNotFoundError(
            f"Feature folder not found: {folder}"
        )

    files = sorted(folder.glob("*.pt"))

    if feature_split not in {None, "all"}:
        prefix = f"{feature_split}_"
        files = [
            path
            for path in files
            if path.stem.startswith(prefix)
        ]

    if paper_only:
        files = [
            path
            for path in files
            if is_paper_representation_stem(
                path.stem
            )
        ]

    if selected_backbones is not None:
        files = [
            path
            for path in files
            if path.stem in selected_backbones
        ]

    if not files:
        raise FileNotFoundError(
            f"No matching .pt feature files found under {folder}. "
            f"feature_split={feature_split!r}, "
            f"paper_only={paper_only}, "
            f"selected_backbones={selected_backbones}"
        )

    return files



def _safe_std(values: torch.Tensor) -> np.ndarray:
    if values.shape[0] <= 1:
        return np.zeros(
            values.shape[1],
            dtype=float,
        )

    return (
        values.std(
            dim=0,
            unbiased=True,
        )
        .cpu()
        .numpy()
    )


def select_datasets(
    configured: dict[str, Path],
    requested: list[str] | None,
) -> dict[str, Path]:
    if requested is None:
        return configured

    missing = [
        name
        for name in requested
        if name not in configured
    ]

    if missing:
        raise ValueError(
            f"Unknown dataset(s): {missing}. "
            f"Configured datasets: {sorted(configured)}"
        )

    return {
        name: configured[name]
        for name in requested
    }


def select_methods(
    configured_methods: list[dict],
    requested: list[str] | None,
) -> list[dict]:
    by_name = {
        method["name"]: method
        for method in configured_methods
    }

    if requested is None:
        selected = [
            copy.deepcopy(method)
            for method in configured_methods
            if method.get("enabled", True)
        ]
    else:
        missing = [
            name
            for name in requested
            if name not in by_name
        ]

        if missing:
            raise ValueError(
                f"Unknown method(s): {missing}. "
                f"Configured methods: {sorted(by_name)}"
            )

        selected = [
            copy.deepcopy(by_name[name])
            for name in requested
        ]

        for method in selected:
            method["enabled"] = True

    if not selected:
        raise ValueError(
            "No methods selected."
        )

    return selected



def get_requested_method_names(
    method_configs: list[dict],
) -> list[str]:
    return [
        str(method["name"])
        for method in method_configs
    ]


def get_backbone_method_completion(
    existing_per_trial_df: pd.DataFrame,
    backbone: str,
    requested_methods: list[str],
    trials: int,
    seed: int,
) -> tuple[list[str], list[str]]:
    """
    Check completion at backbone x method level.

    A requested method is complete when the existing per-trial file
    contains every trial index 0..trials-1 for that backbone/method.

    If a `seed` column exists, rows from a different seed are not
    considered complete. Legacy result files without a seed column
    remain supported.

    Returns
    -------
    complete_methods, incomplete_methods
    """
    if (
        existing_per_trial_df.empty
        or "backbone"
        not in existing_per_trial_df.columns
        or "method"
        not in existing_per_trial_df.columns
        or "trial"
        not in existing_per_trial_df.columns
    ):
        return [], list(requested_methods)

    backbone_rows = existing_per_trial_df[
        existing_per_trial_df[
            "backbone"
        ].astype(str).eq(str(backbone))
    ].copy()

    if backbone_rows.empty:
        return [], list(requested_methods)

    if "seed" in backbone_rows.columns:
        seed_values = pd.to_numeric(
            backbone_rows["seed"],
            errors="coerce",
        )

        # Keep legacy NaN seed rows, but reject explicitly different
        # seeds from being treated as a completed current run.
        backbone_rows = backbone_rows[
            seed_values.isna()
            | seed_values.eq(int(seed))
        ].copy()

    expected_trials = set(
        range(int(trials))
    )

    complete = []
    incomplete = []

    for method_name in requested_methods:
        method_rows = backbone_rows[
            backbone_rows[
                "method"
            ].astype(str).eq(
                str(method_name)
            )
        ]

        trial_values = pd.to_numeric(
            method_rows["trial"],
            errors="coerce",
        ).dropna()

        available_trials = set(
            trial_values.astype(int).tolist()
        )

        if expected_trials.issubset(
            available_trials
        ):
            complete.append(
                method_name
            )
        else:
            incomplete.append(
                method_name
            )

    return complete, incomplete


def print_resume_status(
    backbone: str,
    complete_methods: list[str],
    incomplete_methods: list[str],
) -> None:
    if not complete_methods:
        print(
            f"[Run] {backbone}: no complete requested methods found."
        )
        return

    if not incomplete_methods:
        print(
            f"[Skip] {backbone}: all requested methods are complete."
        )
        return

    print(
        f"[Resume] {backbone}: partial results detected."
    )
    print(
        "  Complete        : "
        + ", ".join(complete_methods)
    )
    print(
        "  Missing/partial : "
        + ", ".join(incomplete_methods)
    )
    print(
        "  Action          : rerun all requested methods "
        "for this backbone to preserve common-episode pairing."
    )


def merge_per_trial_by_method(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    rerun_backbone_methods: dict[str, set[str]],
) -> pd.DataFrame:
    """
    Merge incremental results at backbone x method granularity.

    Only rows for methods actually rerun are replaced. Historical
    results for other methods on the same backbone are preserved.
    """
    if old_df.empty:
        combined = new_df.copy()
    elif new_df.empty:
        combined = old_df.copy()
    else:
        keep_mask = pd.Series(True, index=old_df.index)

        for backbone, methods in rerun_backbone_methods.items():
            if not methods:
                continue

            replace_mask = (
                old_df["backbone"].astype(str).eq(str(backbone))
                & old_df["method"].astype(str).isin(
                    {str(method) for method in methods}
                )
            )
            keep_mask &= ~replace_mask

        combined = pd.concat(
            [old_df.loc[keep_mask].copy(), new_df],
            ignore_index=True,
        )

    keys = [
        key
        for key in [
            "folder",
            "backbone",
            "trial",
            "method",
        ]
        if key in combined.columns
    ]

    if len(keys) == 4 and not combined.empty:
        combined = (
            combined
            .drop_duplicates(
                subset=keys,
                keep="last",
            )
            .reset_index(drop=True)
        )

    return combined


def ordered_method_union(
    existing_df: pd.DataFrame,
    requested_method_names: list[str],
) -> list[str]:
    """Preserve historical method columns and append new requested ones."""
    methods = []

    if (
        not existing_df.empty
        and "method" in existing_df.columns
    ):
        for method in existing_df["method"].astype(str).tolist():
            if method not in methods:
                methods.append(method)

    for method in requested_method_names:
        if method not in methods:
            methods.append(method)

    return methods


def build_numeric_summary_from_per_trial(
    per_trial_df: pd.DataFrame,
) -> pd.DataFrame:
    if per_trial_df.empty:
        return pd.DataFrame()

    group_cols = [
        column
        for column in [
            "folder",
            "dataset",
            "backbone",
            "method",
            "K_shot",
            "N_outliers",
            "seed",
        ]
        if column in per_trial_df.columns
    ]

    return (
        per_trial_df
        .groupby(
            group_cols,
            dropna=False,
        )
        .agg(
            accuracy_mean=("accuracy", "mean"),
            accuracy_std=("accuracy", "std"),
            auroc_mean=("auroc", "mean"),
            auroc_std=("auroc", "std"),
            aupr_mean=("aupr", "mean"),
            aupr_std=("aupr", "std"),
            runtime_mean=("runtime", "mean"),
            runtime_std=("runtime", "std"),
        )
        .reset_index()
    )


def experiment_folder_name(
    n_outliers: int,
    k_shot: int,
) -> str:
    # Keep compatibility with the existing aggregation parser.
    return (
        "test_different_methods_"
        f"N_eff_{n_outliers}outliers_{k_shot}shots"
    )


def run_single_setting(
    *,
    datasets: dict[str, Path],
    method_configs: list[dict],
    backbones: set[str] | None,
    paper_only: bool,
    feature_split: str | None,
    trials: int,
    base_episode_cfg: dict,
    k_shot: int,
    n_outliers: int,
    device: torch.device,
    seed: int,
    output_dir: Path,
    verbose: bool = False,
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    episode_cfg = copy.deepcopy(
        base_episode_cfg
    )
    episode_cfg["K_shot"] = int(k_shot)
    episode_cfg["N_outliers_per_class"] = int(
        n_outliers
    )

    resolved_run_config = {
        "reproducibility": {
            "seed": int(seed),
        },
        "episode": episode_cfg,
        "experiment_condition": {
            "K_shot": int(k_shot),
            "N_outliers": int(n_outliers),
            "num_trials": int(trials),
            "feature_split": feature_split,
        },
        "datasets": {
            name: str(path)
            for name, path in datasets.items()
        },
        "methods": [
            {
                "name": method["name"],
                "function": method.get("function"),
                "params": method.get("params", {}),
            }
            for method in method_configs
        ],
        "backbones": (
            "paper"
            if paper_only
            else (
                sorted(backbones)
                if backbones is not None
                else "all"
            )
        ),
        "device": str(device),
    }

    with open(
        output_dir / "resolved_config.yaml",
        "w",
        encoding="utf-8",
    ) as file:
        yaml.safe_dump(
            resolved_run_config,
            file,
            sort_keys=False,
            allow_unicode=True,
        )

    # Reset the RNG for each experimental condition.
    # Within that condition, all methods share each sampled episode.
    set_seed(seed)

    all_summary_rows = []
    all_per_trial_rows = []
    merged_dataset_trial_frames = []

    print("\n" + "=" * 80)
    print(
        f"SETTING | {k_shot}-shot | "
        f"N_outliers={n_outliers} | "
        f"trials={trials}"
    )
    print(f"Output: {output_dir}")
    print(
        "Progress mode: "
        + (
            "verbose trial/method text"
            if verbose
            else "tqdm trial progress bar"
        )
    )
    print("=" * 80)

    for dataset_name, folder_path in datasets.items():
        print(
            f"\nDataset: {dataset_name} | "
            f"feature folder: {folder_path}"
        )

        dataset_summary_rows = []
        dataset_per_trial_rows = []

        dataset_prefix = dataset_result_prefix(
            dataset_name
        )
        existing_trial_path = (
            output_dir
            / f"{dataset_prefix}_per_trial_results.csv"
        )

        if existing_trial_path.exists():
            try:
                existing_per_trial_df = pd.read_csv(
                    existing_trial_path
                )
            except Exception:
                existing_per_trial_df = pd.DataFrame()
        else:
            existing_per_trial_df = pd.DataFrame()

        requested_method_names = (
            get_requested_method_names(
                method_configs
            )
        )

        rerun_backbone_methods: dict[str, set[str]] = {}

        for pt_path in iter_feature_files(
            folder_path,
            selected_backbones=backbones,
            paper_only=paper_only,
            feature_split=feature_split,
        ):
            backbone = pt_path.stem

            complete_methods, incomplete_methods = (
                get_backbone_method_completion(
                    existing_per_trial_df=(
                        existing_per_trial_df
                    ),
                    backbone=backbone,
                    requested_methods=(
                        requested_method_names
                    ),
                    trials=trials,
                    seed=seed,
                )
            )

            if not incomplete_methods:
                print_resume_status(
                    backbone=backbone,
                    complete_methods=(
                        complete_methods
                    ),
                    incomplete_methods=[],
                )
                continue

            print("-" * 80)
            print(f"Backbone: {backbone}")

            print_resume_status(
                backbone=backbone,
                complete_methods=(
                    complete_methods
                ),
                incomplete_methods=(
                    incomplete_methods
                ),
            )

            # If a backbone is only partially complete, rerun ALL
            # currently requested methods. During merge, only those
            # requested methods are replaced; historical unrequested
            # methods on the same backbone are preserved.
            rerun_backbone_methods[
                backbone
            ] = set(
                requested_method_names
            )

            features, labels = load_feature_file(
                pt_path,
                device=device,
            )

            if verbose:
                print(
                    f"Running {len(method_configs)} method(s) "
                    f"for {trials} trial(s)...",
                    flush=True,
                )

                results = run_methods(
                    method_configs=method_configs,
                    features_all=features,
                    labels_all=labels,
                    trials=trials,
                    episode_cfg=episode_cfg,
                    device=device,
                )

            else:
                with tqdm(
                    total=trials,
                    desc=backbone,
                    unit="trial",
                    dynamic_ncols=True,
                    leave=True,
                ) as progress_bar:
                    progress_stream = (
                        TrialProgressStream(
                            progress_bar
                        )
                    )

                    with contextlib.redirect_stdout(
                        progress_stream
                    ):
                        results = run_methods(
                            method_configs=method_configs,
                            features_all=features,
                            labels_all=labels,
                            trials=trials,
                            episode_cfg=episode_cfg,
                            device=device,
                        )

                    progress_stream.flush()

                    if progress_bar.n < trials:
                        progress_bar.update(
                            trials
                            - progress_bar.n
                        )

            print(
                f"Completed: {backbone}",
                flush=True,
            )

            # Low-frequency runtime diagnostic. This is especially
            # useful for spotting unexpected PADDLE/TIM/OSLO timing.
            print("Mean runtime / trial:")
            for method_index, method_cfg in enumerate(
                method_configs
            ):
                mean_runtime = float(
                    results[
                        :,
                        method_index,
                        3,
                    ]
                    .double()
                    .mean()
                    .item()
                )

                print(
                    f"  {method_cfg['name']:<28} "
                    f"{mean_runtime:.6f} s"
                )

            for method_index, method_cfg in enumerate(
                method_configs
            ):
                method_name = method_cfg["name"]
                method_result = results[
                    :, method_index, :
                ]

                method_np = method_result.cpu().numpy()
                mean_vals = np.nanmean(method_np, axis=0)
                if method_np.shape[0] > 1:
                    std_vals = np.nanstd(method_np, axis=0, ddof=1)
                else:
                    std_vals = np.zeros_like(mean_vals)

                summary_row = {
                    "folder": dataset_prefix,
                    "dataset": dataset_name,
                    "backbone": backbone,
                    "method": method_name,
                    "K_shot": int(k_shot),
                    "N_outliers": int(n_outliers),
                    "seed": int(seed),
                    "accuracy_mean": mean_vals[0],
                    "accuracy_std": std_vals[0],
                    "auroc_mean": mean_vals[1],
                    "auroc_std": std_vals[1],
                    "aupr_mean": mean_vals[2],
                    "aupr_std": std_vals[2],
                    "runtime_mean": mean_vals[3],
                    "runtime_std": std_vals[3],
                }

                dataset_summary_rows.append(
                    summary_row
                )
                all_summary_rows.append(
                    summary_row
                )

                for trial in range(
                    results.shape[0]
                ):
                    vals = (
                        results[
                            trial,
                            method_index,
                        ]
                        .cpu()
                        .numpy()
                    )

                    trial_row = {
                        "folder": dataset_prefix,
                        "dataset": dataset_name,
                        "backbone": backbone,
                        "trial": trial,
                        "method": method_name,
                        "K_shot": int(k_shot),
                        "N_outliers": int(n_outliers),
                        "seed": int(seed),
                        "accuracy": vals[0],
                        "auroc": vals[1],
                        "aupr": vals[2],
                        "runtime": vals[3],
                    }

                    dataset_per_trial_rows.append(
                        trial_row
                    )
                    all_per_trial_rows.append(
                        trial_row
                    )

        new_per_trial_df = pd.DataFrame(
            dataset_per_trial_rows
        )

        combined_per_trial_df = merge_per_trial_by_method(
            old_df=existing_per_trial_df,
            new_df=new_per_trial_df,
            rerun_backbone_methods=(
                rerun_backbone_methods
            ),
        )

        # Preserve the original per-trial filename and the original
        # four metric summary CSV/LaTeX outputs.
        summary_methods = ordered_method_union(
            existing_df=combined_per_trial_df,
            requested_method_names=(
                requested_method_names
            ),
        )

        save_original_style_outputs(
            output_dir=output_dir,
            folder_name=dataset_prefix,
            per_trial_df=combined_per_trial_df,
            methods=summary_methods,
        )

        if not combined_per_trial_df.empty:
            merged_frame = combined_per_trial_df.copy()
            if "dataset" not in merged_frame.columns:
                merged_frame["dataset"] = dataset_name
            merged_dataset_trial_frames.append(
                merged_frame
            )

        # Numeric summary must reflect the merged historical + new
        # per-trial results, not only methods executed in this invocation.
        dataset_summary_df = (
            build_numeric_summary_from_per_trial(
                combined_per_trial_df
            )
        )
        summary_path = (
            output_dir
            / f"{dataset_prefix}_summary_results.csv"
        )
        dataset_summary_df.to_csv(
            summary_path,
            index=False,
        )

        print(
            f"Saved merged per-trial and metric summaries for "
            f"{dataset_prefix}"
        )

    if merged_dataset_trial_frames:
        merged_all = pd.concat(
            merged_dataset_trial_frames,
            ignore_index=True,
        )

        merged_all.to_csv(
            output_dir / "per_trial.csv",
            index=False,
        )

        summary_group_cols = [
            column
            for column in [
                "folder",
                "dataset",
                "backbone",
                "method",
                "K_shot",
                "N_outliers",
            ]
            if column in merged_all.columns
        ]

        summary = (
            merged_all
            .groupby(
                summary_group_cols,
                dropna=False,
            )
            .agg(
                accuracy_mean=("accuracy", "mean"),
                accuracy_std=("accuracy", "std"),
                auroc_mean=("auroc", "mean"),
                auroc_std=("auroc", "std"),
                aupr_mean=("aupr", "mean"),
                aupr_std=("aupr", "std"),
                runtime_mean=("runtime", "mean"),
                runtime_std=("runtime", "std"),
            )
            .reset_index()
        )

        summary.to_csv(
            output_dir / "summary.csv",
            index=False,
        )
    else:
        pd.DataFrame().to_csv(
            output_dir / "per_trial.csv",
            index=False,
        )
        pd.DataFrame().to_csv(
            output_dir / "summary.csv",
            index=False,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Run few-shot experiments using YAML defaults with "
            "command-line grid overrides."
        )
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/default.yaml"),
        help="YAML containing stable defaults and method presets.",
    )

    parser.add_argument(
        "--dataset-config",
        type=Path,
        default=None,
        help=(
            "Dataset/feature location config. "
            "Default: data.dataset_config from the experiment YAML."
        ),
    )

    parser.add_argument(
        "--datasets",
        nargs="+",
        default=None,
        help=(
            "Datasets to run, e.g. "
            "--datasets DTD OxfordPets. "
            "Default: all configured datasets."
        ),
    )

    parser.add_argument(
        "--shots",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Shot grid, e.g. --shots 5 10 15. "
            "Default: experiment.shots from YAML."
        ),
    )

    parser.add_argument(
        "--outliers",
        nargs="+",
        type=int,
        default=None,
        help=(
            "Outlier grid, e.g. --outliers 0 5 10 15. "
            "Default: experiment.outliers from YAML."
        ),
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=None,
        help="Number of common episodes per condition.",
    )

    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help=(
            "Method preset names. "
            "When omitted, YAML entries with enabled=true are used."
        ),
    )

    parser.add_argument(
        "--backbones",
        nargs="+",
        default=None,
        help=(
            "Feature-file stems to run, or use the special preset "
            "`paper` for the canonical 16 representations and `all` "
            "for every .pt file. When omitted, all files are used."
        ),
    )

    parser.add_argument(
        "--feature-split",
        choices=["train", "val", "test", "all"],
        default=None,
        help=(
            "Feature split to run. Default: datasets.yaml default_split. "
            "Use all to allow every split."
        ),
    )

    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device, e.g. cuda, cuda:0, cpu, auto.",
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override random seed.",
    )

    parser.add_argument(
        "--n-way",
        type=int,
        default=None,
        help="Override episode N_way.",
    )

    parser.add_argument(
        "--n-eff",
        type=int,
        default=None,
        help="Override episode N_eff.",
    )

    parser.add_argument(
        "--n-query",
        type=int,
        default=None,
        help="Override inlier queries per class.",
    )

    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help=(
            "Root directory for the shot/outlier experiment grid."
        ),
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help=(
            "Show the original per-trial / per-method text output. "
            "Default: compact tqdm progress bar."
        ),
    )

    parser.add_argument(
        "--list-methods",
        action="store_true",
        help="Print configured method preset names and exit.",
    )

    parser.add_argument(
        "--list-datasets",
        action="store_true",
        help="Print configured datasets and exit.",
    )

    parser.add_argument(
        "--list-backbones",
        action="store_true",
        help=(
            "List the canonical 16 paper representations and "
            "the feature files currently available per dataset."
        ),
    )

    return parser.parse_args()


def main() -> None:
    args = parse_args()

    with open(
        args.config,
        "r",
        encoding="utf-8",
    ) as f:
        cfg = yaml.safe_load(f)

    dataset_config_path = Path(
        args.dataset_config
        if args.dataset_config is not None
        else cfg.get(
            "data",
            {},
        ).get(
            "dataset_config",
            "configs/datasets.yaml",
        )
    )

    dataset_cfg = load_yaml(
        dataset_config_path
    )

    feature_split = (
        args.feature_split
        if args.feature_split is not None
        else dataset_cfg.get(
            "default_split",
            "test",
        )
    )

    configured_datasets = (
        resolve_dataset_feature_dirs(
            dataset_cfg=dataset_cfg,
            feature_split=feature_split,
        )
    )

    if args.list_methods:
        for method in cfg["methods"]:
            status = (
                "enabled"
                if method.get("enabled", True)
                else "disabled"
            )
            print(
                f"{method['name']:<45} "
                f"[{status}]"
            )
        return

    if args.list_datasets:
        for name, path in configured_datasets.items():
            print(f"{name:<20} {path}")
        return

    if args.list_backbones:
        print("Canonical paper representations (16):")
        for name in PAPER_REPRESENTATIONS:
            print(f"  {name}")

        print("\nAvailable feature files:")
        for dataset_name, folder in configured_datasets.items():
            print(f"\n{dataset_name}: {folder}")
            if not folder.exists():
                print("  [directory does not exist]")
                continue
            files = sorted(folder.glob("*.pt"))
            if not files:
                print("  [no .pt files found]")
                continue
            for path in files:
                marker = (
                    "paper"
                    if is_paper_representation_stem(
                        path.stem
                    )
                    else "extra"
                )
                print(f"  {path.stem:<40} [{marker}]")
        return

    datasets = select_datasets(
        configured_datasets,
        args.datasets,
    )

    method_configs = select_methods(
        cfg["methods"],
        args.methods,
    )

    experiment_cfg = cfg.get(
        "experiment",
        {},
    )

    shots = (
        args.shots
        if args.shots is not None
        else experiment_cfg.get(
            "shots",
            [5, 10, 15],
        )
    )

    outliers = (
        args.outliers
        if args.outliers is not None
        else experiment_cfg.get(
            "outliers",
            [0, 5, 10, 15],
        )
    )

    trials = int(
        args.trials
        if args.trials is not None
        else experiment_cfg.get(
            "num_trials",
            100,
        )
    )

    configured_seed = (
        cfg.get(
            "reproducibility",
            {},
        ).get(
            "seed",
            cfg.get("seed", 0),
        )
    )

    seed = int(
        args.seed
        if args.seed is not None
        else configured_seed
    )

    device = resolve_device(
        args.device
        if args.device is not None
        else cfg.get(
            "device",
            "auto",
        )
    )

    output_root = Path(
        args.output_root
        if args.output_root is not None
        else experiment_cfg.get(
            "output_root",
            "./supplementary_results",
        )
    )

    episode_cfg = copy.deepcopy(
        cfg["episode"]
    )

    if args.n_way is not None:
        episode_cfg["N_way"] = args.n_way

    if args.n_eff is not None:
        episode_cfg["N_eff"] = args.n_eff

    if args.n_query is not None:
        episode_cfg[
            "N_query_per_class"
        ] = args.n_query

    paper_only = False

    if args.backbones is None:
        selected_backbones = None
    elif len(args.backbones) == 1 and args.backbones[0] == "paper":
        selected_backbones = None
        paper_only = True
    elif len(args.backbones) == 1 and args.backbones[0] == "all":
        selected_backbones = None
    else:
        selected_backbones = set(args.backbones)


    print("Configuration")
    print("-------------")
    print(f"Dataset config: {dataset_config_path}")
    print(f"Datasets : {list(datasets)}")
    print(f"Shots    : {list(shots)}")
    print(f"Outliers : {list(outliers)}")
    print(f"Trials   : {trials}")
    print(
        "Methods  : "
        f"{[m['name'] for m in method_configs]}"
    )
    print(
        "Backbones: "
        + (
            "all"
            if selected_backbones is None
            else str(sorted(selected_backbones))
        )
    )
    print(f"Feature split: {feature_split}")
    print(f"Device   : {device}")
    print(f"Seed     : {seed}")
    print(f"Output   : {output_root}")
    print(
        "Progress : "
        + (
            "verbose trial/method text"
            if args.verbose
            else "tqdm trial progress bar"
        ),
        flush=True,
    )

    print("Method parameters:")
    for method in method_configs:
        params = method.get(
            "params",
            {},
        )
        print(
            f"  {method['name']:<28} "
            f"{params}"
        )

    output_root.mkdir(
        parents=True,
        exist_ok=True,
    )

    for k_shot in shots:
        for n_outliers in outliers:
            output_dir = (
                output_root
                / experiment_folder_name(
                    n_outliers=n_outliers,
                    k_shot=k_shot,
                )
            )

            run_single_setting(
                datasets=datasets,
                method_configs=method_configs,
                backbones=selected_backbones,
                paper_only=paper_only,
                feature_split=feature_split,
                trials=trials,
                base_episode_cfg=episode_cfg,
                k_shot=int(k_shot),
                n_outliers=int(n_outliers),
                device=device,
                seed=seed,
                output_dir=output_dir,
                verbose=args.verbose,
            )

    print("\nAll requested experiment settings completed.")


if __name__ == "__main__":
    main()
