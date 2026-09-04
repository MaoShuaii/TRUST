from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd


EXPECTED_FILES = {
    "DTD": "extracted_dtd_features_per_trial_results.csv",
    "OxfordPets": "extracted_OxfordPets_features_per_trial_results.csv",
}

REQUIRED_COLUMNS = {
    "folder",
    "backbone",
    "trial",
    "method",
    "accuracy",
    "auroc",
    "aupr",
}

METRICS = ["accuracy", "auroc", "aupr"]

# Only include these shot settings.
SHOT_FILTER: set[int] | None = {5, 10, 15}

# Outlier settings to include.
OUTLIER_FILTER: set[int] | None = {0, 5, 10, 15}


# ============================================================
# Paper-table configuration
# ============================================================

# Raw method names expected in the result CSVs.
#
# If your CSV uses a different raw name, change only the value
# on the right-hand side.
METHOD_NAME_MAP = {
    "TIM": "tim",
    "alpha-TIM": "alpha_tim",
    "ICI": "ici",
    "PADDLE": "paddle",
    "OSLO": "oslo",
    "RPADDLE_theta1": "rpaddle_fixed_scale",
    "RPADDLE_beta_theta1": "rpaddle_beta_fixed_scale",
    "RPADDLE": "rpaddle",
    "RPADDLE_beta": "rpaddle_beta",
    "BDCSPN": "bdcspn",
    "RPADDLE_identity": "rpaddle_identity",
    "RPADDLE_DIAGONAL": "rpaddle_diagonal",
    "RPADDLE_TRACE_CLASS": "rpaddle_trace_class",
    "RPADDLE_TRACE_GLOBAL": "rpaddle_trace_global",
}

TABLE1_METHODS = [
    "TIM",
    "alpha-TIM",
    "ICI",
    "PADDLE",
    "OSLO",
    "RPADDLE",
    "RPADDLE_beta",
    "BDCSPN",
    "RPADDLE_identity",
    "RPADDLE_DIAGONAL",
    "RPADDLE_TRACE_CLASS",
    "RPADDLE_TRACE_GLOBAL",
]

TABLE2_METHODS = [
    "PADDLE",
    "OSLO",
    "RPADDLE_theta1",
    "RPADDLE",
    "RPADDLE_beta",
    "RPADDLE_beta_theta1",
]

PAIRED_BASELINES = [
    "TIM",
    "PADDLE",
    "OSLO",
]


def parse_experiment_folder(folder_name: str) -> tuple[int, int]:
    """
    Parse experiment parameters from the folder name.

    Expected examples:
        test_dfiferent_methods_N_eff_0outliers_10shots
        test_dfiferent_methods_N_eff_15outliers_15shots

    Returns
    -------
    n_outliers, k_shot
    """
    match = re.search(
        r"(?i)(\d+)outliers[_\- ]*(\d+)shots",
        folder_name,
    )

    if match is None:
        raise ValueError(
            f"Cannot parse experiment parameters from folder: "
            f"{folder_name}\n"
            "Expected a name such as "
            "'test_dfiferent_methods_N_eff_10outliers_15shots'."
        )

    return int(match.group(1)), int(match.group(2))


def load_results(
    parent_dir: str | Path,
) -> pd.DataFrame:
    """
    Load all experiment folders under parent_dir.

    Filtering by shot and outlier setting is applied before CSV
    files are read.
    """
    parent_dir = Path(parent_dir)

    if not parent_dir.exists():
        raise FileNotFoundError(
            f"Directory does not exist: {parent_dir}"
        )

    frames: list[pd.DataFrame] = []

    experiment_folders = sorted(
        folder
        for folder in parent_dir.iterdir()
        if folder.is_dir()
        and re.search(
            r"(?i)\d+outliers[_\- ]*\d+shots",
            folder.name,
        )
    )

    if not experiment_folders:
        raise FileNotFoundError(
            f"No experiment folders found under {parent_dir}."
        )

    for experiment_folder in experiment_folders:

        n_outliers, k_shot = parse_experiment_folder(
            experiment_folder.name
        )

        if (
            SHOT_FILTER is not None
            and k_shot not in SHOT_FILTER
        ):
            print(
                f"[Skip] {experiment_folder.name}: "
                f"K_shot={k_shot} is not in {sorted(SHOT_FILTER)}"
            )
            continue

        if (
            OUTLIER_FILTER is not None
            and n_outliers not in OUTLIER_FILTER
        ):
            print(
                f"[Skip] {experiment_folder.name}: "
                f"N_outliers={n_outliers} is not in "
                f"{sorted(OUTLIER_FILTER)}"
            )
            continue

        for dataset, filename in EXPECTED_FILES.items():

            csv_path = experiment_folder / filename

            if not csv_path.exists():
                print(
                    f"[Warning] Missing {filename} in "
                    f"{experiment_folder.name}; skipped."
                )
                continue

            df = pd.read_csv(csv_path)

            missing = REQUIRED_COLUMNS.difference(df.columns)

            if missing:
                raise ValueError(
                    f"{csv_path} is missing required columns: "
                    f"{sorted(missing)}"
                )

            current = df[
                [
                    "folder",
                    "backbone",
                    "trial",
                    "method",
                    "accuracy",
                    "auroc",
                    "aupr",
                ]
            ].copy()

            current["dataset"] = dataset
            current["N_outliers"] = n_outliers
            current["K_shot"] = k_shot
            current["experiment_folder"] = experiment_folder.name
            current["source_file"] = str(csv_path)

            current["trial"] = pd.to_numeric(
                current["trial"],
                errors="raise",
            ).astype(int)

            for metric in METRICS:
                current[metric] = pd.to_numeric(
                    current[metric],
                    errors="coerce",
                )

            current["backbone"] = current["backbone"].astype(str)
            current["method"] = current["method"].astype(str)

            frames.append(current)

    if not frames:
        raise FileNotFoundError(
            "No valid per-trial CSV files were loaded."
        )

    combined = pd.concat(
        frames,
        ignore_index=True,
    )

    key_columns = [
        "dataset",
        "N_outliers",
        "K_shot",
        "backbone",
        "trial",
        "method",
    ]

    duplicated = combined.duplicated(
        key_columns,
        keep=False,
    )

    if duplicated.any():
        print(
            f"[Warning] {int(duplicated.sum())} rows belong to "
            "duplicated experiment keys."
        )

    return combined


# ============================================================
# Backbone exclusion
# ============================================================

def exclude_backbones_from_statistics(
    combined: pd.DataFrame,
    exclude_backbones: list[str] | set[str] | tuple[str, ...] | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Remove selected backbones from all statistical aggregation.

    The raw combined_results.csv can still be saved separately before
    this function is applied.

    Returns
    -------
    filtered : pd.DataFrame
        Data used for all paper statistics.

    exclusion_summary : pd.DataFrame
        One row per dataset with:
            total_backbones_detected
            excluded_backbones_detected
            excluded_backbone_names
            remaining_backbones
    """
    exclude_set = {
        str(x)
        for x in (exclude_backbones or [])
    }

    summary_rows = []

    for dataset, dataset_df in combined.groupby("dataset"):

        all_backbones = set(
            dataset_df["backbone"].dropna().astype(str).unique()
        )

        detected_excluded = sorted(
            all_backbones.intersection(exclude_set)
        )

        remaining = sorted(
            all_backbones.difference(exclude_set)
        )

        summary_rows.append(
            {
                "dataset": dataset,
                "total_backbones_detected": len(all_backbones),
                "excluded_backbones_detected": len(detected_excluded),
                "excluded_backbone_names": "; ".join(detected_excluded),
                "remaining_backbones": len(remaining),
            }
        )

    filtered = combined[
        ~combined["backbone"].astype(str).isin(exclude_set)
    ].copy()

    return filtered, pd.DataFrame(summary_rows)


# ============================================================
# Helpers
# ============================================================

def _raw_method(display_name: str) -> str:
    if display_name not in METHOD_NAME_MAP:
        raise KeyError(
            f"Unknown display method name: {display_name}"
        )
    return METHOD_NAME_MAP[display_name]


def _add_display_method(
    df: pd.DataFrame,
) -> pd.DataFrame:
    reverse_map = {
        raw_name: display_name
        for display_name, raw_name in METHOD_NAME_MAP.items()
    }

    out = df.copy()
    out["method_display"] = out["method"].map(reverse_map)

    return out


def _warn_missing_methods(
    combined: pd.DataFrame,
    requested_display_methods: list[str],
    table_name: str,
) -> None:
    existing = set(
        combined["method"].dropna().astype(str).unique()
    )

    for display_name in requested_display_methods:
        raw_name = _raw_method(display_name)
        if raw_name not in existing:
            print(
                f"[Warning] {table_name}: method "
                f"{display_name!r} (raw name={raw_name!r}) "
                "was not found."
            )


# ============================================================
# Table 1(a)
# ============================================================

def build_table1_per_backbone(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """
    Intermediate values used for Table 1(a).

    For each:
        dataset x method x shot x backbone

    average Accuracy over:
        N_out in {0,5,10,15}
        trials

    This is the correct level for the later across-backbone mean/std.
    """
    raw_methods = [
        _raw_method(name)
        for name in TABLE1_METHODS
    ]

    df = combined[
        combined["method"].isin(raw_methods)
    ].copy()

    per_backbone = (
        df.groupby(
            [
                "dataset",
                "K_shot",
                "method",
                "backbone",
            ],
            dropna=False,
            as_index=False,
        )["accuracy"]
        .mean()
        .rename(
            columns={
                "accuracy": "backbone_accuracy",
            }
        )
    )

    per_backbone = _add_display_method(per_backbone)

    return per_backbone.sort_values(
        [
            "dataset",
            "K_shot",
            "method_display",
            "backbone",
        ]
    ).reset_index(drop=True)


def build_table1_summary(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """
    Table 1(a): Overall Classification Performance.

    Procedure:
        1. dataset x method x shot x backbone:
           average over N_out and 100 trials.

        2. dataset x method x shot:
           mean/std across retained backbones.

    The reported std is therefore explicitly across feature
    representations.
    """
    per_backbone = build_table1_per_backbone(combined)

    summary = (
        per_backbone.groupby(
            [
                "dataset",
                "K_shot",
                "method",
                "method_display",
            ],
            dropna=False,
        )["backbone_accuracy"]
        .agg(
            mean_accuracy="mean",
            std_accuracy="std",
            n_backbones="count",
        )
        .reset_index()
    )

    summary["mean_std"] = summary.apply(
        lambda row: (
            f"{row['mean_accuracy']:.4f} "
            f"± {row['std_accuracy']:.4f}"
        ),
        axis=1,
    )

    return summary.sort_values(
        [
            "dataset",
            "K_shot",
            "method_display",
        ]
    ).reset_index(drop=True)


def build_table1_wide(
    table1_long: pd.DataFrame,
) -> pd.DataFrame:
    """
    Wide paper-friendly Table 1(a).

    Rows:
        dataset x method

    Columns:
        5-shot, 10-shot, 15-shot

    Values:
        Mean Accuracy ± Std across backbones
    """
    wide = table1_long.pivot_table(
        index=[
            "dataset",
            "method_display",
        ],
        columns="K_shot",
        values="mean_std",
        aggfunc="first",
    )

    wide = wide.rename(
        columns={
            5: "5-shot",
            10: "10-shot",
            15: "15-shot",
        }
    )

    return wide.reset_index().rename(
        columns={
            "method_display": "method",
        }
    )


# ============================================================
# Table 1(b)
# ============================================================

def build_table1_fixed_backbone(
    combined: pd.DataFrame,
    fixed_backbone: str | None,
) -> pd.DataFrame:
    """
    Table 1(b): fixed-backbone results.

    For the selected backbone, report Accuracy for each:
        dataset x method x shot

    averaged over:
        N_out
        trials

    No across-backbone standard deviation is computed because only
    one feature representation is retained.
    """
    if fixed_backbone is None:
        return pd.DataFrame(
            columns=[
                "dataset",
                "backbone",
                "method",
                "K_shot",
                "accuracy",
                "n_trials_rows",
                "n_outlier_levels",
            ]
        )

    raw_methods = [
        _raw_method(name)
        for name in TABLE1_METHODS
    ]

    df = combined[
        combined["backbone"].astype(str).eq(str(fixed_backbone))
        & combined["method"].isin(raw_methods)
    ].copy()

    if df.empty:
        print(
            f"[Warning] Table 1(b): fixed backbone "
            f"{fixed_backbone!r} was not found after filtering."
        )
        return pd.DataFrame(
            columns=[
                "dataset",
                "backbone",
                "method",
                "K_shot",
                "accuracy",
                "n_trials_rows",
                "n_outlier_levels",
            ]
        )

    summary = (
        df.groupby(
            [
                "dataset",
                "backbone",
                "method",
                "K_shot",
            ],
            as_index=False,
            dropna=False,
        )
        .agg(
            accuracy=("accuracy", "mean"),
            n_trials_rows=("accuracy", "count"),
            n_outlier_levels=("N_outliers", "nunique"),
        )
    )

    summary = _add_display_method(summary)

    return summary[
        [
            "dataset",
            "backbone",
            "method_display",
            "K_shot",
            "accuracy",
            "n_trials_rows",
            "n_outlier_levels",
        ]
    ].rename(
        columns={
            "method_display": "method",
        }
    ).sort_values(
        [
            "dataset",
            "K_shot",
            "method",
        ]
    ).reset_index(drop=True)


# ============================================================
# Paired comparison
# ============================================================

def build_paired_comparison(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """
    RPADDLE paired comparison against TIM, PADDLE, and OSLO.

    Pairing unit:
        backbone

    Before pairing, each backbone value is averaged over:
        N_out in {0,5,10,15}
        trials

    Comparisons are performed separately for:
        dataset x shot x baseline

    Outputs:
        n_pairs
        win_count
        win_rate
        tie_count
        loss_count
        mean_paired_accuracy_gain

    gain = RPADDLE accuracy - baseline accuracy
    """
    per_backbone = build_table1_per_backbone(combined)

    rpaddle_raw = _raw_method("RPADDLE")

    rp = per_backbone[
        per_backbone["method"].eq(rpaddle_raw)
    ][
        [
            "dataset",
            "K_shot",
            "backbone",
            "backbone_accuracy",
        ]
    ].rename(
        columns={
            "backbone_accuracy": "rpaddle_accuracy",
        }
    )

    rows = []

    for baseline_display in PAIRED_BASELINES:

        baseline_raw = _raw_method(baseline_display)

        baseline = per_backbone[
            per_backbone["method"].eq(baseline_raw)
        ][
            [
                "dataset",
                "K_shot",
                "backbone",
                "backbone_accuracy",
            ]
        ].rename(
            columns={
                "backbone_accuracy": "baseline_accuracy",
            }
        )

        paired = rp.merge(
            baseline,
            on=[
                "dataset",
                "K_shot",
                "backbone",
            ],
            how="inner",
        )

        if paired.empty:
            continue

        paired["gain"] = (
            paired["rpaddle_accuracy"]
            - paired["baseline_accuracy"]
        )

        # Floating-point-safe tie threshold.
        eps = 1e-12

        for (dataset, k_shot), group in paired.groupby(
            ["dataset", "K_shot"],
            dropna=False,
        ):

            gains = group["gain"].to_numpy(dtype=float)

            n_pairs = int(len(gains))
            win_count = int(np.sum(gains > eps))
            tie_count = int(np.sum(np.abs(gains) <= eps))
            loss_count = int(np.sum(gains < -eps))

            rows.append(
                {
                    "dataset": dataset,
                    "K_shot": int(k_shot),
                    "baseline": baseline_display,
                    "n_pairs": n_pairs,
                    "win_count": win_count,
                    "win_rate": (
                        win_count / n_pairs
                        if n_pairs > 0
                        else np.nan
                    ),
                    "tie_count": tie_count,
                    "loss_count": loss_count,
                    "mean_paired_accuracy_gain": float(
                        np.mean(gains)
                    ),
                }
            )

    return pd.DataFrame(rows).sort_values(
        [
            "dataset",
            "K_shot",
            "baseline",
        ]
    ).reset_index(drop=True)


# ============================================================
# Table 2
# ============================================================

def build_table2_open_set(
    combined: pd.DataFrame,
) -> pd.DataFrame:
    """
    Table 2: Open-Set Robustness.

    Methods:
        PADDLE
        OSLO
        RPADDLE(theta=1)
        RPADDLE

    N_out:
        5, 10, 15
        kept separately

    For each:
        dataset x method x N_out

    average over:
        K_shot in {5,10,15}
        retained backbones
        trials

    Metrics:
        Accuracy
        AUROC
        AUPR

    The table also stores counts for auditability.
    """
    raw_methods = [
        _raw_method(name)
        for name in TABLE2_METHODS
    ]

    df = combined[
        combined["method"].isin(raw_methods)
        & combined["N_outliers"].isin({5, 10, 15})
    ].copy()

    summary = (
        df.groupby(
            [
                "dataset",
                "method",
                "N_outliers",
            ],
            dropna=False,
            as_index=False,
        )
        .agg(
            accuracy=("accuracy", "mean"),
            auroc=("auroc", "mean"),
            aupr=("aupr", "mean"),
            n_backbones=("backbone", "nunique"),
            n_shots=("K_shot", "nunique"),
            n_trials=("trial", "nunique"),
            n_rows=("accuracy", "count"),
        )
    )

    summary = _add_display_method(summary)

    return summary[
        [
            "dataset",
            "method_display",
            "N_outliers",
            "accuracy",
            "auroc",
            "aupr",
            "n_backbones",
            "n_shots",
            "n_trials",
            "n_rows",
        ]
    ].rename(
        columns={
            "method_display": "method",
        }
    ).sort_values(
        [
            "dataset",
            "N_outliers",
            "method",
        ]
    ).reset_index(drop=True)


def build_table2_wide(
    table2_long: pd.DataFrame,
) -> pd.DataFrame:
    """
    Wide version of Table 2 for easier inspection.
    """
    if table2_long.empty:
        return table2_long.copy()

    metric_cols = [
        "accuracy",
        "auroc",
        "aupr",
    ]

    wide = table2_long.pivot_table(
        index=[
            "dataset",
            "method",
        ],
        columns="N_outliers",
        values=metric_cols,
        aggfunc="first",
    )

    # Flatten the MultiIndex:
    # accuracy_5, accuracy_10, ...
    wide.columns = [
        f"{metric}_Nout{n_out}"
        for metric, n_out in wide.columns
    ]

    return wide.reset_index()


# ============================================================
# Aggregation audit / summary
# ============================================================

def build_aggregation_summary(
    combined_raw: pd.DataFrame,
    combined_filtered: pd.DataFrame,
    exclusion_summary: pd.DataFrame,
    table1_long: pd.DataFrame,
    fixed_backbone: str | None,
    exclude_backbones: list[str] | set[str] | tuple[str, ...] | None,
) -> pd.DataFrame:
    """
    Human-readable audit table describing exactly which backbones
    entered the paper statistics.
    """
    rows = []

    exclude_list = sorted(
        {str(x) for x in (exclude_backbones or [])}
    )

    for _, row in exclusion_summary.iterrows():
        rows.append(
            {
                "section": "backbone_filter",
                "dataset": row["dataset"],
                "K_shot": np.nan,
                "method": "",
                "value_name": "total_backbones_detected",
                "value": row["total_backbones_detected"],
                "details": "",
            }
        )
        rows.append(
            {
                "section": "backbone_filter",
                "dataset": row["dataset"],
                "K_shot": np.nan,
                "method": "",
                "value_name": "excluded_backbones_detected",
                "value": row["excluded_backbones_detected"],
                "details": row["excluded_backbone_names"],
            }
        )
        rows.append(
            {
                "section": "backbone_filter",
                "dataset": row["dataset"],
                "K_shot": np.nan,
                "method": "",
                "value_name": "remaining_backbones",
                "value": row["remaining_backbones"],
                "details": "",
            }
        )

    for _, row in table1_long.iterrows():
        rows.append(
            {
                "section": "table1",
                "dataset": row["dataset"],
                "K_shot": row["K_shot"],
                "method": row["method_display"],
                "value_name": "n_backbones_used",
                "value": row["n_backbones"],
                "details": (
                    "Mean/std Accuracy across retained feature "
                    "representations"
                ),
            }
        )

    rows.append(
        {
            "section": "configuration",
            "dataset": "",
            "K_shot": np.nan,
            "method": "",
            "value_name": "fixed_backbone_table1b",
            "value": "",
            "details": (
                str(fixed_backbone)
                if fixed_backbone is not None
                else "None"
            ),
        }
    )

    rows.append(
        {
            "section": "configuration",
            "dataset": "",
            "K_shot": np.nan,
            "method": "",
            "value_name": "requested_excluded_backbones",
            "value": len(exclude_list),
            "details": "; ".join(exclude_list),
        }
    )

    rows.append(
        {
            "section": "configuration",
            "dataset": "",
            "K_shot": np.nan,
            "method": "",
            "value_name": "raw_rows_loaded",
            "value": len(combined_raw),
            "details": "",
        }
    )

    rows.append(
        {
            "section": "configuration",
            "dataset": "",
            "K_shot": np.nan,
            "method": "",
            "value_name": "rows_after_backbone_filter",
            "value": len(combined_filtered),
            "details": "",
        }
    )

    return pd.DataFrame(rows)


def print_aggregation_summary(
    exclusion_summary: pd.DataFrame,
    table1_long: pd.DataFrame,
) -> None:
    """
    Print the most important audit information to terminal.
    """
    print("\n" + "=" * 72)
    print("BACKBONE AGGREGATION SUMMARY")
    print("=" * 72)

    for _, row in exclusion_summary.iterrows():
        print(
            f"{row['dataset']}: "
            f"detected={int(row['total_backbones_detected'])}, "
            f"excluded={int(row['excluded_backbones_detected'])}, "
            f"remaining={int(row['remaining_backbones'])}"
        )

        if row["excluded_backbone_names"]:
            print(
                "  Excluded: "
                f"{row['excluded_backbone_names']}"
            )

    print("\nTable 1 backbone counts:")
    if table1_long.empty:
        print("  No Table 1 results.")
    else:
        for _, row in table1_long.iterrows():
            print(
                f"  {row['dataset']} | "
                f"{int(row['K_shot'])}-shot | "
                f"{row['method_display']}: "
                f"{int(row['n_backbones'])} backbone(s)"
            )


# ============================================================
# Existing diagnostic summaries retained from v4
# ============================================================

def summarize_trial_values(
    df: pd.DataFrame,
    group_cols: list[str],
    metric: str,
) -> pd.DataFrame:

    per_trial = (
        df.groupby(
            group_cols + ["trial"],
            dropna=False,
            as_index=False,
        )[metric]
        .mean()
        .rename(columns={metric: "trial_value"})
    )

    summary = (
        per_trial.groupby(
            group_cols,
            dropna=False,
        )["trial_value"]
        .agg(
            mean="mean",
            std="std",
            n_trials="count",
        )
        .reset_index()
    )

    summary["sem"] = (
        summary["std"]
        / np.sqrt(summary["n_trials"])
    )

    summary["ci95_low"] = (
        summary["mean"]
        - 1.96 * summary["sem"]
    )

    summary["ci95_high"] = (
        summary["mean"]
        + 1.96 * summary["sem"]
    )

    summary["mean_std"] = summary.apply(
        lambda row: (
            f"{row['mean']:.4f} ± {row['std']:.4f}"
        ),
        axis=1,
    )

    summary["metric"] = metric

    return summary


def build_outlier_analysis(
    combined: pd.DataFrame,
) -> pd.DataFrame:

    return summarize_trial_values(
        combined,
        group_cols=[
            "dataset",
            "K_shot",
            "N_outliers",
            "method",
        ],
        metric="accuracy",
    )


def build_backbone_summary(
    combined: pd.DataFrame,
) -> pd.DataFrame:

    group_cols = [
        "dataset",
        "backbone",
        "method",
    ]

    accuracy_summary = (
        combined.groupby(
            group_cols,
            dropna=False,
            as_index=False,
        )["accuracy"]
        .mean()
    )

    detection_df = combined[
        combined["N_outliers"] > 0
    ].copy()

    detection_summary = (
        detection_df.groupby(
            group_cols,
            dropna=False,
            as_index=False,
        )[["auroc", "aupr"]]
        .mean()
    )

    summary = accuracy_summary.merge(
        detection_summary,
        on=group_cols,
        how="left",
    )

    return summary.sort_values(
        [
            "dataset",
            "backbone",
            "method",
        ]
    ).reset_index(drop=True)


def build_backbone_shot_summary(
    combined: pd.DataFrame,
) -> pd.DataFrame:

    group_cols = [
        "dataset",
        "K_shot",
        "backbone",
        "method",
    ]

    accuracy_summary = (
        combined.groupby(
            group_cols,
            dropna=False,
            as_index=False,
        )["accuracy"]
        .mean()
    )

    detection_df = combined[
        combined["N_outliers"] > 0
    ].copy()

    detection_summary = (
        detection_df.groupby(
            group_cols,
            dropna=False,
            as_index=False,
        )[["auroc", "aupr"]]
        .mean()
    )

    summary = accuracy_summary.merge(
        detection_summary,
        on=group_cols,
        how="left",
    )

    return summary.sort_values(
        [
            "dataset",
            "K_shot",
            "backbone",
            "method",
        ]
    ).reset_index(drop=True)


# ============================================================
# Save everything
# ============================================================

def save_all_outputs(
    parent_dir: str | Path,
    output_dir: str | Path,
    exclude_backbones: list[str] | None = None,
    fixed_backbone: str | None = None,
) -> None:
    """
    Load all experiment results and generate paper-ready statistics.

    Parameters
    ----------
    parent_dir:
        Parent folder containing the experiment folders.

    output_dir:
        Destination for generated CSV tables.

    exclude_backbones:
        Backbone names that must not contribute to ANY statistical
        aggregation.

        They remain visible in combined_results_raw.csv.

    fixed_backbone:
        Backbone used for Table 1(b). If this backbone is also in
        exclude_backbones, Table 1(b) will be empty because exclusion
        is applied globally to all paper statistics.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # --------------------------------------------------------
    # 1. Load raw data
    # --------------------------------------------------------
    combined_raw = load_results(parent_dir)

    combined_raw.to_csv(
        output_dir / "combined_results_raw.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 2. Exclude unwanted backbones from ALL statistics
    # --------------------------------------------------------
    combined, exclusion_summary = (
        exclude_backbones_from_statistics(
            combined_raw,
            exclude_backbones=exclude_backbones,
        )
    )

    combined.to_csv(
        output_dir / "combined_results_filtered.csv",
        index=False,
    )

    exclusion_summary.to_csv(
        output_dir / "backbone_exclusion_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # Method availability warnings
    # --------------------------------------------------------
    _warn_missing_methods(
        combined,
        TABLE1_METHODS,
        "Table 1",
    )

    _warn_missing_methods(
        combined,
        TABLE2_METHODS,
        "Table 2",
    )

    # --------------------------------------------------------
    # 3. Table 1(a)
    # --------------------------------------------------------
    table1_per_backbone = build_table1_per_backbone(
        combined
    )

    table1_per_backbone.to_csv(
        output_dir / "table1_per_backbone.csv",
        index=False,
    )

    table1_long = build_table1_summary(
        combined
    )

    table1_long.to_csv(
        output_dir / "table1_summary_long.csv",
        index=False,
    )

    table1_wide = build_table1_wide(
        table1_long
    )

    table1_wide.to_csv(
        output_dir / "table1_summary_wide.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 4. Table 1(b): fixed backbone
    # --------------------------------------------------------
    table1_fixed = build_table1_fixed_backbone(
        combined,
        fixed_backbone=fixed_backbone,
    )

    table1_fixed.to_csv(
        output_dir / "table1_fixed_backbone.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 5. RPADDLE paired comparison
    # --------------------------------------------------------
    paired = build_paired_comparison(
        combined
    )

    paired.to_csv(
        output_dir / "table1_paired_comparison.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 6. Table 2
    # --------------------------------------------------------
    table2_long = build_table2_open_set(
        combined
    )

    table2_long.to_csv(
        output_dir / "table2_open_set_long.csv",
        index=False,
    )

    table2_wide = build_table2_wide(
        table2_long
    )

    table2_wide.to_csv(
        output_dir / "table2_open_set_wide.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 7. Retain useful diagnostic outputs from previous code
    # --------------------------------------------------------
    outlier_analysis = build_outlier_analysis(
        combined
    )

    outlier_analysis.to_csv(
        output_dir / "outlier_analysis.csv",
        index=False,
    )

    backbone_summary = build_backbone_summary(
        combined
    )

    backbone_summary.to_csv(
        output_dir / "backbone_summary.csv",
        index=False,
    )

    backbone_shot_summary = build_backbone_shot_summary(
        combined
    )

    backbone_shot_summary.to_csv(
        output_dir / "backbone_shot_summary.csv",
        index=False,
    )

    # --------------------------------------------------------
    # 8. Aggregation audit
    # --------------------------------------------------------
    aggregation_summary = build_aggregation_summary(
        combined_raw=combined_raw,
        combined_filtered=combined,
        exclusion_summary=exclusion_summary,
        table1_long=table1_long,
        fixed_backbone=fixed_backbone,
        exclude_backbones=exclude_backbones,
    )

    aggregation_summary.to_csv(
        output_dir / "aggregation_summary.csv",
        index=False,
    )

    print_aggregation_summary(
        exclusion_summary,
        table1_long,
    )

    print(
        f"\nResults saved to: {output_dir.resolve()}"
    )

    print("\nGenerated files:")
    for filename in [
        "combined_results_raw.csv",
        "combined_results_filtered.csv",
        "backbone_exclusion_summary.csv",
        "table1_per_backbone.csv",
        "table1_summary_long.csv",
        "table1_summary_wide.csv",
        "table1_fixed_backbone.csv",
        "table1_paired_comparison.csv",
        "table2_open_set_long.csv",
        "table2_open_set_wide.csv",
        "outlier_analysis.csv",
        "backbone_summary.csv",
        "backbone_shot_summary.csv",
        "aggregation_summary.csv",
    ]:
        print(f"  - {filename}")
