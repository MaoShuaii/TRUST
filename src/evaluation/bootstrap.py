from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def paired_bootstrap_ci(
    values_a,
    values_b,
    n_bootstrap=10000,
    confidence_level=0.95,
    random_state=42,
):
    """
    Paired bootstrap confidence interval for:

        delta = mean(values_a - values_b)

    The pairing between method A and method B is preserved.
    """

    a = np.asarray(values_a, dtype=float)
    b = np.asarray(values_b, dtype=float)

    if len(a) != len(b):
        raise ValueError(
            "values_a and values_b must have the same length."
        )

    if len(a) == 0:
        raise ValueError(
            "No paired observations are available."
        )

    if np.isnan(a).any() or np.isnan(b).any():
        raise ValueError(
            "NaN values detected in paired observations."
        )

    diff = a - b
    n = len(diff)

    rng = np.random.default_rng(random_state)

    # --------------------------------------------------------
    # Paired bootstrap:
    # resample the paired episode differences
    # --------------------------------------------------------

    bootstrap_indices = rng.integers(
        low=0,
        high=n,
        size=(n_bootstrap, n),
    )

    bootstrap_means = (
        diff[bootstrap_indices]
        .mean(axis=1)
    )

    alpha = 1.0 - confidence_level

    ci_low = np.quantile(
        bootstrap_means,
        alpha / 2.0,
    )

    ci_high = np.quantile(
        bootstrap_means,
        1.0 - alpha / 2.0,
    )

    # --------------------------------------------------------
    # Paired episode wins
    # --------------------------------------------------------

    is_tie = np.isclose(
        diff,
        0.0,
        rtol=1e-10,
        atol=1e-12,
    )

    wins = np.sum(
        (diff > 0) & (~is_tie)
    )

    losses = np.sum(
        (diff < 0) & (~is_tie)
    )

    ties = np.sum(is_tie)

    return {
        "n_common_episodes": n,

        "mean_a": a.mean(),
        "mean_b": b.mean(),

        "paired_gain": diff.mean(),

        "ci_low": ci_low,
        "ci_high": ci_high,

        "wins": int(wins),
        "ties": int(ties),
        "losses": int(losses),

        "win_rate": wins / n,
    }


def compute_paired_bootstrap_results(
    csv_path,
    method_pairs,
    metrics=("accuracy", "auroc", "aupr"),
    n_bootstrap=10000,
    confidence_level=0.95,
    random_state=42,
    exclude_dinov3=True,
    output_dir=None,
):
    """
    Compute paired-bootstrap comparisons over common episodes.

    The procedure has two levels:

    Level 1: Per-backbone
    ---------------------
    For each:
        dataset × K_shot × N_outliers × backbone × method pair

    methods are paired by the common `trial` values, and a paired
    bootstrap CI is computed over those common episodes.

    Level 2: Across-backbone summary
    --------------------------------
    For each:
        dataset × K_shot × N_outliers × method pair

    metric values are first averaged ACROSS BACKBONES within each
    common trial. This produces one value per episode for each method.

    Paired bootstrap is then performed over those common trial-level
    averages.

    This prevents treating 16 backbones × 100 trials = 1600 observations
    as 1600 independent samples.

    Parameters
    ----------
    csv_path : str or Path
        Path to combined_results.csv.

    method_pairs : list of tuple
        Comparisons to perform, e.g.:

            [
                ("rpaddle_beta", "rpaddle"),
                ("rpaddle_beta", "paddle"),
                ("rpaddle_beta", "tim"),
            ]

        Method A - Method B is reported as the paired gain.

    metrics : tuple of str
        Metrics to analyze.

    n_bootstrap : int
        Number of bootstrap resamples.

    confidence_level : float
        Confidence level.

    random_state : int
        Random seed.

    exclude_dinov3 : bool
        If True, removes every backbone whose name contains "dinov3".

    output_dir : str, Path, or None
        If provided, save:
            paired_bootstrap_per_backbone.csv
            paired_bootstrap_summary.csv

    Returns
    -------
    per_backbone_df : pd.DataFrame
        Bootstrap results for each individual backbone.

    summary_df : pd.DataFrame
        Results after averaging the feature representations within
        each common episode and bootstrapping the 100 common episodes.
    """

    csv_path = Path(csv_path)
    df = pd.read_csv(csv_path)

    # ============================================================
    # Basic validation
    # ============================================================

    required_columns = {
        "backbone",
        "trial",
        "method",
        "dataset",
        "N_outliers",
        "K_shot",
    }

    required_columns.update(metrics)

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {sorted(missing_columns)}"
        )

    # ============================================================
    # Remove DINOv3
    # ============================================================

    if exclude_dinov3:
        df = df[
            ~df["backbone"]
            .astype(str)
            .str.contains("dinov3", case=False, na=False)
        ].copy()

    print(
        f"Using {df['backbone'].nunique()} feature representations."
    )
    print("Backbones:")
    for backbone in sorted(df["backbone"].unique()):
        print(f"  - {backbone}")

    # ============================================================
    # Check duplicate episode entries
    # ============================================================

    duplicate_key = [
        "dataset",
        "K_shot",
        "N_outliers",
        "backbone",
        "method",
        "trial",
    ]

    duplicates = df.duplicated(duplicate_key, keep=False)

    if duplicates.any():
        duplicate_rows = df.loc[duplicates, duplicate_key]

        raise ValueError(
            "Duplicate method/episode records were found.\n"
            f"{duplicate_rows.head(20)}"
        )

    # ============================================================
    # Validate requested methods
    # ============================================================

    available_methods = set(df["method"].unique())

    requested_methods = {
        method
        for pair in method_pairs
        for method in pair
    }

    missing_methods = requested_methods - available_methods

    if missing_methods:
        raise ValueError(
            f"Methods not found in CSV: {sorted(missing_methods)}\n"
            f"Available methods: {sorted(available_methods)}"
        )

    # ============================================================
    # Part 1:
    # Paired bootstrap for EACH backbone
    # ============================================================

    per_backbone_results = []

    conditions = (
        df[
            [
                "dataset",
                "K_shot",
                "N_outliers",
                "backbone",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "dataset",
                "K_shot",
                "N_outliers",
                "backbone",
            ]
        )
    )

    bootstrap_counter = 0

    for _, condition in conditions.iterrows():

        dataset = condition["dataset"]
        k_shot = condition["K_shot"]
        n_outliers = condition["N_outliers"]
        backbone = condition["backbone"]

        condition_df = df[
            (df["dataset"] == dataset)
            & (df["K_shot"] == k_shot)
            & (df["N_outliers"] == n_outliers)
            & (df["backbone"] == backbone)
        ]

        for method_a, method_b in method_pairs:

            a_df = condition_df[
                condition_df["method"] == method_a
            ][["trial", *metrics]].copy()

            b_df = condition_df[
                condition_df["method"] == method_b
            ][["trial", *metrics]].copy()

            # Inner merge = only common episodes.
            paired = a_df.merge(
                b_df,
                on="trial",
                how="inner",
                suffixes=("_a", "_b"),
                validate="one_to_one",
            )

            paired = paired.sort_values("trial")

            if paired.empty:
                print(
                    "WARNING: no common episodes for "
                    f"{dataset}, K={k_shot}, "
                    f"N_out={n_outliers}, "
                    f"{backbone}, "
                    f"{method_a} vs {method_b}"
                )
                continue

            for metric in metrics:

                stats = paired_bootstrap_ci(
                    paired[f"{metric}_a"].to_numpy(),
                    paired[f"{metric}_b"].to_numpy(),
                    n_bootstrap=n_bootstrap,
                    confidence_level=confidence_level,
                    random_state=random_state + bootstrap_counter,
                )

                bootstrap_counter += 1

                per_backbone_results.append(
                    {
                        "dataset": dataset,
                        "K_shot": k_shot,
                        "N_outliers": n_outliers,
                        "backbone": backbone,
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        **stats,
                    }
                )

    per_backbone_df = pd.DataFrame(per_backbone_results)

    # ============================================================
    # Part 2:
    # Aggregate across backbones FIRST within each episode
    # ============================================================

    summary_results = []

    condition_keys = (
        df[
            [
                "dataset",
                "K_shot",
                "N_outliers",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "dataset",
                "K_shot",
                "N_outliers",
            ]
        )
    )

    for _, condition in condition_keys.iterrows():

        dataset = condition["dataset"]
        k_shot = condition["K_shot"]
        n_outliers = condition["N_outliers"]

        condition_df = df[
            (df["dataset"] == dataset)
            & (df["K_shot"] == k_shot)
            & (df["N_outliers"] == n_outliers)
        ].copy()

        for method_a, method_b in method_pairs:

            for metric in metrics:

                # ------------------------------------------------
                # Wide tables:
                #
                # rows    = trial
                # columns = backbone
                # ------------------------------------------------

                a_wide = (
                    condition_df[
                        condition_df["method"] == method_a
                    ]
                    .pivot(
                        index="trial",
                        columns="backbone",
                        values=metric,
                    )
                )

                b_wide = (
                    condition_df[
                        condition_df["method"] == method_b
                    ]
                    .pivot(
                        index="trial",
                        columns="backbone",
                        values=metric,
                    )
                )

                # --------------------------------------------
                # Only common backbones
                # --------------------------------------------

                common_backbones = sorted(
                    set(a_wide.columns)
                    & set(b_wide.columns)
                )

                if not common_backbones:
                    continue

                a_wide = a_wide[common_backbones]
                b_wide = b_wide[common_backbones]

                # --------------------------------------------
                # Only trials that exist for ALL backbones
                # and BOTH methods
                # --------------------------------------------

                common_trials = (
                    a_wide.dropna().index
                    .intersection(b_wide.dropna().index)
                )

                a_wide = a_wide.loc[common_trials]
                b_wide = b_wide.loc[common_trials]

                # --------------------------------------------
                # Average feature representations WITHIN
                # each common episode.
                #
                # We therefore retain exactly one paired
                # observation per episode.
                # --------------------------------------------

                episode_mean_a = a_wide.mean(axis=1)
                episode_mean_b = b_wide.mean(axis=1)

                stats = paired_bootstrap_ci(
                    episode_mean_a.to_numpy(),
                    episode_mean_b.to_numpy(),
                    n_bootstrap=n_bootstrap,
                    confidence_level=confidence_level,
                    random_state=random_state + bootstrap_counter,
                )

                bootstrap_counter += 1

                # --------------------------------------------
                # Backbone-level direction consistency
                # --------------------------------------------

                backbone_means_a = a_wide.mean(axis=0)
                backbone_means_b = b_wide.mean(axis=0)

                backbone_diff = (
                    backbone_means_a - backbone_means_b
                )

                backbone_wins = int(
                    (backbone_diff > 0).sum()
                )

                backbone_losses = int(
                    (backbone_diff < 0).sum()
                )

                backbone_ties = int(
                    np.isclose(
                        backbone_diff.to_numpy(),
                        0.0,
                    ).sum()
                )

                summary_results.append(
                    {
                        "dataset": dataset,
                        "K_shot": k_shot,
                        "N_outliers": n_outliers,
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,

                        # Number of representations after
                        # removing DINOv3
                        "n_backbones": len(
                            common_backbones
                        ),

                        # Number of common paired episodes
                        "n_common_episodes":
                            stats["n_common_episodes"],

                        # Episode-first aggregated statistics
                        "mean_a": stats["mean_a"],
                        "mean_b": stats["mean_b"],
                        "paired_gain":
                            stats["paired_gain"],
                        "ci_low": stats["ci_low"],
                        "ci_high": stats["ci_high"],

                        # Episode-level paired wins
                        "episode_wins":
                            stats["wins"],
                        "episode_ties":
                            stats["ties"],
                        "episode_losses":
                            stats["losses"],
                        "episode_win_rate":
                            stats["win_rate"],

                        # Backbone-level consistency
                        "backbone_wins":
                            backbone_wins,
                        "backbone_ties":
                            backbone_ties,
                        "backbone_losses":
                            backbone_losses,
                        "backbone_win_rate":
                            backbone_wins
                            / len(common_backbones),
                    }
                )

    summary_df = pd.DataFrame(summary_results)

    # ============================================================
    # Optional output
    # ============================================================

    if output_dir is not None:

        output_dir = Path(output_dir)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        per_backbone_path = (
            output_dir
            / "paired_bootstrap_per_backbone.csv"
        )

        summary_path = (
            output_dir
            / "paired_bootstrap_summary.csv"
        )

        per_backbone_df.to_csv(
            per_backbone_path,
            index=False,
        )

        summary_df.to_csv(
            summary_path,
            index=False,
        )

        print(
            f"\nSaved per-backbone results to:\n"
            f"  {per_backbone_path}"
        )

        print(
            f"\nSaved aggregated results to:\n"
            f"  {summary_path}"
        )

    return per_backbone_df, summary_df


def compute_paired_bootstrap_after_outlier_average(
    csv_path,
    method_pairs,
    metrics=("accuracy", "auroc", "aupr"),
    accuracy_outlier_levels=(0, 5, 10, 15),
    detection_outlier_levels=(5, 10, 15),
    n_bootstrap=10000,
    confidence_level=0.95,
    random_state=42,
    exclude_dinov3=True,
    output_dir=None,
):
    """
    Paired-bootstrap comparison after FIRST averaging over N_outliers.

    ============================================================
    Statistical hierarchy
    ============================================================

    STEP 1
    ------
    For every:

        dataset
        × K_shot
        × backbone
        × method
        × trial

    average across N_outliers.

    For accuracy, by default:

        N_outliers = {0, 5, 10, 15}

    For AUROC / AUPR, by default:

        N_outliers = {5, 10, 15}

    because N_outliers=0 has no actual outlier-detection task.


    STEP 2
    ------
    For each individual backbone, compare method A and method B
    on the same common trials.

    Thus each backbone normally has:

        100 paired observations.

    A paired bootstrap confidence interval is computed from these
    100 episode-level differences.


    STEP 3
    ------
    For the overall summary:

    after averaging over N_outliers, average the metric across
    backbones WITHIN each trial.

    Thus:

        trial 1 -> mean over 16 backbones
        trial 2 -> mean over 16 backbones
        ...
        trial 100 -> mean over 16 backbones

    Then perform paired bootstrap over these 100 common trials.

    This preserves episode pairing and does NOT incorrectly treat
    16 × 100 observations as independent.


    Parameters
    ----------
    csv_path : str or Path

    method_pairs : list[tuple[str, str]]
        Example:

            [
                ("rpaddle_beta", "tim"),
                ("rpaddle_beta", "paddle"),
                ("rpaddle_beta", "rpaddle"),
            ]

        paired_gain is always:

            method_a - method_b

    metrics : tuple
        Metrics to analyze.

    accuracy_outlier_levels : tuple
        N_outliers included when averaging accuracy.

    detection_outlier_levels : tuple
        N_outliers included when averaging AUROC/AUPR.

    n_bootstrap : int
        Number of bootstrap resamples.

    confidence_level : float
        Usually 0.95.

    random_state : int
        Random seed.

    exclude_dinov3 : bool
        Remove every backbone whose name contains "dinov3".

    output_dir : str / Path / None
        If provided, results are saved to CSV.

    Returns
    -------
    per_backbone_df
        Paired bootstrap for each backbone after averaging N_outliers.

    summary_df
        Overall paired bootstrap after:
            1. averaging N_outliers,
            2. averaging backbones within each trial.
    """

    # ========================================================
    # Read data
    # ========================================================

    csv_path = Path(csv_path)

    df = pd.read_csv(csv_path)

    # ========================================================
    # Validate columns
    # ========================================================

    required_columns = {
        "dataset",
        "K_shot",
        "N_outliers",
        "backbone",
        "method",
        "trial",
    }

    required_columns.update(metrics)

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    # ========================================================
    # Remove DINOv3
    # ========================================================

    if exclude_dinov3:

        dinov3_mask = (
            df["backbone"]
            .astype(str)
            .str.contains(
                "dinov3",
                case=False,
                na=False,
            )
        )

        n_removed = dinov3_mask.sum()

        df = df.loc[
            ~dinov3_mask
        ].copy()

        print(
            f"Removed {n_removed} DINOv3 rows."
        )

    print(
        f"Using {df['backbone'].nunique()} "
        f"feature representations."
    )

    # ========================================================
    # Check duplicates
    # ========================================================

    duplicate_key = [
        "dataset",
        "K_shot",
        "N_outliers",
        "backbone",
        "method",
        "trial",
    ]

    duplicate_mask = df.duplicated(
        duplicate_key,
        keep=False,
    )

    if duplicate_mask.any():

        print(
            df.loc[
                duplicate_mask,
                duplicate_key
            ].head(20)
        )

        raise ValueError(
            "Duplicate episode records detected."
        )

    # ========================================================
    # Check methods
    # ========================================================

    available_methods = set(
        df["method"].unique()
    )

    requested_methods = {
        method
        for pair in method_pairs
        for method in pair
    }

    missing_methods = (
        requested_methods
        - available_methods
    )

    if missing_methods:

        raise ValueError(
            "Methods not found:\n"
            f"{sorted(missing_methods)}\n\n"
            "Available methods:\n"
            f"{sorted(available_methods)}"
        )

    # ========================================================
    # Helper:
    # choose correct N_outliers for each metric
    # ========================================================

    def get_outlier_levels(metric):

        if metric == "accuracy":
            return tuple(
                accuracy_outlier_levels
            )

        if metric in ("auroc", "aupr"):
            return tuple(
                detection_outlier_levels
            )

        # For any additional metric,
        # default to all available levels.
        return tuple(
            sorted(
                df["N_outliers"].unique()
            )
        )

    # ========================================================
    # PART 1
    #
    # Per-backbone:
    #
    # average N_outliers FIRST
    # then bootstrap 100 trials
    # ========================================================

    per_backbone_results = []

    bootstrap_counter = 0

    conditions = (
        df[
            [
                "dataset",
                "K_shot",
                "backbone",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "dataset",
                "K_shot",
                "backbone",
            ]
        )
    )

    for _, condition in conditions.iterrows():

        dataset = condition["dataset"]
        k_shot = condition["K_shot"]
        backbone = condition["backbone"]

        condition_df = df[
            (df["dataset"] == dataset)
            & (df["K_shot"] == k_shot)
            & (df["backbone"] == backbone)
        ].copy()

        for method_a, method_b in method_pairs:

            for metric in metrics:

                outlier_levels = (
                    get_outlier_levels(metric)
                )

                # --------------------------------------------
                # Restrict to requested N_outlier levels
                # --------------------------------------------

                metric_df = condition_df[
                    condition_df[
                        "N_outliers"
                    ].isin(outlier_levels)
                ].copy()

                # --------------------------------------------
                # Extract method A / B
                # --------------------------------------------

                a_df = metric_df[
                    metric_df["method"]
                    == method_a
                ][
                    [
                        "trial",
                        "N_outliers",
                        metric,
                    ]
                ].copy()

                b_df = metric_df[
                    metric_df["method"]
                    == method_b
                ][
                    [
                        "trial",
                        "N_outliers",
                        metric,
                    ]
                ].copy()

                # --------------------------------------------
                # Pair BEFORE averaging.
                #
                # This guarantees that the two methods use
                # exactly the same trial × N_outlier records.
                # --------------------------------------------

                paired_raw = a_df.merge(
                    b_df,
                    on=[
                        "trial",
                        "N_outliers",
                    ],
                    how="inner",
                    suffixes=("_a", "_b"),
                    validate="one_to_one",
                )

                if paired_raw.empty:
                    continue

                # --------------------------------------------
                # Require complete N_outlier coverage
                # within each trial.
                # --------------------------------------------

                expected_n_levels = len(
                    outlier_levels
                )

                counts = (
                    paired_raw
                    .groupby("trial")[
                        "N_outliers"
                    ]
                    .nunique()
                )

                complete_trials = counts[
                    counts
                    == expected_n_levels
                ].index

                paired_raw = paired_raw[
                    paired_raw["trial"].isin(
                        complete_trials
                    )
                ].copy()

                if paired_raw.empty:
                    continue

                # --------------------------------------------
                # FIRST:
                # average N_outliers inside each trial
                # --------------------------------------------

                paired_episode = (
                    paired_raw
                    .groupby(
                        "trial",
                        as_index=False,
                    )
                    .agg(
                        metric_a=(
                            f"{metric}_a",
                            "mean",
                        ),
                        metric_b=(
                            f"{metric}_b",
                            "mean",
                        ),
                    )
                    .sort_values("trial")
                )

                # --------------------------------------------
                # SECOND:
                # paired bootstrap over common episodes
                # --------------------------------------------

                stats = paired_bootstrap_ci(
                    paired_episode[
                        "metric_a"
                    ].to_numpy(),
                    paired_episode[
                        "metric_b"
                    ].to_numpy(),
                    n_bootstrap=n_bootstrap,
                    confidence_level=(
                        confidence_level
                    ),
                    random_state=(
                        random_state
                        + bootstrap_counter
                    ),
                )

                bootstrap_counter += 1

                per_backbone_results.append(
                    {
                        "dataset":
                            dataset,

                        "K_shot":
                            k_shot,

                        "backbone":
                            backbone,

                        "method_a":
                            method_a,

                        "method_b":
                            method_b,

                        "metric":
                            metric,

                        "N_outliers_averaged":
                            ",".join(
                                map(
                                    str,
                                    outlier_levels,
                                )
                            ),

                        "n_outlier_levels":
                            len(outlier_levels),

                        **stats,
                    }
                )

    per_backbone_df = pd.DataFrame(
        per_backbone_results
    )

    # ========================================================
    # PART 2
    #
    # Overall summary:
    #
    # 1. average N_outlier
    # 2. average backbones within each trial
    # 3. paired bootstrap over 100 trials
    # ========================================================

    summary_results = []

    global_conditions = (
        df[
            [
                "dataset",
                "K_shot",
            ]
        ]
        .drop_duplicates()
        .sort_values(
            [
                "dataset",
                "K_shot",
            ]
        )
    )

    for _, condition in global_conditions.iterrows():

        dataset = condition["dataset"]
        k_shot = condition["K_shot"]

        condition_df = df[
            (df["dataset"] == dataset)
            & (df["K_shot"] == k_shot)
        ].copy()

        for method_a, method_b in method_pairs:

            for metric in metrics:

                outlier_levels = (
                    get_outlier_levels(metric)
                )

                metric_df = condition_df[
                    condition_df[
                        "N_outliers"
                    ].isin(outlier_levels)
                ].copy()

                # --------------------------------------------
                # Extract both methods
                # --------------------------------------------

                a_df = metric_df[
                    metric_df["method"]
                    == method_a
                ][
                    [
                        "trial",
                        "backbone",
                        "N_outliers",
                        metric,
                    ]
                ].copy()

                b_df = metric_df[
                    metric_df["method"]
                    == method_b
                ][
                    [
                        "trial",
                        "backbone",
                        "N_outliers",
                        metric,
                    ]
                ].copy()

                # --------------------------------------------
                # Strict pairing at:
                #
                # trial × backbone × N_outliers
                # --------------------------------------------

                paired_raw = a_df.merge(
                    b_df,
                    on=[
                        "trial",
                        "backbone",
                        "N_outliers",
                    ],
                    how="inner",
                    suffixes=("_a", "_b"),
                    validate="one_to_one",
                )

                if paired_raw.empty:
                    continue

                # --------------------------------------------
                # Require every backbone/trial to contain
                # all requested N_outlier levels.
                # --------------------------------------------

                expected_n_levels = len(
                    outlier_levels
                )

                level_counts = (
                    paired_raw
                    .groupby(
                        [
                            "trial",
                            "backbone",
                        ]
                    )["N_outliers"]
                    .nunique()
                )

                complete_pairs = (
                    level_counts[
                        level_counts
                        == expected_n_levels
                    ]
                    .reset_index()[
                        [
                            "trial",
                            "backbone",
                        ]
                    ]
                )

                paired_raw = paired_raw.merge(
                    complete_pairs,
                    on=[
                        "trial",
                        "backbone",
                    ],
                    how="inner",
                )

                if paired_raw.empty:
                    continue

                # --------------------------------------------
                # STEP 1:
                #
                # average N_outliers FIRST for each:
                #
                # trial × backbone
                # --------------------------------------------

                paired_outlier_avg = (
                    paired_raw
                    .groupby(
                        [
                            "trial",
                            "backbone",
                        ],
                        as_index=False,
                    )
                    .agg(
                        metric_a=(
                            f"{metric}_a",
                            "mean",
                        ),
                        metric_b=(
                            f"{metric}_b",
                            "mean",
                        ),
                    )
                )

                # --------------------------------------------
                # Determine common backbone set
                # --------------------------------------------

                all_backbones = sorted(
                    paired_outlier_avg[
                        "backbone"
                    ].unique()
                )

                expected_n_backbones = len(
                    all_backbones
                )

                # --------------------------------------------
                # Require each trial to contain every
                # common backbone.
                # --------------------------------------------

                backbone_counts = (
                    paired_outlier_avg
                    .groupby("trial")[
                        "backbone"
                    ]
                    .nunique()
                )

                complete_trials = (
                    backbone_counts[
                        backbone_counts
                        == expected_n_backbones
                    ].index
                )

                paired_outlier_avg = (
                    paired_outlier_avg[
                        paired_outlier_avg[
                            "trial"
                        ].isin(
                            complete_trials
                        )
                    ]
                )

                # --------------------------------------------
                # STEP 2:
                #
                # average 16 backbones WITHIN each trial
                # --------------------------------------------

                paired_episode = (
                    paired_outlier_avg
                    .groupby(
                        "trial",
                        as_index=False,
                    )
                    .agg(
                        metric_a=(
                            "metric_a",
                            "mean",
                        ),
                        metric_b=(
                            "metric_b",
                            "mean",
                        ),
                    )
                    .sort_values("trial")
                )

                if paired_episode.empty:
                    continue

                # --------------------------------------------
                # STEP 3:
                #
                # bootstrap over the 100 common episodes
                # --------------------------------------------

                stats = paired_bootstrap_ci(
                    paired_episode[
                        "metric_a"
                    ].to_numpy(),
                    paired_episode[
                        "metric_b"
                    ].to_numpy(),
                    n_bootstrap=n_bootstrap,
                    confidence_level=(
                        confidence_level
                    ),
                    random_state=(
                        random_state
                        + bootstrap_counter
                    ),
                )

                bootstrap_counter += 1

                # --------------------------------------------
                # Backbone-level consistency
                #
                # calculated AFTER averaging N_outliers
                # and trials
                # --------------------------------------------

                backbone_means = (
                    paired_outlier_avg
                    .groupby("backbone")
                    .agg(
                        mean_a=(
                            "metric_a",
                            "mean",
                        ),
                        mean_b=(
                            "metric_b",
                            "mean",
                        ),
                    )
                )

                backbone_diff = (
                    backbone_means["mean_a"]
                    - backbone_means["mean_b"]
                )

                tie_mask = np.isclose(
                    backbone_diff.to_numpy(),
                    0.0,
                    rtol=1e-10,
                    atol=1e-12,
                )

                backbone_wins = int(
                    np.sum(
                        (backbone_diff.to_numpy() > 0)
                        & (~tie_mask)
                    )
                )

                backbone_losses = int(
                    np.sum(
                        (backbone_diff.to_numpy() < 0)
                        & (~tie_mask)
                    )
                )

                backbone_ties = int(
                    np.sum(tie_mask)
                )

                summary_results.append(
                    {
                        "dataset":
                            dataset,

                        "K_shot":
                            k_shot,

                        "method_a":
                            method_a,

                        "method_b":
                            method_b,

                        "metric":
                            metric,

                        "N_outliers_averaged":
                            ",".join(
                                map(
                                    str,
                                    outlier_levels,
                                )
                            ),

                        "n_outlier_levels":
                            len(
                                outlier_levels
                            ),

                        "n_backbones":
                            expected_n_backbones,

                        "n_common_episodes":
                            stats[
                                "n_common_episodes"
                            ],

                        "mean_a":
                            stats["mean_a"],

                        "mean_b":
                            stats["mean_b"],

                        "paired_gain":
                            stats[
                                "paired_gain"
                            ],

                        "ci_low":
                            stats["ci_low"],

                        "ci_high":
                            stats["ci_high"],

                        # Episode-level consistency
                        "episode_wins":
                            stats["wins"],

                        "episode_ties":
                            stats["ties"],

                        "episode_losses":
                            stats["losses"],

                        "episode_win_rate":
                            stats["win_rate"],

                        # Backbone-level consistency
                        "backbone_wins":
                            backbone_wins,

                        "backbone_ties":
                            backbone_ties,

                        "backbone_losses":
                            backbone_losses,

                        "backbone_win_rate":
                            (
                                backbone_wins
                                / expected_n_backbones
                            ),
                    }
                )

    summary_df = pd.DataFrame(
        summary_results
    )

    # ========================================================
    # Save
    # ========================================================

    if output_dir is not None:

        output_dir = Path(
            output_dir
        )

        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        per_backbone_path = (
            output_dir
            / "paired_bootstrap_after_outlier_average_per_backbone.csv"
        )

        summary_path = (
            output_dir
            / "paired_bootstrap_after_outlier_average_summary.csv"
        )

        per_backbone_df.to_csv(
            per_backbone_path,
            index=False,
        )

        summary_df.to_csv(
            summary_path,
            index=False,
        )

        print(
            "\nSaved per-backbone results:"
        )

        print(
            f"  {per_backbone_path}"
        )

        print(
            "\nSaved summary results:"
        )

        print(
            f"  {summary_path}"
        )

    return (
        per_backbone_df,
        summary_df,
    )
