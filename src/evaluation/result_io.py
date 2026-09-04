from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


METRIC_NAMES = [
    "accuracy",
    "auroc",
    "aupr",
    "runtime",
]

HIGHER_IS_BETTER = {
    "accuracy": True,
    "auroc": True,
    "aupr": True,
    "runtime": False,
}


def metric_summary_path(
    output_dir: Path,
    folder_name: str,
    metric: str,
) -> Path:
    return output_dir / f"{folder_name}_{metric}.csv"


def metric_latex_path(
    output_dir: Path,
    folder_name: str,
    metric: str,
) -> Path:
    return output_dir / f"{folder_name}_{metric}.tex"


def per_trial_path(
    output_dir: Path,
    folder_name: str,
) -> Path:
    return output_dir / f"{folder_name}_per_trial_results.csv"


def load_completed_backbones(
    output_dir: Path,
    folder_name: str,
) -> set[str]:
    """
    Preserve the original incremental definition:
    a backbone is complete only if it appears in all four
    metric summary files.
    """
    completed_sets = []

    for metric in METRIC_NAMES:
        path = metric_summary_path(
            output_dir,
            folder_name,
            metric,
        )

        if not path.exists():
            return set()

        try:
            df = pd.read_csv(path)
        except Exception:
            return set()

        if (
            df.empty
            or "backbone" not in df.columns
        ):
            return set()

        completed_sets.append(
            set(
                df["backbone"]
                .astype(str)
                .tolist()
            )
        )

    return (
        set.intersection(*completed_sets)
        if completed_sets
        else set()
    )


def merge_per_trial(
    old_df: pd.DataFrame,
    new_df: pd.DataFrame,
    rerun_backbones: set[str],
) -> pd.DataFrame:
    if old_df.empty:
        combined = new_df.copy()
    elif new_df.empty:
        combined = old_df.copy()
    else:
        old_df = old_df[
            ~old_df["backbone"]
            .astype(str)
            .isin(rerun_backbones)
        ].copy()

        combined = pd.concat(
            [old_df, new_df],
            ignore_index=True,
        )

    keys = [
        "folder",
        "backbone",
        "trial",
        "method",
    ]

    if (
        not combined.empty
        and all(
            key in combined.columns
            for key in keys
        )
    ):
        combined = (
            combined
            .drop_duplicates(
                subset=keys,
                keep="last",
            )
            .reset_index(drop=True)
        )

    return combined


def build_metric_summary(
    per_trial_df: pd.DataFrame,
    methods: list[str],
    metric: str,
) -> pd.DataFrame:
    rows = []

    for backbone, backbone_df in (
        per_trial_df.groupby(
            "backbone",
            sort=True,
        )
    ):
        row = {
            "backbone": backbone
        }

        means = []

        for method in methods:
            values = pd.to_numeric(
                backbone_df.loc[
                    backbone_df["method"].eq(method),
                    metric,
                ],
                errors="coerce",
            ).to_numpy(dtype=float)

            if len(values) == 0:
                mean = np.nan
                std = np.nan
            else:
                mean = np.nanmean(values)

                if len(values) > 1:
                    std = np.nanstd(
                        values,
                        ddof=1,
                    )
                else:
                    std = 0.0

            means.append(mean)

            row[method] = (
                f"${mean:.4f} \\pm {std:.4f}$"
                if np.isfinite(mean)
                and np.isfinite(std)
                else "$\\mathrm{NaN}$"
            )

        valid = np.flatnonzero(
            np.isfinite(
                np.asarray(means, dtype=float)
            )
        )

        if valid.size > 0:
            values = np.asarray(
                means,
                dtype=float,
            )

            if HIGHER_IS_BETTER[metric]:
                ordered = valid[
                    np.argsort(
                        values[valid]
                    )
                ]
                ordered = np.flip(ordered)
            else:
                ordered = valid[
                    np.argsort(
                        values[valid]
                    )
                ]

            best = int(ordered[0])
            second = (
                int(ordered[1])
                if ordered.size > 1
                else None
            )

            method = methods[best]
            method_values = pd.to_numeric(
                backbone_df.loc[
                    backbone_df["method"].eq(method),
                    metric,
                ],
                errors="coerce",
            ).to_numpy(dtype=float)
            mean = np.nanmean(method_values)
            std = (
                np.nanstd(method_values, ddof=1)
                if len(method_values) > 1
                else 0.0
            )
            row[method] = (
                f"$\\mathbf{{{mean:.4f} \\pm {std:.4f}}}$"
            )

            if second is not None:
                method = methods[second]
                method_values = pd.to_numeric(
                    backbone_df.loc[
                        backbone_df["method"].eq(method),
                        metric,
                    ],
                    errors="coerce",
                ).to_numpy(dtype=float)
                mean = np.nanmean(method_values)
                std = (
                    np.nanstd(
                        method_values,
                        ddof=1,
                    )
                    if len(method_values) > 1
                    else 0.0
                )
                row[method] = (
                    f"$\\underline{{{mean:.4f} \\pm {std:.4f}}}$"
                )

        rows.append(row)

    return pd.DataFrame(
        rows,
        columns=[
            "backbone",
            *methods,
        ],
    )


def save_original_style_outputs(
    output_dir: Path,
    folder_name: str,
    per_trial_df: pd.DataFrame,
    methods: list[str],
) -> None:
    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    trial_path = per_trial_path(
        output_dir,
        folder_name,
    )

    per_trial_df.to_csv(
        trial_path,
        index=False,
    )

    for metric in METRIC_NAMES:
        summary = build_metric_summary(
            per_trial_df,
            methods=methods,
            metric=metric,
        )

        csv_path = metric_summary_path(
            output_dir,
            folder_name,
            metric,
        )
        tex_path = metric_latex_path(
            output_dir,
            folder_name,
            metric,
        )

        summary.to_csv(
            csv_path,
            index=False,
        )

        tex_path.write_text(
            summary.to_latex(
                index=False,
                escape=False,
                column_format=(
                    "l"
                    + "c"
                    * (len(summary.columns) - 1)
                ),
            ),
            encoding="utf-8",
        )
