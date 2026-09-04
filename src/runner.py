from __future__ import annotations

from copy import deepcopy
from typing import Dict, Any

import torch

from .data.episodes import sample_support_and_query
from .methods import (
    run_paddle,
    run_bdcspn,
    run_tim,
    run_alpha_tim,
    run_oslo,
    run_laplacianshot,
    run_ici,
    run_rpaddle,
    run_rpaddle_grad,
    run_rpaddle_without_theta,
    run_rpaddle_fixed_scale,
)


METHOD_REGISTRY = {
    "paddle": run_paddle,
    "bdcspn": run_bdcspn,
    "tim": run_tim,
    "alpha_tim": run_alpha_tim,
    "oslo": run_oslo,
    "laplacianshot": run_laplacianshot,
    "ici": run_ici,
    "rpaddle": run_rpaddle,
    "rpaddle_grad": run_rpaddle_grad,
    "rpaddle_without_theta": run_rpaddle_without_theta,
    "rpaddle_fixed_scale": run_rpaddle_fixed_scale,
}


def run_method(
    method_cfg: Dict[str, Any],
    features: torch.Tensor,
    labels: torch.Tensor,
    outlier_mask: torch.Tensor,
    episode_cfg: Dict[str, Any],
):
    """
    Run one configured method.

    method_cfg example:
        {
            "name": "rpaddle",
            "function": "rpaddle",
            "params": {
                "beta": 1.5,
                "cov_coef": 0.01,
                "q_estimation": "full"
            }
        }
    """
    function_name = method_cfg["function"]

    if function_name not in METHOD_REGISTRY:
        raise KeyError(
            f"Unknown method function '{function_name}'. "
            f"Available: {sorted(METHOD_REGISTRY)}"
        )

    fn = METHOD_REGISTRY[function_name]
    params = deepcopy(method_cfg.get("params", {}))

    common = {
        "N_way": episode_cfg["N_way"],
        "K_shot": episode_cfg["K_shot"],
        "N_outliers": episode_cfg["N_eff"]
        * episode_cfg["N_outliers_per_class"],
    }

    # Methods that expose N_eff explicitly.
    if function_name in {
        "paddle",
        "rpaddle",
        "rpaddle_grad",
        "rpaddle_without_theta",
        "rpaddle_fixed_scale",
    }:
        common["N_eff"] = episode_cfg["N_eff"]

    return fn(
        features,
        labels,
        outlier_mask,
        **common,
        **params,
    )


def run_methods(
    method_configs,
    features_all,
    labels_all,
    trials,
    episode_cfg,
    device,
):
    """
    Evaluate all methods on the same sampled episode in each trial.

    Returns
    -------
    torch.Tensor
        Shape [trials, n_methods, 4]:
        accuracy, AUROC, AUPR, runtime.
    """
    features = features_all.to(device).double()
    labels_all = labels_all.to(device)

    classes = torch.unique(labels_all)
    class_idx_list = [torch.where(labels_all == c)[0] for c in classes]

    results = torch.zeros(
        (trials, len(method_configs), 4),
        dtype=torch.float64,
    )

    for trial in range(trials):
        print(f"Trial {trial + 1}/{trials}")

        z, labels, outlier_mask = sample_support_and_query(
            features,
            labels_all,
            classes,
            class_idx_list,
            N_way=episode_cfg["N_way"],
            N_eff=episode_cfg["N_eff"],
            K_shot=episode_cfg["K_shot"],
            N_query_per_class=episode_cfg["N_query_per_class"],
            N_outliers_per_class=episode_cfg["N_outliers_per_class"],
        )

        for m, method_cfg in enumerate(method_configs):
            method_name = method_cfg["name"]
            print(f"  {method_name}")

            z_method = z.clone().to(device).double()

            result = run_method(
                method_cfg,
                z_method,
                labels,
                outlier_mask,
                episode_cfg,
            )

            results[trial, m] = torch.tensor(
                result,
                dtype=torch.float64,
            )

    return results
