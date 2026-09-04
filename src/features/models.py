from __future__ import annotations


MODEL_CONFIGS = {
    # --------------------------------------------------------
    # DeiT
    # Paper: Tiny / Small with CLS and mean pooling.
    # DeiT-Base is retained as an optional extractor but is
    # not part of the 16-representation ICASSP protocol.
    # --------------------------------------------------------
    "deit_tiny": {
        "family": "DeiT",
        "name": "facebook/deit-tiny-patch16-224",
        "poolings": ["cls", "mean"],
        "paper": True,
    },
    "deit_small": {
        "family": "DeiT",
        "name": "facebook/deit-small-patch16-224",
        "poolings": ["cls", "mean"],
        "paper": True,
    },
    "deit_base": {
        "family": "DeiT",
        "name": "facebook/deit-base-patch16-224",
        "poolings": ["cls", "mean"],
        "paper": False,
    },

    # --------------------------------------------------------
    # DINOv2
    # Paper: Small / Base with CLS and mean pooling.
    # --------------------------------------------------------
    "dinov2_small": {
        "family": "DINOv2",
        "name": "facebook/dinov2-small",
        "poolings": ["cls", "mean"],
        "paper": True,
    },
    "dinov2_base": {
        "family": "DINOv2",
        "name": "facebook/dinov2-base",
        "poolings": ["cls", "mean"],
        "paper": True,
    },

    # --------------------------------------------------------
    # ResNet
    # Paper: 18 / 34 / 50 with GAP.
    # --------------------------------------------------------
    "resnet18": {
        "family": "ResNet",
        "name": "microsoft/resnet-18",
        "poolings": ["gap"],
        "paper": True,
    },
    "resnet34": {
        "family": "ResNet",
        "name": "microsoft/resnet-34",
        "poolings": ["gap"],
        "paper": True,
    },
    "resnet50": {
        "family": "ResNet",
        "name": "microsoft/resnet-50",
        "poolings": ["gap"],
        "paper": True,
    },

    # --------------------------------------------------------
    # ConvNeXt
    # Paper: Tiny / Small / Base with GAP.
    # --------------------------------------------------------
    "convnext_tiny": {
        "family": "ConvNeXt",
        "name": "facebook/convnext-tiny-224",
        "poolings": ["gap"],
        "paper": True,
    },
    "convnext_small": {
        "family": "ConvNeXt",
        "name": "facebook/convnext-small-224",
        "poolings": ["gap"],
        "paper": True,
    },
    "convnext_base": {
        "family": "ConvNeXt",
        "name": "facebook/convnext-base-224",
        "poolings": ["gap"],
        "paper": True,
    },

    # --------------------------------------------------------
    # Swin
    # Paper: Tiny / Small with mean pooling.
    # --------------------------------------------------------
    "swin_tiny": {
        "family": "Swin",
        "name": "microsoft/swin-tiny-patch4-window7-224",
        "poolings": ["mean"],
        "paper": True,
    },
    "swin_small": {
        "family": "Swin",
        "name": "microsoft/swin-small-patch4-window7-224",
        "poolings": ["mean"],
        "paper": True,
    },
}


PAPER_MODEL_KEYS = [
    "deit_tiny",
    "deit_small",
    "dinov2_small",
    "dinov2_base",
    "resnet18",
    "resnet34",
    "resnet50",
    "convnext_tiny",
    "convnext_small",
    "convnext_base",
    "swin_tiny",
    "swin_small",
]


def representation_name(
    model_key: str,
    pooling: str,
    split_name: str = "all",
) -> str:
    """Canonical feature-file stem used by the experiment runner."""
    return f"{split_name}_{model_key}_{pooling}"


def get_model_representation_names(
    model_key: str,
    split_name: str = "all",
) -> list[str]:
    if model_key not in MODEL_CONFIGS:
        raise KeyError(
            f"Unknown model key: {model_key!r}. "
            f"Available: {sorted(MODEL_CONFIGS)}"
        )

    return [
        representation_name(
            model_key,
            pooling,
            split_name=split_name,
        )
        for pooling in MODEL_CONFIGS[model_key]["poolings"]
    ]


def get_paper_representation_names(
    split_name: str = "all",
) -> list[str]:
    """
    Return the exact 16 feature representations used in the paper.
    """
    names = []

    for model_key in PAPER_MODEL_KEYS:
        names.extend(
            get_model_representation_names(
                model_key,
                split_name=split_name,
            )
        )

    return names


PAPER_REPRESENTATIONS = get_paper_representation_names("all")

if len(PAPER_REPRESENTATIONS) != 16:
    raise RuntimeError(
        "The paper representation registry must contain exactly "
        f"16 entries, got {len(PAPER_REPRESENTATIONS)}."
    )


def representation_suffix(
    model_key: str,
    pooling: str,
) -> str:
    """Split-independent representation id."""
    return f"{model_key}_{pooling}"


PAPER_REPRESENTATION_SUFFIXES = [
    representation_suffix(model_key, pooling)
    for model_key in PAPER_MODEL_KEYS
    for pooling in MODEL_CONFIGS[model_key]["poolings"]
]


def strip_split_prefix(stem: str) -> str:
    """
    Remove the conventional train/val/test/all prefix if present.
    """
    for prefix in ("train_", "val_", "test_", "all_"):
        if stem.startswith(prefix):
            return stem[len(prefix):]
    return stem


def is_paper_representation_stem(stem: str) -> bool:
    return (
        strip_split_prefix(stem)
        in set(PAPER_REPRESENTATION_SUFFIXES)
    )
