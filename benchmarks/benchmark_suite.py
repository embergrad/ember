"""GPU benchmark inventory. Keep IDs stable across compatible suite versions."""

from train_gpu import COMPILE_MODES, MODELS
from tuning.cases import CASES, GROUPS, GROUPS_1_1, SUITE_VERSION

PRECISIONS = ("fp32", "tf32", "bf16")
MODES = {"ember": ("eager", "graph"), "torch": ("eager", "graph", *COMPILE_MODES)}
DATASETS = tuple(dict.fromkeys(dataset for dataset, _ in MODELS))
NETWORKS = tuple(dict.fromkeys(model for _, model in MODELS))
SIZES = (65536, 1048576, 16777216)
FORMULAS = {
    "gelu": "GELU (tanh form)",
    "silu": "SiLU",
    "mish": "Mish",
    "squareplus": "Squareplus",
    "huber": "Huber loss terms",
    "focal": "Focal loss terms",
    "normalize": "Normalization",
    "adamw": "AdamW step",
    "gelu-grad": "GELU with gradient",
}


def check_version(record):
    # Original 0.3.8 training and kernel reports predate the version field.
    if record.get("suite_version", "1.0") not in ("1.0", "1.1", SUITE_VERSION):
        raise ValueError(f"Expected suite {SUITE_VERSION}")


def tuning_groups(version):
    """Verify coverage against the cases that shipped with this report."""
    check_version({"suite_version": version})
    if version == "1.0":
        added = {"rgb3_forward", "rgb3_wgrad", "pool2_relu_backward"}
        return {key: cases for key, cases in GROUPS_1_1.items() if key not in added}
    return GROUPS_1_1 if version == "1.1" else GROUPS


def training_cases(filters=None):
    """Keep the original interleaved order and allow reversed backend order."""

    def select(key, options):
        selected = ((filters or {}).get(key) or "").split() or list(options)
        if len(set(selected)) != len(selected) or set(selected) - set(options):
            raise ValueError(
                f"Invalid {key}. Select distinct values from {list(options)}"
            )
        return selected

    datasets = select("DATASETS", DATASETS)
    models = select("MODELS", NETWORKS)
    precisions = select("PRECISIONS", PRECISIONS)
    modes = select("MODES", dict.fromkeys(m for modes in MODES.values() for m in modes))
    backends = select("BACKENDS", MODES)
    cases = [
        (dataset, model, precision, backend, mode)
        for dataset in datasets
        for model in models
        if (dataset, model) in MODELS
        for precision in precisions
        for mode in modes
        for backend in backends
        if mode in MODES[backend]
    ]
    if not cases:
        raise ValueError("No compatible training cases selected")
    return cases


def fused_cases(backend):
    for key, label in FORMULAS.items():
        if backend == "ember" and key == "adamw":
            label += ", in place"
        for size in SIZES:
            yield f"fused.{backend}.{key}.{size}", label, size


def fused_columns(backend, label):
    """Timing columns that the given formula implements in the two log formats."""
    if backend == "ember":
        return (
            [5]
            if label
            in ("Mish", "Huber loss terms", "Focal loss terms", "GELU with gradient")
            else [4, 5]
        )
    columns = [4]
    if label in (
        "GELU (tanh form)",
        "SiLU",
        "Mish",
        "Huber loss terms",
        "AdamW step",
        "GELU with gradient",
    ):
        columns.append(5)
    if label != "GELU with gradient":
        columns.append(6)
    return columns


def inventory(version=SUITE_VERSION):
    groups = tuning_groups(version)
    return {
        "training": ["training." + "-".join(case) for case in training_cases()],
        "fused": [case for backend in MODES for case, _, _ in fused_cases(backend)],
        "kernels": ["kernel." + case.replace(" ", "-") for case in CASES],
        "tuning": ["tuning." + group for group in groups],
    }


if __name__ == "__main__":
    import os

    for case in training_cases(os.environ):
        print(*case)
