"""Keep the baseline inventory in sync with public Mojo operation exports."""

import ast
import csv
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def exports(package):
    source = (ROOT / "ember" / package / "__init__.mojo").read_text()
    # These re-export modules use Python-compatible import statements.
    return {
        alias.asname or alias.name
        for node in ast.parse(source).body
        if isinstance(node, ast.ImportFrom) and node.module not in {"precision", "tape"}
        for alias in node.names
    }


# Map each differentiable tape export to a regression checking its derivative.
# Tests cover shared paths together. CPU gradcheck and detach are controls.
GRADIENTS = {
    "test_autograd.py": {
        "test_views_against_torch": "slice unsqueeze permute squeeze contiguous view clone reshape T",
    },
    "test_binary_cross_entropy_with_logits.py": {
        "test_binary_cross_entropy_with_logits_gradients": "binary_cross_entropy_with_logits"
    },
    "test_compile.py": {"test_tape_forward_and_gradient": "map"},
    "test_elu_softplus.py": {
        "test_elu_gradients": "elu",
        "test_softplus_gradients": "softplus",
    },
    "test_gelu.py": {"test_gelu_gradients": "gelu"},
    "test_gradient_coverage.py": {
        "test_index_select_and_layout_gradients": "transpose select narrow index_select",
    },
    "test_huber_loss.py": {"test_huber_loss_gradients": "huber_loss"},
    "test_kl_div.py": {"test_kl_div_gradients": "kl_div"},
    "test_l1_loss.py": {"test_l1_loss_gradients": "l1_loss"},
    "test_leaky_silu.py": {
        "test_leaky_relu_gradients": "leaky_relu",
        "test_silu_gradients": "silu",
    },
    "test_nll_loss.py": {"test_nll_loss_gradient": "nll_loss"},
    "test_primitives.py": {
        "test_math": "pow scalar sub log exp sqrt where abs neg div clamp masked_fill",
        "test_products": "matmul",
        "test_views_and_joins": "cat stack split",
        "test_lookup": "gather sort topk triu tril",
    },
    "test_reductions.py": {
        "test_axes_and_gradient": "sum mean max min variance stddev",
        "test_broadcast_both_operands": "expand broadcast_to add mul",
    },
    "test_training.py": {
        "test_activation_gradients": "relu sigmoid tanh",
        "test_add_mul_mean_mse_reshape": "mse",
        "test_linear_cross_entropy_gradients": "linear cross_entropy",
        "test_conv_gradients_by_finite_differences": "conv2d",
        "test_max_pool2d_gradient": "max_pool2d",
    },
}
CONTROLS = {"detach": "test_detach_and_no_grad", "gradcheck": "test_gradcheck"}


def check_gradients(tape):
    here = ROOT / "test/python"
    covered = set(CONTROLS)
    for filename, tests in GRADIENTS.items():
        tree = ast.parse((here / filename).read_text())
        names = {node.name for node in tree.body if isinstance(node, ast.FunctionDef)}
        assert set(tests) <= names
        if filename == "test_autograd.py":
            assert set(CONTROLS.values()) <= names
        for operations in tests.values():
            covered.update(operations.split())
    native = (here.parent / "mojo/autograd_ops_test.mojo").read_text()
    assert "def _linear_relu_(" in native and "def _conv_relu_(" in native
    covered.add("relu_")
    assert covered == tape, f"Update gradient probes for {covered ^ tape}"
    print(f"Checked {len(tape) - len(CONTROLS)} gradient probes and {len(CONTROLS)} tape controls")


def check():
    tape = exports("autograd")
    tensor = (ROOT / "ember/tensor/tensor.mojo").read_text()
    methods = set(re.findall(r"^    def ([a-zA-Z]\w*)", tensor, re.M))
    methods -= {
        "device",
        "is_contiguous",
        "rank",
        "shape",
        "storage_offset",
        "unsafe_from_pointer",
        "unsafe_ptr",
    }
    operators = set(re.findall(r"^    def __(\w+)__", tensor, re.M))
    operators -= {"init", "deinit", "len"}
    expected = exports("ops") | tape | methods | operators
    with (ROOT / "docs/operations.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    names = {row["operation"] for row in rows}
    assert names == expected, f"Update operations.csv for {names ^ expected}"
    assert len(names) == len(rows), "Duplicate operation"
    for row in rows:
        name = row["operation"]
        assert all(row.values()) and None not in row, name
        assert row["cpu"] in {"yes", "no"} and row["gpu"] in {"yes", "no"}, name
        assert row["autograd"] == ("yes" if name in tape else "no"), name
        suite = row["validation_suite"]
        if suite != "pending":
            path = f"{suite}.py" if suite.startswith("python/") else f"mojo/{suite}_test.mojo"
            assert (ROOT / "test" / path).is_file(), name
    check_gradients(tape)
    print(f"Checked {len(rows)} operations")


if __name__ == "__main__":
    check()
