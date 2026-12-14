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
    print(f"Checked {len(rows)} operations")


if __name__ == "__main__":
    check()
