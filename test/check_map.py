"""Exercise the same public map calls under stock Mojo and the opt-in SDK."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
STAGE = ROOT / "scripts/stage_generic_map.py"
CLI = ROOT / "python/ember_build.py"
SUITE = """\
from test.mojo.map_test import map_test

def main() raises:
    map_test()
"""


def reject_stage(destination: Path, reason: str) -> None:
    p = subprocess.run(
        [sys.executable, STAGE, "--output", destination],
        capture_output=True,
        text=True,
        timeout=90,
    )
    if p.returncode != 2 or reason not in p.stderr:
        raise AssertionError(f"Expected staging failure ({reason}): {p.stderr}")


def check_invalid(root: Path, name: str, inputs: int, outputs: int, call: str) -> None:
    args = ", ".join(f"x{i}: SIMD[F, w]" for i in range(inputs))
    types = ", ".join(["SIMD[F, w]"] * outputs)
    results = ", ".join(["x0"] * outputs)
    source = root / f"{name}.mojo"
    source.write_text(
        f"""\
from ember import Tensor
from ember.ops import map, map_
comptime F = DType.float32

def op[w: Int]({args}) -> Tuple[{types}]:
    return {results}

def main() raises:
    var a = Tensor[F]([3])
    var b = Tensor[F]([3])
    var c = Tensor[DType.float64]([3])
    {call}
""",
        encoding="utf-8",
    )
    p = subprocess.run(
        ["mojo", "build", source, "-I", root, "-o", root / name],
        capture_output=True,
        text=True,
        timeout=90,
        cwd=root,
    )
    if (
        p.returncode != 1
        or name + ".mojo:" not in p.stderr
        or not any(
            reason in p.stderr
            for reason in ("no matching function", "aliasing values", "comptime assert")
        )
    ):
        raise AssertionError(f"Expected compiler diagnostic for {name}: {p.stderr}")
    print(f"Rejected {name}")


def check(root: Path, generic: bool, matrix: bool) -> None:
    destination = root / "pkg"
    include = Path(
        subprocess.check_output(
            [sys.executable, CLI, "include"], cwd=root, text=True
        ).strip()
    )
    selected = (include / "ember/ops/map.mojo").read_bytes()
    if (b"# --- Ember generic map ---" in selected) != generic:
        raise AssertionError(f"Unexpected map selection in {include}")
    root.joinpath("sentinel").write_text("protected")
    reject_stage(root, "already exists")
    if (root / "sentinel").read_text() != "protected" or (root / "ember").exists():
        raise AssertionError("Staging modified an existing directory")
    if generic:
        subprocess.run([sys.executable, STAGE, "--output", destination], check=True)
    else:
        reject_stage(destination, "Activate a supported Mojo SDK")
        if destination.exists():
            raise AssertionError("Stock compiler created generic sources")
        shutil.copytree(ROOT / "ember", destination / "ember")
    if (destination / "ember/ops/map.mojo").read_bytes() != selected:
        raise AssertionError("CLI and staged map implementations differ")
    # Keep both the entry point and imports outside the checkout. A sibling
    # stock ember/ directory can otherwise silently hide the staged package.
    shutil.copytree(
        ROOT / "test", destination / "test", ignore=shutil.ignore_patterns("__*cache__")
    )
    source = root / "suite.mojo"
    source.write_text(SUITE, encoding="utf-8")
    subprocess.run(
        [sys.executable, CLI, "run", "-I", destination, source], cwd=root, check=True
    )
    check_invalid(destination, "arity", 3, 2, "_ = map[op](a, b)")
    check_invalid(destination, "five_outputs", 2, 5, "_ = map[op](a, b)")
    check_invalid(destination, "mixed_outputs", 2, 2, "map_[op](a, c)")
    check_invalid(destination, "mixed_input", 2, 2, "_ = map[op](a, c)")
    check_invalid(destination, "scalar_output", 2, 2, "map_[op](a, 1.0)")
    check_invalid(destination, "same_mutable", 2, 2, "map_[op](a, a)")
    check_invalid(
        destination, "thirteen_inputs", 13, 2, "_ = map[op](" + "a, " * 12 + "b)"
    )
    if matrix:
        from map_matrix import check_matrix

        check_matrix(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--generic", action="store_true", help="expect the activated generic map SDK"
    )
    parser.add_argument(
        "--matrix", action="store_true", help="check all 66 multi-output arities"
    )
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        check(Path(work), args.generic, args.matrix)
