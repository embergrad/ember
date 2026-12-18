"""Stage an isolated Ember source package for the experimental map compiler."""

import argparse
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from gen_map_outputs import BEGIN, END, PATH, block, squeezed

ROOT = PATH.parents[2]
SDK = "1.2.0+ember.5.dev2"

# This inferred-only signature fails with a diagnostic on official 1.2.0.
# Never probe the explicit splat conversion that crashes that compiler.
PROBE = """\
comptime F = DType.float32
comptime Fn[n: Int, m: Int] = def[w: Int](
    *v: *TypeList.splat[Trait=Movable, n, SIMD[F, w]]()
) thin -> Tuple[*TypeList.splat[Trait=Movable, m, SIMD[F, w]]()]

def op[w: Int](x: SIMD[F, w], y: SIMD[F, w], z: SIMD[F, w]) -> Tuple[SIMD[F, w], SIMD[F, w]]:
    return x + y, y * z

def counts[n: Int, m: Int, //, f: Fn[n, m]]():
    print(n, m)

def main():
    counts[op]()
"""


def check_compiler() -> None:
    mojo = shutil.which("mojo")
    driver = os.environ.get("MODULAR_MOJO_MAX_DRIVER_PATH")
    if not mojo or not driver or not Path(mojo).samefile(driver):
        raise ValueError(
            f"Activate the {SDK} SDK first (CLI and Python driver must match)"
        )
    # A stock Python launcher configured as its own driver would recurse.
    # Invoke the selected path directly and let wrappers resolve their SDK.
    env = os.environ.copy()
    env.pop("MODULAR_MOJO_MAX_DRIVER_PATH")
    version = subprocess.check_output(
        [mojo, "--version"], text=True, timeout=15, env=env
    )
    if version.split()[:2] != ["Mojo", SDK]:
        raise ValueError(f"Expected Mojo {SDK}, found {version.strip()}")
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / "probe.mojo"
        source.write_text(PROBE, encoding="utf-8")
        counts = subprocess.check_output(
            [mojo, "run", str(source)], text=True, timeout=60, env=env
        )
        if counts.strip() != "3 2":
            raise ValueError("Compiler failed the two-count inference check")


def stage(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new directory, {output} already exists")
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside this checkout")
    check_compiler()
    text = PATH.read_text(encoding="utf-8")
    start = text.index(BEGIN)
    end = text.index(END, start) + len(END)
    if squeezed(text[start:end]) != squeezed(block()):
        raise ValueError("Stock overloads are stale, check scripts/gen_map_outputs.py")
    generic = (
        Path(__file__).with_name("map_generic.mojo.in").read_text(encoding="utf-8")
    )
    compiler = (ROOT / "python/ember/_compile.py").read_text(encoding="utf-8")
    adapter = '    adapter = f"_new{inputs}to{outputs}"'
    if compiler.splitlines().count(adapter) != 1:
        raise ValueError("Check the Python tuple adapter before staging")
    output.mkdir()
    package = output / "ember"
    ignore = shutil.ignore_patterns("__*cache__", "*.pyc", "*.so")
    shutil.copytree(ROOT / "ember", package, ignore=ignore)
    # Mirror the Python package overlay from pyproject.toml in this copy only.
    shutil.copytree(ROOT / "python/ember", package, ignore=ignore, dirs_exist_ok=True)
    preamble = text[:start].replace(
        "scripts/gen_map_outputs.py", "scripts/map_generic.mojo.in"
    )
    # Omit the stock generator's explanatory comment directly above BEGIN.
    preamble = re.sub(r"(?:^#.*\n)+\Z", "", preamble, flags=re.MULTILINE)
    (package / "ops/map.mojo").write_text(
        preamble + generic.rstrip() + text[end:], encoding="utf-8"
    )
    (package / "_compile.py").write_text(
        compiler.replace(adapter + "\n", '    adapter = "_new_outputs"\n'),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory outside checkout"
    )
    args = parser.parse_args()
    try:
        stage(args.output)
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(f"Staged experimental Ember in {args.output.resolve()}")


if __name__ == "__main__":
    main()
