"""Stage an isolated Ember source package for the experimental map compiler."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from gen_map_outputs import BEGIN, END, PATH, block, squeezed

ROOT = PATH.parents[2]


def stage(output: Path) -> None:
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new directory, {output} already exists")
    if output.resolve().is_relative_to(ROOT):
        raise ValueError("Choose an output directory outside this checkout")
    text = PATH.read_text(encoding="utf-8")
    start = text.index(BEGIN)
    end = text.index(END, start) + len(END)
    if squeezed(text[start:end]) != squeezed(block()):
        raise ValueError("Stock overloads are stale, check scripts/gen_map_outputs.py")
    sys.path.insert(0, str(ROOT / "python"))
    from ember_backend import stage as stage_mojo

    stage_mojo(output)
    # Mirror the wheel's Python overlay in this copy only.
    shutil.copytree(
        ROOT / "python/ember",
        output / "ember",
        ignore=shutil.ignore_patterns("__*cache__", "*.pyc", "*.so"),
        dirs_exist_ok=True,
    )
    for module in ("ember_backend.py", "ember_build.py"):
        shutil.copy2(ROOT / "python" / module, output / module)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory outside checkout"
    )
    args = parser.parse_args()
    try:
        stage(args.output)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        parser.error(str(error))
    print(f"Staged experimental Ember in {args.output.resolve()}")


if __name__ == "__main__":
    main()
