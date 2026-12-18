"""Invoke the selected Mojo compiler with its matching Ember include root."""

import subprocess
import sys

from ember_backend import select


def main() -> int:
    args = sys.argv[1:]
    usage = "usage: ember-build include | {build,run} [MOJO_OPTIONS] FILE [ARGS...]"
    if args in (["--help"], ["-h"]):
        print(usage)
        return 0
    if args != ["include"] and (not args or args[0] not in {"build", "run"}):
        print(usage, file=sys.stderr)
        return 2
    try:
        selected = select()
        if args == ["include"]:
            print(selected.root)
            return 0
        command = [args[0], "-I", str(selected.root), *args[1:]]
        if selected.driver is not None:
            return subprocess.run([selected.driver, *command]).returncode
        from mojo.run import subprocess_run_mojo

        return subprocess_run_mojo(command).returncode
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        print(f"ember-build: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
