"""Generate positional SIMD callback tests for every supported tuple arity."""

from pathlib import Path
import subprocess


def _case(n: int, m: int, inplace: bool) -> str:
    # Distinct weighted tensor lanes and scalars expose permuted inputs and
    # mask errors. The last few elements exercise the scalar tail.
    prefix = f"t{n}_{int(inplace)}_"
    args = []
    lines = []
    offset = slope = 0
    for i in range(n):
        if i >= (m if inplace else 1) and i % 2:
            args.append(f"{i + 2}.0")
            offset += (i + 2) * (i + 1)
        else:
            arg = f"{prefix}{i}"
            args.append(arg)
            lines.append(f"    var {arg} = Tensor[F].zeros([37], Device.cpu())")
            lines.append(
                f"    for q in range(37):\n        {arg}.store(q, Float32({i + 1}+q))"
            )
            offset += (i + 1) ** 2
            slope += i + 1
    call = "map_" if inplace else f"var r{n} = map"
    lines.append(f"    {call}[op{n}]({', '.join(args)})")
    for i in range(m):
        out = args[i] if inplace else f"r{n}[{i}]"
        lines.append("    for q in range(37):")
        lines.append(
            f"        assert_equal({out}.load(q), Float32({offset + i + 1}+q*{slope}))"
        )
    return "\n".join(lines)


def check_matrix(destination: Path) -> None:
    # Compile one group at a time to bound peak compiler memory.
    for m in (2, 3, 4):
        code = [
            "from ember import Tensor, Device",
            "from ember.ops import map, map_",
            "from std.testing import assert_equal",
            "comptime F = DType.float32",
        ]
        tests = []
        types = ", ".join(["SIMD[F, w]"] * m)
        results = ", ".join(f"s+{i + 1}" for i in range(m))
        for n in range(1, 13):
            params = ", ".join(f"x{i}: SIMD[F, w]" for i in range(n))
            terms = " + ".join(f"x{i}*{i + 1}" for i in range(n))
            code.append(f"def op{n}[w: Int]({params}) -> Tuple[{types}]:")
            code.append(f"    var s = {terms}\n    return {results}")
            tests.append(_case(n, m, False))
            if n >= m:
                tests.append(_case(n, m, True))
        source = destination / f"matrix{m}.mojo"
        source.write_text(
            "\n".join([*code, "def main() raises:", *tests, ""]), encoding="utf-8"
        )
        subprocess.run(
            ["mojo", "run", source, "-I", destination], cwd=destination, check=True
        )
        print(f"Passed {len(tests)} cases with {m} outputs")
