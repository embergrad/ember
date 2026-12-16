#!/usr/bin/env python3
"""Generate the Python API reference page from the source of the package.

Usage:
    python scripts/docs/gen_python_api.py python/ember docs/reference/python.md [--check]

The page has every name of `ember.__all__` with its signature and docstring,
and for a class its attributes, properties, methods and operators. The script
reads the source with `ast` and does not import the package, so it needs no
compiled extension.

The names are grouped as the source groups them: a comment banner in
`_api.py` (`# ---- #`, a title line, `# ---- #`) starts a group.

With --check, a public name, method or property without a docstring ends the
program with exit code 1, after the page is written. A method that overrides
a documented method of its base class counts as documented.

Each heading has a fixed anchor: `relu` for a function, `class-relu` for a
class and `value-relu` for a member, so `relu` and `ReLU` do not collide.
"""

import ast
import inspect
import json
import re
import sys
from pathlib import Path

from python_exports import python_exports

# The group of the names that a module defines outside any banner.
MODULE_GROUPS = {
    "__init__": "Matrix products",
    "_compile": "Compiled formulas",
    "autograd/__init__": "Tape and values",
    "gpu/__init__": "GPU transfers, events and tuning",
    "data/__init__": "Training batches",
    "checkpoint/__init__": "Training checkpoints",
}
# The order of the modules on the page.
MODULES = [
    "__init__",
    "_api",
    "autograd/__init__",
    "_compile",
    "gpu/__init__",
    "data/__init__",
    "checkpoint/__init__",
]
SKIPPED_METHODS = {"__init__", "__repr__"}
WIDTH = 88


def const(node: ast.expr) -> str:
    """A default value as source text, with double-quoted strings."""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return json.dumps(node.value)
    return ast.unparse(node)


def one_arg(arg: ast.arg, default: ast.expr | None, prefix: str = "") -> str:
    text = prefix + arg.arg
    if arg.annotation is not None:
        text += ": " + ast.unparse(arg.annotation)
        if default is not None:
            text += " = " + const(default)
    elif default is not None:
        text += "=" + const(default)
    return text


def arguments(fn: ast.FunctionDef, drop_first: bool) -> list[str]:
    a = fn.args
    positional = a.posonlyargs + a.args
    defaults = [None] * (len(positional) - len(a.defaults)) + list(a.defaults)
    out = [one_arg(p, d) for p, d in zip(positional, defaults)]
    if drop_first and out:
        out = out[1:]
    if a.vararg is not None:
        out.append(one_arg(a.vararg, None, "*"))
    elif a.kwonlyargs:
        out.append("*")
    out += [one_arg(p, d) for p, d in zip(a.kwonlyargs, a.kw_defaults)]
    if a.kwarg is not None:
        out.append(one_arg(a.kwarg, None, "**"))
    return out


def signature(name: str, fn: ast.FunctionDef | None, drop_first: bool) -> str:
    args = arguments(fn, drop_first) if fn is not None else []
    returns = ""
    if fn is not None and fn.returns is not None and fn.name != "__init__":
        returns = " -> " + ast.unparse(fn.returns)
    line = f"{name}({', '.join(args)}){returns}"
    if len(line) <= WIDTH:
        return line
    body = "".join(f"    {a},\n" for a in args)
    return f"{name}(\n{body}){returns}"


def code(text: str) -> list[str]:
    return ["```python", text, "```", ""]


def doc(node: ast.AST) -> str:
    return inspect.cleandoc(ast.get_docstring(node, clean=False) or "")


def is_property(fn: ast.FunctionDef) -> bool:
    return any(ast.unparse(d) == "property" for d in fn.decorator_list)


def is_static(fn: ast.FunctionDef) -> bool:
    return any(ast.unparse(d) == "staticmethod" for d in fn.decorator_list)


def public_member(name: str) -> bool:
    if name in SKIPPED_METHODS:
        return False
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__"))


def attributes(cls: ast.ClassDef) -> list[str]:
    """The public names that `__init__` sets on `self`, in order."""
    init = next(
        (
            f
            for f in cls.body
            if isinstance(f, ast.FunctionDef) and f.name == "__init__"
        ),
        None,
    )
    out: list[str] = []
    for node in ast.walk(init) if init is not None else []:
        if not isinstance(node, (ast.Assign, ast.AnnAssign)):
            continue
        targets = node.targets if isinstance(node, ast.Assign) else [node.target]
        for t in targets:
            if (
                isinstance(t, ast.Attribute)
                and isinstance(t.value, ast.Name)
                and t.value.id == "self"
                and not t.attr.startswith("_")
                and t.attr not in out
            ):
                out.append(t.attr)
    return out


class Source:
    """The public definitions of the package, by name, and their groups."""

    def __init__(self, package: Path) -> None:
        self.defs: dict[str, ast.FunctionDef | ast.ClassDef] = {}
        self.group: dict[str, str] = {}
        self.groups: list[str] = []
        self.intro: dict[str, str] = {}
        self.summary = ""
        self.paths: dict[str, list[str]] = {}
        for path in sorted(
            python_exports(lambda f: (package / f).read_text(encoding="utf-8"))
        ):
            self.paths.setdefault(path.split(".")[-1], []).append(path)
        for module in MODULES:
            text = (package / f"{module}.py").read_text(encoding="utf-8")
            tree = ast.parse(text)
            # Inline public methods from private mixins in the classes that
            # expose them. Keep implementation-only base types out of the API.
            mixins = {
                n.name: n
                for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name.startswith("_")
            }
            for cls in tree.body:
                if isinstance(cls, ast.ClassDef):
                    for base in cls.bases.copy():
                        if parent := mixins.get(ast.unparse(base)):
                            cls.bases.remove(base)
                            cls.body.extend(parent.body)
            banners = [] if module in MODULE_GROUPS else self._banners(text)
            if module == "__init__":
                self.summary = doc(tree)
            for node in tree.body:
                if not isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    continue
                if node.name.startswith("_"):
                    continue
                before = [title for line, title in banners if line < node.lineno]
                group, _, intro = (
                    before[-1] if before else MODULE_GROUPS[module]
                ).partition(":")
                if intro.strip():
                    text_ = intro.strip()
                    self.intro[group] = text_[0].upper() + text_[1:] + "."
                self.defs[node.name] = node
                self.group[node.name] = group
                if group not in self.groups:
                    self.groups.append(group)

    @staticmethod
    def _banners(text: str) -> list[tuple[int, str]]:
        lines = text.split("\n")
        out = []
        for i in range(1, len(lines) - 1):
            rule = re.compile(r"# -{20,} #")
            if rule.fullmatch(lines[i - 1]) and rule.fullmatch(lines[i + 1]):
                title = lines[i].lstrip("# ").strip()
                out.append((i + 1, title))
        return out

    def inherited(self, cls: ast.ClassDef, method: str) -> ast.FunctionDef | None:
        """The documented method of that name in a base class, if any."""
        for base in cls.bases:
            parent = self.defs.get(ast.unparse(base))
            if not isinstance(parent, ast.ClassDef):
                continue
            for f in parent.body:
                if isinstance(f, ast.FunctionDef) and f.name == method and doc(f):
                    return f
            found = self.inherited(parent, method)
            if found is not None:
                return found
        return None


def anchor(name: str, cls: str = "") -> str:
    """The id of a heading: a function, a class (`cls` is "class") or a member."""
    # Markdown reads `__len__` in an id as bold text, so an operator loses its
    # underscores: `tape-len`.
    if name.startswith("__") and name.endswith("__"):
        name = name.strip("_")
    return f"{cls.lower()}-{name.lower()}" if cls else name.lower()


def top_anchor(src: "Source", name: str) -> str:
    is_class = isinstance(src.defs.get(name), ast.ClassDef)
    return anchor(name, "class" if is_class else "")


def function_md(
    src: Source, name: str, fn: ast.FunctionDef, missing: list[str]
) -> list[str]:
    out = [f"### `{name}` {{ #{anchor(name)} }}", ""]
    for path in src.paths[name]:
        out += code(signature(f"ember.{path}", fn, drop_first=False))
    if doc(fn):
        out += [doc(fn), ""]
    else:
        missing.append(name)
    return out


def member_md(cls: ast.ClassDef, fn: ast.FunctionDef) -> list[str]:
    name = f"{cls.name}.{fn.name}"
    out = [f"#### `{name}` {{ #{anchor(fn.name, cls.name)} }}", ""]
    if is_property(fn):
        kind = f": {ast.unparse(fn.returns)}" if fn.returns is not None else ""
        out += code(f"{name}{kind}  # a property")
    else:
        out += code(signature(name, fn, drop_first=not is_static(fn)))
    return [line.replace("_LayoutType", cls.name) for line in out] + [doc(fn), ""]


def class_md(src: Source, cls: ast.ClassDef, missing: list[str]) -> list[str]:
    init = next(
        (
            f
            for f in cls.body
            if isinstance(f, ast.FunctionDef) and f.name == "__init__"
        ),
        None,
    )
    out = [f"### `{cls.name}` {{ #{anchor(cls.name, 'class')} }}", ""]
    path = f"ember.{src.paths[cls.name][0]}"
    if init is None and any(
        isinstance(d, ast.Call) and ast.unparse(d.func) == "dataclass"
        for d in cls.decorator_list
    ):
        fields = [ast.unparse(a) for a in cls.body if isinstance(a, ast.AnnAssign)]
        out += code(f"{path}({', '.join(fields)})")
    else:
        out += code(signature(path, init, drop_first=True))
    bases = [ast.unparse(b) for b in cls.bases]
    if doc(cls):
        out += [doc(cls), ""]
    else:
        missing.append(cls.name)
    if bases:
        links = ", ".join(f"[`{b}`](#{anchor(b, 'class')})" for b in bases)
        out += [f"**Base class:** {links}", ""]
    attrs = attributes(cls)
    if attrs:
        out += ["**Attributes:** " + ", ".join(f"`{a}`" for a in attrs), ""]
    from_base: list[str] = []
    for f in cls.body:
        if not isinstance(f, ast.FunctionDef) or not public_member(f.name):
            continue
        # A writable property already has a single entry from its getter.
        if any(ast.unparse(d) == f"{f.name}.setter" for d in f.decorator_list):
            continue
        if doc(f):
            out += member_md(cls, f)
        elif src.inherited(cls, f.name) is not None:
            from_base.append(f.name)
        else:
            missing.append(f"{cls.name}.{f.name}")
    for base in bases:
        parent = src.defs.get(base)
        if not isinstance(parent, ast.ClassDef):
            continue
        names = [
            f.name
            for f in parent.body
            if isinstance(f, ast.FunctionDef) and public_member(f.name) and doc(f)
        ]
        own = {f.name for f in cls.body if isinstance(f, ast.FunctionDef) and doc(f)}
        links = ", ".join(f"[`{n}`](#{anchor(n, base)})" for n in names if n not in own)
        if links:
            out += [f"**Methods of `{base}`:** {links}", ""]
    return out


def page(src: Source, missing: list[str]) -> str:
    out = [
        "<!-- Generated by scripts/docs/gen_python_api.py from python/ember. Do not edit. -->",
        "",
        "# Python: `ember`",
        "",
        "The package `ember-mojo` gives the module `ember`. This page comes from the",
        "signatures and the docstrings in",
        "[`python/ember`](https://github.com/nico-byte/ember/tree/master/python/ember).",
        "[Use Ember from Python](../getting-started/python.md) is the guide.",
        "",
        src.summary,
        "",
    ]
    exported = [n for n in src.paths if n in src.defs]
    unknown = [n for n in src.paths if n not in src.defs and n != "__version__"]
    if unknown:
        raise SystemExit(f"gen_python_api: no definition for {', '.join(unknown)}")
    out += ["| Group | Names |", "| ----- | ----- |"]
    for group in src.groups:
        names = [n for n in src.defs if src.group[n] == group and n in exported]
        if names:
            links = ", ".join(
                f"[`{path}`](#{top_anchor(src, n)})"
                for n in names
                for path in src.paths[n]
            )
            slug = re.sub(r"[^\w\s-]", "", group.lower()).replace(" ", "-")
            out.append(f"| [{group}](#{slug}) | {links} |")
    out += [
        "",
        "`ember.__version__` is the version of the installed package, as a string.",
        "",
    ]
    for group in src.groups:
        names = [n for n in src.defs if src.group[n] == group and n in exported]
        if not names:
            continue
        out += [f"## {group}", ""]
        if group in src.intro:
            out += [src.intro[group], ""]
        for name in names:
            node = src.defs[name]
            if isinstance(node, ast.ClassDef):
                out += class_md(src, node, missing)
            else:
                out += function_md(src, name, node, missing)
    return "\n".join(out).rstrip() + "\n"


def main() -> None:
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    check = "--check" in sys.argv[1:]
    package, dest = Path(args[0]), Path(args[1])
    missing: list[str] = []
    text = page(Source(package), missing)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(text, encoding="utf-8")
    print(f"wrote {dest}")
    if check and missing:
        print("gen_python_api: no docstring for " + ", ".join(missing), file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
