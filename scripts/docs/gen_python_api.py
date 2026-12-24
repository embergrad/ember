"""Read Python signatures and reST fields without importing the native extension."""

import ast
import builtins
import copy
import re
from pathlib import Path

from python_exports import python_exports


def parse_doc(text: str, parameters: dict[str, str]) -> dict:
    """Translate Ember's reST field lists to the same sections as mojo doc."""
    prose = []
    fields = {}
    current = None
    for line in text.splitlines():
        match = re.fullmatch(r":(\w+)(?: ([\w.]+))?:\s*(.*)", line)
        if match:
            kind, name, value = match.groups()
            if kind in ("param", "type"):
                if name not in parameters:
                    raise ValueError(f"unknown parameter {name}")
            elif not (
                kind == "raises" and name or kind in ("return", "rtype") and not name
            ):
                raise ValueError(f"invalid field {line}")
            current = kind, name
            if current in fields:
                raise ValueError(f"duplicate field {line}")
            fields[current] = value
        elif current is None:
            prose.append(line)
        elif line.strip():
            if not line.startswith(" "):
                raise ValueError(f"expected an indented continuation: {line}")
            fields[current] += " " + line.strip()
    if any(not value.strip() for value in fields.values()):
        raise ValueError("empty docstring field")
    args = []
    if any(kind in ("param", "type") for kind, _ in fields):
        for name, annotation in parameters.items():
            if ("param", name) not in fields:
                raise ValueError(f"missing :param {name}:")
            args.append(
                dict(
                    name=name,
                    type=fields.get(("type", name), annotation),
                    description=fields["param", name],
                )
            )
    summary, _, description = "\n".join(prose).strip().partition("\n\n")
    return dict(
        summary=summary,
        description=description,
        args=args,
        returns={
            "type": fields.get(("rtype", None)),
            "doc": fields.get(("return", None)),
        },
        raisesDoc="\n".join(
            f"- `{name}`: {value}"
            for (key, name), value in fields.items()
            if key == "raises"
        ),
    )


def callable_doc(name, node, fn):
    params = {}
    result = ""
    if fn:
        args = copy.copy(fn.args)
        if args.args and args.args[0].arg in ("self", "cls"):
            args.args = args.args[1:]
        for arg in [
            *args.posonlyargs,
            *args.args,
            args.vararg,
            *args.kwonlyargs,
            args.kwarg,
        ]:
            if arg:
                params[arg.arg] = ast.unparse(arg.annotation) if arg.annotation else ""
        arguments = ast.unparse(args)
        if fn.returns and fn.name != "__init__":
            result = ast.unparse(fn.returns)
    else:
        fields = [a for a in node.body if isinstance(a, ast.AnnAssign)]
        arguments = ", ".join(map(ast.unparse, fields))
        params = {a.target.id: ast.unparse(a.annotation) for a in fields}
    if fn and any(ast.unparse(d) == "property" for d in fn.decorator_list):
        signature = name + (f": {result}" if result else "") + "  # property"
    else:
        signature = f"{name}({arguments})" + (f" -> {result}" if result else "")
    text = ast.get_docstring(node)
    if not text:
        raise ValueError(f"no docstring for {name}")
    try:
        entry = parse_doc(text, params)
    except ValueError as error:
        raise ValueError(f"{name}: {error}") from error
    if entry["returns"]["doc"] and not entry["returns"]["type"]:
        entry["returns"]["type"] = result
    return dict(entry, signature=signature, name=node.name)


def methods(cls, defs):
    for node in cls.body:
        if not isinstance(node, ast.FunctionDef) or node.name in (
            "__init__",
            "__repr__",
        ):
            continue
        if node.name.startswith("_") and not node.name.endswith("__"):
            continue
        if any(ast.unparse(d) == f"{node.name}.setter" for d in node.decorator_list):
            continue
        yield node
    for base in cls.bases:
        name = ast.unparse(base)
        if not hasattr(builtins, name):
            yield from methods(defs[name], defs)


class Source:
    def __init__(self, package: Path):
        self.exports = python_exports(lambda path: (package / path).read_text()) - {
            "__version__"
        }
        self.defs = {}
        self.files = {}
        for path in sorted(package.rglob("*.py")):
            for node in ast.parse(path.read_text()).body:
                if isinstance(node, (ast.ClassDef, ast.FunctionDef)):
                    self.defs[node.name] = node
                    self.files[node.name] = path.relative_to(package)

    def entry(self, path):
        name = path.split(".")[-1]
        node = self.defs[name]
        source = f"python/ember/{self.files[name]}#L{node.lineno}"
        if isinstance(node, ast.FunctionDef):
            return dict(callable_doc(f"ember.{path}", node, node), source=source)
        init = next(
            (
                f
                for f in node.body
                if isinstance(f, ast.FunctionDef) and f.name == "__init__"
            ),
            None,
        )
        obj = callable_doc(f"class ember.{path}", node, init)
        attrs = (
            dict.fromkeys(
                a.attr
                for a in ast.walk(init)
                if isinstance(a, ast.Attribute)
                and isinstance(a.ctx, ast.Store)
                and isinstance(a.value, ast.Name)
                and a.value.id == "self"
                and not a.attr.startswith("_")
            )
            if init
            else {}
        )
        obj["attributes"] = list(attrs)
        for base in node.bases:
            parent = ast.unparse(base)
            if not parent.startswith("_"):
                obj["base"] = parent
        # Prefer the nearest documented override, including inherited mixin methods.
        members = {}
        for f in methods(node, self.defs):
            if f.name not in members or not ast.get_docstring(members[f.name]):
                members[f.name] = f
        obj["functions"] = []
        for method in members.values():
            item = callable_doc(method.name, method, method)
            item["signature"] = item["signature"].replace("_LayoutType", name)
            obj["functions"].append(item)
        return dict(obj, source=source)
