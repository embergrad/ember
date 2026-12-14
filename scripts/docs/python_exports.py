"""Read the public Python API from a checkout or release without importing Mojo."""

import ast
from collections.abc import Callable


def python_exports(read: Callable[[str], str], prefix: str = "") -> set[str]:
    path = prefix.replace(".", "/") + "__init__.py"
    tree = ast.parse(read(path), filename=path)
    packages = set()
    names = None
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and not node.module:
            packages.update(alias.name for alias in node.names)
        if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "__all__":
            names = ast.literal_eval(node.value)
    if names is None:
        raise ValueError(f"{path} has no literal __all__")

    exports = set()
    for name in names:
        if name in packages:
            exports.update(python_exports(read, prefix + name + "."))
        else:
            exports.add(prefix + name)
    return exports
