#!/usr/bin/env python3
"""Generate the "Python bindings" page: binding coverage and release state.

Usage:
    mojo doc -o build/ember.json ember
    python scripts/docs/gen_bindings.py build/ember.json docs/python-bindings.md [--check]
    python scripts/docs/gen_bindings.py build/ember.json --check-only

The page shows
  - every public Mojo name (from `mojo doc`) and its Python binding, as
    python/bindings.toml records it: bound, planned, skipped, or untracked;
  - the Python names with no Mojo counterpart (`[python_only.<name>]` in
    bindings.toml), each with the reason it exists;
  - whether a binding is in the last release or only on master;
  - whether PyPI has the last release, and the unreleased commits that change
    the package, so you can see when a release is due.

With --check, problems (a "bound" name that ember.__all__ lacks, an entry for
a Mojo name that does not exist, a Python export with no entry, a Python-only
name without a reason) end the program with exit code 1, after the page is
written. With --check-only it
only checks: no page, no PyPI request. The pre-push hook uses this.
"""

import html
import json
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import tomllib

from python_exports import python_exports

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from release import ROOT, git, parse_version, release_tags, repo_url

PACKAGE = "ember-mojo"
BINDINGS = ROOT / "python" / "bindings.toml"
PY_PACKAGE = "python/ember"
# Changes here change what `pip install ember-mojo` gives you.
PACKAGE_PATHS = [
    "ember",
    "python/ember",
    "python/ember_backend.py",
    "python/ember_build.py",
    "scripts/map_generic.mojo.in",
    "pyproject.toml",
]
STATUSES = ("bound", "planned", "skip")
# The table of bindings.toml that lists Python names with no Mojo counterpart.
PYTHON_ONLY = "python_only"
# Packages with no stable API; nothing in them gets a binding.
INTERNAL_PACKAGES = {"kernels"}


@dataclass
class Row:
    mojo: str
    kind: str
    status: str  # released, master, planned, untracked, skip
    python: str = ""
    note: str = ""


# --------------------------------------------------------------------------- #
# Inputs
# --------------------------------------------------------------------------- #


def mojo_api(doc: dict) -> dict[str, str]:
    """Public names as they are imported (ember.<package>.<name>) -> kind."""
    kinds = {"functions": "function", "structs": "struct", "aliases": "alias"}
    kinds["traits"] = "trait"
    api = {}
    for package in doc["decl"].get("packages") or []:
        if package["name"] in INTERNAL_PACKAGES:
            continue
        for module in package.get("modules") or []:
            if module["name"].startswith("_") and module["name"] != "__init__":
                continue
            for key, kind in kinds.items():
                for item in module.get(key) or []:
                    if not item["name"].startswith("_"):
                        api[f"ember.{package['name']}.{item['name']}"] = kind
    return api


def pypi_versions() -> tuple[str | None, set[str]]:
    """(latest version, all versions) on PyPI; (None, set()) if unreachable."""
    url = f"https://pypi.org/pypi/{PACKAGE}/json"
    request = urllib.request.Request(url, headers={"User-Agent": "ember-docs"})
    try:
        with urllib.request.urlopen(request, timeout=15) as response:
            data = json.load(response)
    except (OSError, ValueError) as e:  # offline, no such project, bad JSON
        print(f"note: cannot read {url}: {e}", file=sys.stderr)
        return None, set()
    return data["info"]["version"], set(data.get("releases") or {})


def log(rev_range: str, *paths: str) -> list[tuple[str, str, str]]:
    """(sha, date, subject) of the non-merge commits in a range."""
    out = git(
        "log",
        "--no-merges",
        "--date=short",
        "--format=%H%x1f%ad%x1f%s",
        rev_range,
        "--",
        *paths,
    )
    commits = [tuple(line.split("\x1f", 2)) for line in out.splitlines() if line]
    return [c for c in commits if not (c[2].startswith("v") and c[2][1:2].isdigit())]


# --------------------------------------------------------------------------- #
# Page
# --------------------------------------------------------------------------- #

LABELS = {
    "released": ("Released", "released"),
    "master": ("On master, not released", "master"),
    "planned": ("Planned", "planned"),
    "untracked": ("Untracked", "untracked"),
    "skip": ("No binding", "skip"),
}


def chip(status: str) -> str:
    text, css = LABELS[status]
    return f'<span class="eb-chip eb-{css}">{text}</span>'


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ")


def progress_bar(counts: dict[str, int], total: int) -> list[str]:
    parts = []
    for status in ("released", "master", "planned", "untracked"):
        if counts[status]:
            pct = 100 * counts[status] / total
            text = LABELS[status][0]
            parts.append(
                f'<span class="eb-seg eb-{status}" style="width:{pct:.2f}%" '
                f'title="{html.escape(text)}: {counts[status]}"></span>'
            )
    return ['<div class="eb-bar">' + "".join(parts) + "</div>", ""]


def release_section(url: str) -> tuple[list[str], list[tuple[str, str, str]]]:
    tags = release_tags()
    last = tags[0] if tags else None
    latest, on_pypi = pypi_versions()
    head_range = f"{last}..HEAD" if last else "HEAD"
    pending = log(head_range)
    package_changes = log(head_range, *PACKAGE_PATHS)

    def commit_link(sha: str) -> str:
        return f"[`{sha[:7]}`]({url}/commit/{sha})" if url else f"`{sha[:7]}`"

    out = ["## Release", ""]
    # The tag v0.5.4-alpha.1 is the package (and PyPI) version 0.5.4a1.
    last_version = parse_version(last) if last else None
    if last and latest is not None and last_version.package not in on_pypi:
        out += [
            '!!! warning "The last release is not on PyPI"',
            "",
            (
                f"    The tag `{last}` exists, but PyPI has `{latest}`. Check the "
                "`python-package` run of the tag under *Actions*."
            ),
            "",
        ]
    elif package_changes:
        n = len(package_changes)
        out += [
            '!!! warning "PyPI is behind master"',
            "",
            (
                f"    {n} commit{'s' if n != 1 else ''} since "
                f"`{last or 'the start'}` change the package. Make a release with "
                "`make release` to publish them."
            ),
            "",
        ]
    elif latest is None:
        out += [
            '!!! info "PyPI could not be checked"',
            "",
            "    The page was built without access to PyPI.",
            "",
        ]
    elif last_version and last_version.prerelease:
        out += [
            '!!! success "PyPI is up to date"',
            "",
            (
                f"    `pip install {PACKAGE}=={last_version.package}` gives everything "
                f"that is on master. Plain `pip install {PACKAGE}` still selects the "
                "latest stable release."
            ),
            "",
        ]
    else:
        out += [
            '!!! success "PyPI is up to date"',
            "",
            f"    `pip install {PACKAGE}` gives everything that is on master.",
            "",
        ]

    last_text = "none"
    if last:
        date = git("log", "-1", "--format=%ad", "--date=short", last)
        link = f"[`{last}`]({url}/releases/tag/{last})" if url else f"`{last}`"
        last_text = f"{link}, {date}"
    pypi_text = (
        f"[`{latest}`](https://pypi.org/project/{PACKAGE}/{latest}/)"
        if latest
        else "unknown"
    )
    out += [
        "| | |",
        "| --- | --- |",
        f"| Last release | {last_text} |",
        f"| Latest on PyPI | {pypi_text} |",
        f"| Commits on master since then | {len(pending)} |",
        f"| ... that change the package | {len(package_changes)} |",
        "",
    ]
    if package_changes:
        out += ["Unreleased changes to the package:", ""]
        for sha, date, subject in package_changes:
            out.append(f"- {subject} ({commit_link(sha)}, {date})")
        out.append("")
    return out, package_changes


def build(doc_json: Path, offline: bool = False) -> tuple[str, list[str]]:
    api = mojo_api(json.loads(doc_json.read_text(encoding="utf-8")))
    entries = tomllib.loads(BINDINGS.read_text(encoding="utf-8"))
    python_only = entries.pop(PYTHON_ONLY, {})
    exports = python_exports(
        lambda path: (ROOT / PY_PACKAGE / path).read_text(encoding="utf-8")
    )
    tags = release_tags()
    released = set()
    if tags and git("show", f"{tags[0]}:{PY_PACKAGE}/__init__.py", check=False):
        released = python_exports(
            lambda path: git("show", f"{tags[0]}:{PY_PACKAGE}/{path}")
        )
    url = repo_url()

    problems = []
    rows = []
    bound_names = set()
    for name, kind in sorted(api.items()):
        entry = entries.get(name)
        if entry is None:
            rows.append(Row(name, kind, "untracked", note="Needs a decision."))
            continue
        status = entry.get("status")
        python = entry.get("python", "")
        note = entry.get("note", "")
        if status not in STATUSES:
            problems.append(f"`{name}`: unknown status `{status}`.")
            continue
        if status == "bound":
            bound_names.add(python)
            for alias in entry.get("aliases", []):
                bound_names.add(alias)
                if alias not in exports:
                    problems.append(f"Missing Python alias ember.{alias} for {name}.")
                state = "released" if alias in released else "on master"
                note = f"{note} Also available as `ember.{alias}` ({state}).".strip()
            if python not in exports:
                problems.append(
                    f"`{name}` is bound to `ember.{python}`, which `__all__` lacks."
                )
            status = "released" if python in released else "master"
        rows.append(Row(name, kind, status, python, note))

    for name in sorted(set(entries) - set(api)):
        problems.append(f"`{name}` is in bindings.toml but is no public Mojo name.")
    # Every Python name wraps a Mojo name, or is listed as Python-only with
    # the reason: Python gets no API of its own by accident.
    only_rows = []
    for name, entry in sorted(python_only.items()):
        note = entry.get("note", "").strip() if isinstance(entry, dict) else ""
        if not note:
            problems.append(
                f"`ember.{name}` is listed as Python-only without a `note` that "
                "says why it has no Mojo counterpart."
            )
        if name not in exports:
            problems.append(
                f"`ember.{name}` is listed as Python-only, but `__all__` lacks it."
            )
        if name in bound_names:
            problems.append(
                f"`ember.{name}` is listed as Python-only and bound to a Mojo name."
            )
        only_rows.append((name, "released" if name in released else "master", note))
    for name in sorted(exports - bound_names - set(python_only) - {"__version__"}):
        problems.append(
            f"`ember.{name}` is exported, but bindings.toml binds no Mojo name to "
            f"it and does not list it under `[{PYTHON_ONLY}.{name}]`."
        )

    counts = {s: sum(r.status == s for r in rows) for s in LABELS}
    bindable = len(rows) - counts["skip"]
    bound = counts["released"] + counts["master"]

    out = [
        "<!-- Generated by scripts/docs/gen_bindings.py. Do not edit. -->",
        "",
        "# Python bindings",
        "",
        (
            "Which parts of the Mojo library the Python package `ember-mojo` "
            "exposes, and whether PyPI has the latest of them. The documentation "
            "build writes this page from `mojo doc`, "
            f"[`python/bindings.toml`]({url}/blob/master/python/bindings.toml) "
            "and the git history, after every push to master and every release."
        ),
        "",
    ]
    if not offline:
        out += release_section(url)[0]

    out += ["## Coverage", ""]
    if bindable:
        out += progress_bar(counts, bindable)
    out += [
        (
            f"**{bound} of {bindable}** Mojo names that should have a binding have "
            f"one: {counts['released']} released, {counts['master']} only on "
            f"master. {counts['planned']} are planned, {counts['untracked']} are "
            f"untracked. {counts['skip']} get no binding."
        ),
        "",
        " ".join(chip(s) for s in LABELS),
        "",
        "| Mojo | Kind | Python | Status | Note |",
        "| --- | --- | --- | --- | --- |",
    ]
    order = list(LABELS)
    for r in sorted(rows, key=lambda r: (order.index(r.status), r.mojo)):
        python = f"`ember.{r.python}`" if r.python else ""
        out.append(
            f"| `{r.mojo}` | {r.kind} | {python} | {chip(r.status)} | {cell(r.note)} |"
        )
    out.append("")

    if only_rows:
        out += [
            "## Python only",
            "",
            (
                "Names of the Python package with no Mojo counterpart. The Mojo "
                "library stays the source of the API; a name is listed here only "
                "where a fast Python library needs logic that Mojo does not, and "
                "`python/bindings.toml` gives the reason."
            ),
            "",
            "| Python | Status | Why |",
            "| --- | --- | --- |",
        ]
        for name, status, note in only_rows:
            out.append(f"| `ember.{name}` | {chip(status)} | {cell(note)} |")
        out.append("")

    out += [
        "## Adding a binding",
        "",
        (
            "1. Wrap the Mojo function in `python/ember/_ext.mojo` and add a Python "
            "function to `python/ember/_api.py` (or `__init__.py`) and to `__all__` "
            "in the public package that exports it."
        ),
        (
            "2. Set the entry in `python/bindings.toml` to "
            '`status = "bound"` with `python = "<path relative to ember>"`.'
        ),
        "3. Add tests in `test/python/`, then release with `make release`.",
        "",
        (
            "A new public Mojo name appears here as untracked until "
            "`python/bindings.toml` has an entry for it."
        ),
        "",
        (
            "A Python name that wraps no Mojo name needs a table "
            "`[python_only.<name>]` with a `note` in `python/bindings.toml`. "
            "Without it the check fails."
        ),
        "",
    ]
    if problems:
        out += ['!!! failure "Problems"', ""]
        out += [f"    - {p}" for p in problems]
        out.append("")
    return "\n".join(out), problems


def main() -> int:
    flags = {"--check", "--check-only"}
    args = [a for a in sys.argv[1:] if a not in flags]
    if "--check-only" in sys.argv:  # the pre-push hook: no page, no network
        if len(args) != 1:
            print(__doc__, file=sys.stderr)
            return 2
        _, problems = build(Path(args[0]), offline=True)
        for p in problems:
            print(f"problem: {p}", file=sys.stderr)
        return 1 if problems else 0
    if len(args) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    page, problems = build(Path(args[0]))
    dest = Path(args[1])
    dest.write_text(page, encoding="utf-8", newline="\n")
    print(f"wrote {dest}")
    for p in problems:
        print(f"problem: {p}", file=sys.stderr)
    return 1 if problems and "--check" in sys.argv else 0


if __name__ == "__main__":
    sys.exit(main())
