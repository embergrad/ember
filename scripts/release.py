#!/usr/bin/env python3
"""Make a release commit and tag, and write CHANGELOG.md from the git history.

Usage:
    make release                               # interactive: overview, prompt, confirm
    python scripts/release.py                  # the same
    python scripts/release.py 0.3.0            # release v0.3.0
    python scripts/release.py 0.3.0 --dry-run  # show what would happen
    python scripts/release.py --changelog      # only rewrite CHANGELOG.md
    python scripts/release.py --notes 0.3.0    # notes of v0.3.0, for gh release

A release:

1. checks that the working tree is clean, that HEAD contains origin/master,
   and that the version is new and higher than the last `v*` tag,
2. writes the version into pyproject.toml and uv.lock,
3. writes CHANGELOG.md: the commits since the last tag go under the new
   version, the older commits under their own versions,
4. makes the commit `v<version>` and the annotated tag `v<version>`.

It does not push. Push the commit and the tag together, so that both arrive
or neither does:

    git push --atomic origin master v<version>

CHANGELOG.md is generated: each version lists the commit subjects between its
tag and the tag before it. Merge commits and release commits are left out.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"
LOCKFILE = ROOT / "uv.lock"
BRANCH = "master"

# PEP 440 subset: 1.2.3, 1.2.3a1, 1.2.3b2, 1.2.3rc1
VERSION_RE = re.compile(r"^(\d+)\.(\d+)\.(\d+)(?:(a|b|rc)(\d+))?$")
# Subject of a release commit, e.g. "v0.3.0".
RELEASE_SUBJECT_RE = re.compile(r"^v\d+\.\d+\.\d+(?:(?:a|b|rc)\d+)?$")


class ReleaseError(Exception):
    pass


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def git(*args: str, check: bool = True) -> str:
    result = subprocess.run(
        ["git", *args],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    if check and result.returncode != 0:
        raise ReleaseError(f"git {' '.join(args)} failed:\n{result.stderr.strip()}")
    return result.stdout.strip()


def version_key(version: str) -> tuple:
    m = VERSION_RE.match(version)
    if not m:
        raise ReleaseError(
            f"'{version}' is not a valid version. Use X.Y.Z, or X.Y.ZaN / bN / rcN."
        )
    major, minor, patch, pre, num = m.groups()
    # A final release sorts after its pre-releases.
    pre_key = (3, 0) if pre is None else ({"a": 0, "b": 1, "rc": 2}[pre], int(num))
    return (int(major), int(minor), int(patch), *pre_key)


def release_tags() -> list[str]:
    """`v*` tags with a valid version, newest first."""
    tags = [t for t in git("tag", "--list", "v*").splitlines() if t]
    valid = [t for t in tags if VERSION_RE.match(t[1:])]
    return sorted(valid, key=lambda t: version_key(t[1:]), reverse=True)


def repo_url() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r'^Source\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1).rstrip("/") if m else ""


def commits(rev_range: str) -> list[tuple[str, str]]:
    """(hash, subject) of the non-merge, non-release commits in a range."""
    out = git("log", "--no-merges", "--format=%H%x1f%s", rev_range)
    result = []
    for line in out.splitlines():
        sha, subject = line.split("\x1f", 1)
        if not RELEASE_SUBJECT_RE.match(subject.strip()):
            result.append((sha, subject.strip()))
    return result


# --------------------------------------------------------------------------- #
# Changelog
# --------------------------------------------------------------------------- #


def section(
    title: str, items: list[tuple[str, str]], url: str, empty: str = "No changes."
) -> str:
    lines = [f"## {title}", ""]
    if not items:
        lines.append(f"{empty}")
    for sha, subject in items:
        link = f"[{sha[:7]}]({url}/commit/{sha})" if url else sha[:7]
        lines.append(f"- {subject} ({link})")
    return "\n".join(lines) + "\n"


def version_title(version: str, date: str, url: str) -> str:
    name = f"[{version}]({url}/releases/tag/v{version})" if url else version
    return f"{name} - {date}"


def build_changelog(new_version: str | None = None) -> tuple[str, str]:
    """Return (the full changelog, the section of `new_version` or '')."""
    url = repo_url()
    tags = release_tags()
    head_range = f"{tags[0]}..HEAD" if tags else "HEAD"
    pending = commits(head_range)

    parts = [
        "# Changelog\n",
        (
            "All changes to Ember, by version. `scripts/release.py` writes this "
            "file from the git history. Do not edit it by hand.\n"
        ),
    ]
    new_section = ""
    if new_version is None:
        parts.append(
            section(
                "Unreleased", pending, url, empty="No changes since the last release."
            )
        )
    else:
        today = datetime.date.today().isoformat()
        new_section = section(version_title(new_version, today, url), pending, url)
        parts.append(new_section)

    for i, tag in enumerate(tags):
        older = tags[i + 1] if i + 1 < len(tags) else None
        rev_range = f"{older}..{tag}" if older else tag
        date = git("log", "-1", "--format=%ad", "--date=short", tag)
        parts.append(
            section(version_title(tag[1:], date, url), commits(rev_range), url)
        )

    return "\n".join(parts), new_section


def release_notes(version: str) -> str:
    """The notes of a tagged release, without the heading (for GitHub)."""
    tag = f"v{version}"
    tags = release_tags()
    if tag not in tags:
        raise ReleaseError(f"There is no release tag {tag}.")
    i = tags.index(tag)
    older = tags[i + 1] if i + 1 < len(tags) else None
    items = commits(f"{older}..{tag}" if older else tag)
    text = section("", items, repo_url())
    return text.split("\n", 2)[2]  # drop the "## " heading and the blank line


def github_release_command(version: str) -> str:
    """A shell command that makes the GitHub release of a tagged version."""
    tag = f"v{version}"
    pre = " --prerelease" if VERSION_RE.match(version).group(4) else ""
    return (
        f"python3 scripts/release.py --notes {version} |\n"
        f'        gh release create {tag} --verify-tag --title "Ember {tag}"'
        f" --notes-file -{pre} \\\n"
        f"        dist/ember_mojo-{version}-*.whl dist/ember_mojo-{version}.tar.gz"
    )


# --------------------------------------------------------------------------- #
# Release
# --------------------------------------------------------------------------- #


def check_can_release(version: str) -> None:
    check_repo_state()
    check_version(version)


def check_version(version: str) -> None:
    """The version is valid, new, and higher than the last release."""
    version_key(version)  # validates the format
    tag = f"v{version}"
    if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}", check=False):
        raise ReleaseError(f"The tag {tag} exists already.")
    tags = release_tags()
    if tags and version_key(version) <= version_key(tags[0][1:]):
        raise ReleaseError(
            f"{version} is not higher than the last release {tags[0][1:]}."
        )


def check_repo_state() -> None:
    """The repository is in a state from which a release can be pushed."""
    branch = git("branch", "--show-current")
    if branch != BRANCH:
        raise ReleaseError(
            f"Releases are made on {BRANCH}, but the current branch is '{branch}'."
        )

    if git("status", "--porcelain", "--untracked-files=no"):
        raise ReleaseError(
            "The working tree has uncommitted changes. Commit or stash them first."
        )

    tags = release_tags()
    upstream = f"origin/{BRANCH}"
    if git("rev-parse", "-q", "--verify", upstream, check=False):
        is_ancestor = (
            subprocess.run(
                ["git", "merge-base", "--is-ancestor", upstream, "HEAD"],
                check=False,
                cwd=ROOT,
            ).returncode
            == 0
        )
        if not is_ancestor:
            raise ReleaseError(
                f"HEAD does not contain {upstream}. Pull first, else the push will fail."
            )

    if not commits(f"{tags[0]}..HEAD" if tags else "HEAD"):
        raise ReleaseError("There are no commits since the last release.")


def set_version(version: str) -> None:
    lines = PYPROJECT.read_text(encoding="utf-8").splitlines(keepends=True)
    table = None
    for i, line in enumerate(lines):
        header = re.match(r"^\[([^\[\]]+)\]\s*$", line)
        if header:
            table = header.group(1).strip()
        elif table == "project" and re.match(r'^version\s*=\s*"[^"]*"', line):
            lines[i] = f'version = "{version}"\n'
            break
    else:
        raise ReleaseError(
            "Cannot find the version in the [project] table of pyproject.toml."
        )
    PYPROJECT.write_text("".join(lines), encoding="utf-8", newline="\n")

    # uv.lock records the project version; `uv lock` updates it.
    try:
        result = subprocess.run(["uv", "lock", "--quiet"], check=False, cwd=ROOT)
    except FileNotFoundError:
        raise ReleaseError(
            "uv is not installed or not on the PATH; it updates uv.lock."
        ) from None
    if result.returncode != 0:
        raise ReleaseError("`uv lock` failed.")


def release(version: str, dry_run: bool) -> None:
    check_can_release(version)
    tag = f"v{version}"
    changelog, notes = build_changelog(new_version=version)

    if dry_run:
        print(
            f"Dry run. A release would make the commit and the tag {tag} with these notes:\n"
        )
        print(notes)
        return

    files = [PYPROJECT, LOCKFILE, CHANGELOG]
    try:
        set_version(version)
        CHANGELOG.write_text(changelog, encoding="utf-8", newline="\n")
        git("add", *(str(f.relative_to(ROOT)) for f in files))
        git("commit", "--quiet", "-m", tag)
    except ReleaseError:
        # Put the tracked files back, so a failed release leaves no changes.
        for f in files:
            name = str(f.relative_to(ROOT))
            if git("ls-files", name):
                git("reset", "--quiet", "--", name, check=False)
                git("checkout", "--", name, check=False)
        raise

    git("tag", "--annotate", tag, "--message", f"{tag}\n\n{notes}")
    print(f"Made the commit and the tag {tag}:\n")
    print(notes)
    print("Push both together:\n")
    print(f"    git push --atomic origin {BRANCH} {tag}\n")
    print("To undo before the push:\n")
    print(f"    git tag -d {tag} && git reset --hard HEAD~1\n")
    print("After the push, the python-package workflow tests the wheel, publishes")
    print(f"it to PyPI and creates the GitHub release {tag} with these notes, the")
    print("wheel and the sdist. Follow it with:\n")
    print(
        "    gh run watch --exit-status $(gh run list --workflow python-package.yml"
        f" --branch {tag} --limit 1 --json databaseId --jq '.[0].databaseId')\n"
    )
    print("If the GitHub release is missing, make it by hand. This needs gh and")
    print(f"the files that `make wheel` builds for {version}:\n")
    print(f"    make wheel && {github_release_command(version)}")


# --------------------------------------------------------------------------- #
# Interactive mode (make release)
# --------------------------------------------------------------------------- #


def suggestions(last: str | None) -> dict[str, str]:
    """Next versions after the last release, by kind of change."""
    if last is None:
        return {"patch": "0.0.1", "minor": "0.1.0", "major": "1.0.0"}
    major, minor, patch, pre, _ = VERSION_RE.match(last).groups()
    major, minor, patch = int(major), int(minor), int(patch)
    result = {}
    if pre:  # after a pre-release, the next step is usually the final version
        result["final"] = f"{major}.{minor}.{patch}"
    result["patch"] = f"{major}.{minor}.{patch + (0 if pre else 1)}"
    result["minor"] = f"{major}.{minor + 1}.0"
    result["major"] = f"{major + 1}.0.0"
    return result


def overview() -> str | None:
    """Print all releases and the unreleased commits. Return the last version."""
    tags = release_tags()
    pending = commits(f"{tags[0]}..HEAD" if tags else "HEAD")
    print("\nReleases (newest first)\n")
    print(f"  {'Version':<14}{'Date':<13}Commits")
    print(f"  {'-' * 13} {'-' * 12} -------")
    print(f"  {'Unreleased':<14}{'':<13}{len(pending)}")
    for i, tag in enumerate(tags):
        older = tags[i + 1] if i + 1 < len(tags) else None
        count = len(commits(f"{older}..{tag}" if older else tag))
        date = git("log", "-1", "--format=%ad", "--date=short", tag)
        print(f"  {tag[1:]:<14}{date:<13}{count}")
    if not tags:
        print("  (no releases yet)")

    shown = 15
    print(f"\nUnreleased commits ({len(pending)}):\n")
    for _, subject in pending[:shown]:
        print(f"  - {subject}")
    if len(pending) > shown:
        print(f"  ... and {len(pending) - shown} more")
    return tags[0][1:] if tags else None


def ask(prompt: str) -> str:
    try:
        return input(prompt).strip()
    except EOFError:
        return ""


def interactive() -> None:
    if not sys.stdin.isatty():
        raise ReleaseError("Interactive mode needs a terminal. Use: release.py VERSION")
    last = overview()
    check_repo_state()  # after the overview, so it shows even if the tree is dirty

    options = suggestions(last)
    print(f"\nLast release: {last or 'none'}")
    print("Suggestions:  " + ", ".join(f"{k} {v}" for k, v in options.items()))

    while True:
        answer = ask("\nNew version (a number or a suggestion name, empty to cancel): ")
        if not answer:
            print("Cancelled. Nothing changed.")
            return
        version = options.get(answer.lower(), answer.removeprefix("v"))
        try:
            check_version(version)
        except ReleaseError as e:
            print(f"  {e}")
            continue
        break

    tag = f"v{version}"
    _, notes = build_changelog(new_version=version)
    print(f"\nRelease notes for {tag}:\n")
    print(notes)
    confirm = ask(f"Make the commit {tag} and the tag {tag}? [y/N] ")
    if confirm.lower() not in ("y", "yes"):
        print("Cancelled. Nothing changed.")
        return
    release(version, dry_run=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("version", nargs="?", help="the new version, e.g. 0.3.0")
    parser.add_argument(
        "--dry-run", action="store_true", help="show the release, change nothing"
    )
    parser.add_argument(
        "--changelog",
        action="store_true",
        help="only rewrite CHANGELOG.md, with an Unreleased section",
    )
    parser.add_argument(
        "--notes",
        metavar="VERSION",
        help="print the notes of a tagged release, e.g. for gh release create",
    )
    args = parser.parse_args()

    try:
        if args.notes:
            print(release_notes(args.notes.removeprefix("v")), end="")
        elif args.changelog:
            CHANGELOG.write_text(build_changelog()[0], encoding="utf-8", newline="\n")
            print(f"Wrote {CHANGELOG.relative_to(ROOT)}")
        elif args.version:
            release(args.version.removeprefix("v"), args.dry_run)
        else:
            interactive()
    except KeyboardInterrupt:
        print("\nCancelled. Nothing changed.")
        return 1
    except ReleaseError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
