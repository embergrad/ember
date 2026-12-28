#!/usr/bin/env python3
"""Make a release commit and tag, and write CHANGELOG.md from the git history.

Usage:
    make release                               # interactive: overview, prompt, confirm
    python scripts/release.py                  # the same
    python scripts/release.py 0.3.0            # release v0.3.0
    python scripts/release.py 0.3.0 --dry-run  # show what would happen
    python scripts/release.py 0.5.4-alpha.1    # pre-release v0.5.4-alpha.1, package 0.5.4a1
    python scripts/release.py --changelog      # only rewrite CHANGELOG.md
    python scripts/release.py --notes 0.3.0    # notes of v0.3.0, for gh release
    python scripts/release.py --check-tag v0.5.4-alpha.1   # tag vs pyproject.toml
    python scripts/release.py --prerelease v0.5.4-alpha.1  # prints true

A pre-release has two spellings: 0.5.4-alpha.1 (also -beta.N, -rc.N) for the
tag, the release commit, the changelog and GitHub, and the PEP 440 form 0.5.4a1
for pyproject.toml, uv.lock, the wheel, the sdist and PyPI. Either spelling is
accepted as input; tags always use the first.

A post-release such as 0.5.7.post1 republishes a release with new metadata or
docs and the same code. It is spelled the same way everywhere. It needs the tag of
its base version (v0.5.7), and the installed code, dependencies and packaging rules
must be the same as in that tag. This holds for .post2 and later too.

A release:

1. checks that the working tree is clean, that HEAD contains origin/master,
   and that the version is new in either spelling and higher than the last
   `v*` tag,
2. writes the package version into pyproject.toml and uv.lock,
3. writes CHANGELOG.md: the commits since the last tag go under the new
   version, the older commits under their own versions,
4. makes the commit `v<version>` and the annotated tag `v<version>`.

It does not push. Push the commit and the tag together, so that both arrive
or neither does:

    git push --atomic origin master v<version>

CHANGELOG.md is generated: each version lists the commit subjects between its
tag and the tag before it. Merge commits, release commits and the commits
listed in scripts/release-exclude.txt (full hashes, one per line, `#` starts a
comment) are left out.
"""

from __future__ import annotations

import argparse
import datetime
import re
import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
CHANGELOG = ROOT / "CHANGELOG.md"
LOCKFILE = ROOT / "uv.lock"
BRANCH = "master"
EXCLUDE = "scripts/release-exclude.txt"

# A release has two spellings. Git (tags, release commits, changelog, GitHub)
# uses 0.5.4 or 0.5.4-alpha.1; the package (pyproject.toml, uv.lock, wheel,
# sdist, PyPI) uses the PEP 440 form 0.5.4 or 0.5.4a1. Pre-release tags made
# before 0.5.4 would have used the PEP 440 form, so both parse.
_NUM = r"(0|[1-9]\d*)"
VERSION_RE = re.compile(
    rf"^{_NUM}\.{_NUM}\.{_NUM}"
    rf"(?:-(?P<word>alpha|beta|rc)\.(?P<wnum>[1-9]\d*)|(?P<pep>a|b|rc)(?P<pnum>[1-9]\d*)"
    r"|\.post(?P<post>[1-9]\d*))?$"
)
PRE_WORDS = {"a": "alpha", "b": "beta", "rc": "rc"}
PRE_ORDER = {"a": 0, "b": 1, "rc": 2}
# Subject of a release commit, e.g. "v0.3.0", "v0.5.4-alpha.1" or "v0.5.7.post1".
RELEASE_SUBJECT_RE = re.compile(
    r"^v\d+\.\d+\.\d+(?:-(?:alpha|beta|rc)\.\d+|(?:a|b|rc)\d+|\.post\d+)?$"
)


class ReleaseError(Exception):
    pass


class Version:
    """A release version, with its git and its package spelling."""

    def __init__(
        self, major: int, minor: int, patch: int, pre: str | None, num: int, post: int = 0
    ):
        self.major, self.minor, self.patch, self.pre, self.num = major, minor, patch, pre, num
        self.post = post

    @property
    def base(self) -> str:
        return f"{self.major}.{self.minor}.{self.patch}"

    @property
    def git(self) -> str:
        """0.5.4-alpha.1: tags, release commits, changelog, GitHub."""
        if self.post:
            return f"{self.base}.post{self.post}"
        return self.base + (f"-{PRE_WORDS[self.pre]}.{self.num}" if self.pre else "")

    @property
    def package(self) -> str:
        """0.5.4a1: pyproject.toml, uv.lock, wheel, sdist and PyPI."""
        if self.post:
            return f"{self.base}.post{self.post}"
        return self.base + (f"{self.pre}{self.num}" if self.pre else "")

    @property
    def tag(self) -> str:
        return f"v{self.git}"

    @property
    def prerelease(self) -> bool:
        return self.pre is not None

    @property
    def key(self) -> tuple:
        # A final release sorts after its pre-releases and before its post-releases.
        pre = (3, self.post) if self.pre is None else (PRE_ORDER[self.pre], self.num)
        return (self.major, self.minor, self.patch, *pre)

    def __repr__(self) -> str:
        return f"Version({self.git!r})"


def parse_version(text: str) -> Version:
    """Parse 0.5.4, 0.5.4-alpha.1 or 0.5.4a1, with or without a leading v."""
    m = VERSION_RE.match(text.removeprefix("v"))
    if not m:
        raise ReleaseError(
            f"'{text}' is not a valid version. Use X.Y.Z or X.Y.Z-alpha.N "
            "(also -beta.N, -rc.N; the package spelling X.Y.ZaN is accepted too) or X.Y.Z.postN."
        )
    major, minor, patch = (int(g) for g in m.group(1, 2, 3))
    if m.group("word"):
        pre = {v: k for k, v in PRE_WORDS.items()}[m.group("word")]
        return Version(major, minor, patch, pre, int(m.group("wnum")))
    if m.group("pep"):
        return Version(major, minor, patch, m.group("pep"), int(m.group("pnum")))
    return Version(major, minor, patch, None, 0, int(m.group("post") or 0))


def check_tag(tag: str, package_version: str) -> Version:
    """A release tag is spelled the git way and names the package version."""
    if not tag.startswith("v"):
        raise ReleaseError(f"The release tag {tag} must start with v.")
    version = parse_version(tag)
    if tag != version.tag:
        raise ReleaseError(f"The release tag {tag} must be spelled {version.tag}.")
    if version.package != package_version:
        raise ReleaseError(
            f"The tag {tag} is package version {version.package}, "
            f"but pyproject.toml says {package_version}."
        )
    return version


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
    return parse_version(version).key


def release_tags() -> list[str]:
    """`v*` tags with a valid version, newest first. Two tags for one version fail."""
    tags = [t for t in git("tag", "--list", "v*").splitlines() if t]
    seen: dict[tuple, str] = {}
    for tag in tags:
        if not VERSION_RE.match(tag[1:]):
            continue
        key = version_key(tag)
        if key in seen:
            raise ReleaseError(
                f"The tags {seen[key]} and {tag} name the same version. Keep one."
            )
        seen[key] = tag
    return sorted(seen.values(), key=version_key, reverse=True)


def find_tag(version: str) -> str:
    """The existing tag of a version given in either spelling."""
    key = version_key(version)
    for tag in release_tags():
        if version_key(tag) == key:
            return tag
    raise ReleaseError(f"There is no release tag for {version}.")


def repo_url() -> str:
    text = PYPROJECT.read_text(encoding="utf-8")
    m = re.search(r'^Source\s*=\s*"([^"]+)"', text, re.MULTILINE)
    return m.group(1).rstrip("/") if m else ""


def excluded_commits() -> set[str]:
    """Full hashes of the commits that the changelog and notes leave out."""
    path = ROOT / EXCLUDE
    if not path.exists():
        return set()
    result = set()
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        entry = line.split("#", 1)[0].strip()
        if not entry:
            continue
        if not re.fullmatch(r"[0-9a-f]{40}", entry):
            raise ReleaseError(f"{EXCLUDE}:{number}: expected a full commit hash, got {entry!r}.")
        result.add(entry)
    return result


def commits(rev_range: str) -> list[tuple[str, str]]:
    """(hash, subject) of the non-merge, non-release, non-excluded commits in a range."""
    out = git("log", "--no-merges", "--format=%H%x1f%s", rev_range)
    excluded = excluded_commits()
    result = []
    for line in out.splitlines():
        sha, subject = line.split("\x1f", 1)
        if sha not in excluded and not RELEASE_SUBJECT_RE.match(subject.strip()):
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


def page_text(version: str) -> str:
    """The release page for GitHub, which shows its own title and keeps every line break.

    '' if docs/project/release-<version>.md does not exist.
    """
    page = ROOT / f"docs/project/release-{version}.md"
    if not page.exists():
        return ""
    title, _, body = page.read_text(encoding="utf-8").partition("\n")
    if not title.startswith("# ") or not body.strip():
        raise ReleaseError(f"{page.name} needs a title line that starts with '# ' and a text.")
    # Join wrapped lines, except in code blocks and before headings, tables, lists and quotes.
    parts = re.split(r"(^```.*?^```$)", body.strip(), flags=re.MULTILINE | re.DOTALL)
    wrapped = re.compile(r"(?<=\S)\n *(?=\S)(?!#+ |\||[-*+] |\d+\. |>|```)")
    parts[::2] = [wrapped.sub(" ", part) for part in parts[::2]]
    return "".join(parts)


def release_notes(version: str) -> str:
    """The notes of a tagged release, without the heading (for GitHub).

    If docs/project/release-<version>.md exists, its text comes before the commit list.
    """
    tag = find_tag(version)
    tags = release_tags()
    i = tags.index(tag)
    older = tags[i + 1] if i + 1 < len(tags) else None
    items = commits(f"{older}..{tag}" if older else tag)
    text = section("", items, repo_url())
    notes = text.split("\n", 2)[2]  # drop the "## " heading and the blank line
    page = page_text(tag[1:])
    return f"{page}\n\n## All changes\n\n{notes}" if page else notes


def github_release_command(version: Version) -> str:
    """A shell command that makes the GitHub release of a tagged version."""
    tag, pkg = version.tag, version.package
    pre = " --prerelease" if version.prerelease else ""
    return (
        f"python3 scripts/release.py --notes {version.git} |\n"
        f'        gh release create {tag} --verify-tag --title "Ember {tag}"'
        f" --notes-file -{pre} \\\n"
        f"        dist/ember_mojo-{pkg}-*.whl dist/ember_mojo-{pkg}.tar.gz"
    )


# --------------------------------------------------------------------------- #
# Release
# --------------------------------------------------------------------------- #

# [project] fields that only describe the package. A post-release may change them.
DESCRIPTIVE = {
    "version", "description", "readme", "license", "license-files",
    "authors", "maintainers", "keywords", "classifiers", "urls",
}  # fmt: skip


def package_rules(rev: str) -> dict:
    """The parts of pyproject.toml at a commit that decide what gets installed."""
    config = tomllib.loads(git("show", f"{rev}:pyproject.toml"))
    rules = {f"project.{k}": v for k, v in config["project"].items() if k not in DESCRIPTIVE}
    rules["build-system"] = config["build-system"]
    rules["tool.hatch"] = config["tool"]["hatch"]
    return rules


def check_post_release(version: Version) -> None:
    """The base version is released, and HEAD installs the same code as its tag."""
    base = f"refs/tags/v{version.base}"
    if not git("rev-parse", "-q", "--verify", base, check=False):
        raise ReleaseError(
            f"{version.git} needs the release {version.base}, "
            f"but there is no tag v{version.base}."
        )
    old, new = package_rules(base), package_rules("HEAD")
    changed = [f"pyproject.toml: {k}" for k in sorted(old | new) if old.get(k) != new.get(k)]
    wheel = old["tool.hatch"]["build"]["targets"]["wheel"]
    # Hatchling leaves out files that .gitignore lists, hatch.toml overrides tool.hatch, and
    # .gitattributes sets the line endings of the packaged files.
    paths = [*wheel["packages"], *wheel["force-include"]]
    paths += [".gitignore", ".gitattributes", "hatch.toml"]
    changed += git("diff-tree", "-r", "--name-only", base, "HEAD", "--", *paths).splitlines()
    if changed:
        shown = "".join(f"\n  {name}" for name in changed[:10])
        more = f"\n  ... and {len(changed) - 10} more" if len(changed) > 10 else ""
        raise ReleaseError(
            f"{version.git} must install the same code as {version.base}, "
            f"but these differ from v{version.base}:{shown}{more}\n"
            "Release the changes as a new version."
        )


def check_can_release(version: str) -> Version:
    check_repo_state()
    return check_version(version)


def check_version(text: str) -> Version:
    """The version is valid, new in either spelling, and higher than the last release."""
    version = parse_version(text)
    for tag in {version.tag, f"v{version.package}"}:
        if git("rev-parse", "-q", "--verify", f"refs/tags/{tag}", check=False):
            raise ReleaseError(f"The tag {tag} exists already.")
    tags = release_tags()
    if tags and version.key <= version_key(tags[0]):
        raise ReleaseError(
            f"{version.git} is not higher than the last release {tags[0][1:]}."
        )
    if version.post:
        check_post_release(version)
    return version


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


def release(text: str, dry_run: bool) -> None:
    version = check_can_release(text)
    tag = version.tag
    changelog, notes = build_changelog(new_version=version.git)
    page = page_text(version.git)  # a page that GitHub cannot use stops the release here

    if dry_run:
        print(
            f"Dry run. A release would make the commit and the tag {tag}, set the "
            f"package version {version.package}"
            f"{' (a pre-release)' if version.prerelease else ''}, with these notes:\n"
        )
        print(f"{page}\n\n{notes}" if page else notes)
        return

    files = [PYPROJECT, LOCKFILE, CHANGELOG]
    try:
        set_version(version.package)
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
    print(f"the files that `make wheel` builds for {version.package}:\n")
    print(f"    make wheel && {github_release_command(version)}")


# --------------------------------------------------------------------------- #
# Interactive mode (make release)
# --------------------------------------------------------------------------- #


def suggestions(last: str | None) -> dict[str, str]:
    """Next versions after the last release, by kind of change."""
    if last is None:
        return {"patch": "0.0.1", "minor": "0.1.0", "major": "1.0.0"}
    v = parse_version(last)
    result = {}
    if v.prerelease:  # after a pre-release, the next step is usually the final version
        result["final"] = v.base
        result["next"] = Version(v.major, v.minor, v.patch, v.pre, v.num + 1).git
    else:
        result["patch"] = f"{v.major}.{v.minor}.{v.patch + 1}"
        result["alpha"] = f"{v.major}.{v.minor}.{v.patch + 1}-alpha.1"
    result["minor"] = f"{v.major}.{v.minor + 1}.0"
    result["major"] = f"{v.major + 1}.0.0"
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
        try:
            version = check_version(options.get(answer.lower(), answer))
        except ReleaseError as e:
            print(f"  {e}")
            continue
        break

    tag = version.tag
    _, notes = build_changelog(new_version=version.git)
    print(f"\nRelease notes for {tag} (package version {version.package}):\n")
    print(notes)
    confirm = ask(f"Make the commit {tag} and the tag {tag}? [y/N] ")
    if confirm.lower() not in ("y", "yes"):
        print("Cancelled. Nothing changed.")
        return
    release(version.git, dry_run=False)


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
    parser.add_argument(
        "--check-tag",
        metavar="TAG",
        help="check a release tag against the package version and print that version",
    )
    parser.add_argument(
        "--package",
        metavar="VERSION",
        help="with --check-tag: the package version (default: pyproject.toml)",
    )
    parser.add_argument(
        "--prerelease",
        metavar="TAG",
        help="print true for a pre-release tag such as v0.5.4-alpha.1, else false",
    )
    args = parser.parse_args()

    try:
        if args.check_tag:
            package = args.package or tomllib.loads(
                PYPROJECT.read_text(encoding="utf-8")
            )["project"]["version"]
            print(check_tag(args.check_tag, package).package)
        elif args.prerelease:
            print("true" if parse_version(args.prerelease).prerelease else "false")
        elif args.notes:
            print(release_notes(args.notes), end="")
        elif args.changelog:
            CHANGELOG.write_text(build_changelog()[0], encoding="utf-8", newline="\n")
            print(f"Wrote {CHANGELOG.relative_to(ROOT)}")
        elif args.version:
            release(args.version, args.dry_run)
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
