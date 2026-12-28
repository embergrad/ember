"""Release version mapping: git spelling 0.5.4-alpha.1, package spelling 0.5.4a1.

Runs without Mojo or the extension: python3 -m unittest discover -s test/scripts
"""

import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
sys.path.insert(0, str(SCRIPTS))

import release  # noqa: E402
from release import ReleaseError, check_tag, parse_version, suggestions  # noqa: E402

GIT_ENV = {
    "GIT_AUTHOR_NAME": "t",
    "GIT_AUTHOR_EMAIL": "t@example.com",
    "GIT_COMMITTER_NAME": "t",
    "GIT_COMMITTER_EMAIL": "t@example.com",
    "GIT_CONFIG_GLOBAL": os.devnull,
    "GIT_CONFIG_NOSYSTEM": "1",
}

PROJECT = """\
[project]
name = "ember-mojo"
version = "0.5.3"
description = "Tensors"
requires-python = ">=3.10"
dependencies = []

[project.scripts]
ember-build = "ember_build:main"

[project.urls]
Source = "https://github.com/nico-byte/ember"

[build-system]
requires = ["hatchling>=1.26"]
build-backend = "hatchling.build"

[tool.hatch.build.targets.wheel]
packages = ["python/ember"]

[tool.hatch.build.targets.wheel.force-include]
"ember" = "ember"
"python/ember_backend.py" = "ember_backend.py"
"python/ember_build.py" = "ember_build.py"
"scripts/map_generic.mojo.in" = "ember/map_generic.mojo.in"

[tool.uv]
package = false
"""


class MappingTest(unittest.TestCase):
    def test_spellings(self):
        cases = {
            "0.5.3": ("0.5.3", "0.5.3", False),
            "v0.5.3": ("0.5.3", "0.5.3", False),
            "0.5.4-alpha.1": ("0.5.4-alpha.1", "0.5.4a1", True),
            "v0.5.4-alpha.1": ("0.5.4-alpha.1", "0.5.4a1", True),
            "0.5.4a1": ("0.5.4-alpha.1", "0.5.4a1", True),
            "1.0.0-beta.2": ("1.0.0-beta.2", "1.0.0b2", True),
            "1.0.0rc12": ("1.0.0-rc.12", "1.0.0rc12", True),
            "10.20.30": ("10.20.30", "10.20.30", False),
            "v0.5.7.post12": ("0.5.7.post12", "0.5.7.post12", False),
        }
        for text, (git, package, pre) in cases.items():
            with self.subTest(text):
                v = parse_version(text)
                self.assertEqual((v.git, v.package, v.prerelease), (git, package, pre))
                self.assertEqual(v.tag, f"v{git}")

    def test_order(self):
        ordered = [
            "0.5.3",
            "0.5.4-alpha.1",
            "0.5.4-alpha.2",
            "0.5.4-alpha.10",
            "0.5.4-beta.1",
            "0.5.4-rc.1",
            "0.5.4",
            "0.5.4.post1",
            "0.5.4.post2",
            "0.5.4.post10",
            "0.5.5-alpha.1",
            "0.5.10",
            "0.6.0",
        ]
        keys = [parse_version(v).key for v in ordered]
        self.assertEqual(keys, sorted(keys))
        self.assertEqual(len(set(keys)), len(keys))
        self.assertEqual(parse_version("0.5.4a1").key, parse_version("0.5.4-alpha.1").key)

    def test_malformed(self):
        for text in [
            "",
            "0.5",
            "0.5.4.1",
            "0.5.4-alpha",
            "0.5.4-alpha1",
            "0.5.4-alpha.0",
            "0.5.4-alpha.01",
            "0.5.4a0",
            "0.5.4-a.1",
            "0.5.4-ALPHA.1",
            "0.5.4-dev.1",
            "0.5.4.a1",
            "0.5.4-a1",
            "05.4.1",
            "0.5.4 ",
            "vv0.5.4",
            "0.5.4-alpha.1a1",
            "0.5.4.post",
            "0.5.4.post0",
            "0.5.4-post.1",
            "0.5.4-alpha.1.post1",
        ]:
            with self.subTest(text):
                with self.assertRaises(ReleaseError):
                    parse_version(text)

    def test_check_tag(self):
        self.assertEqual(check_tag("v0.5.4-alpha.1", "0.5.4a1").package, "0.5.4a1")
        self.assertEqual(check_tag("v0.5.3", "0.5.3").package, "0.5.3")
        self.assertEqual(check_tag("v0.5.3.post1", "0.5.3.post1").package, "0.5.3.post1")
        for tag, package in [
            ("v0.5.4a1", "0.5.4a1"),  # PEP 440 spelling is not a tag spelling
            ("0.5.4-alpha.1", "0.5.4a1"),  # missing v
            ("v0.5.4-alpha.1", "0.5.4"),  # alpha tag on a final version
            ("v0.5.4", "0.5.4a1"),  # final tag on an alpha version
            ("v0.5.4-alpha.1", "0.5.4-alpha.1"),  # raw spelling in pyproject
            ("v0.5.4-alpha.2", "0.5.4a1"),
            ("v0.5.4-beta.1", "0.5.4a1"),
            ("v0.5.4-alpha", "0.5.4a1"),
            ("v0.5.4.post1", "0.5.4"),
            ("v0.5.4", "0.5.4.post1"),
        ]:
            with self.subTest(tag=tag, package=package):
                with self.assertRaises(ReleaseError):
                    check_tag(tag, package)

    def test_suggestions(self):
        self.assertEqual(suggestions("0.5.3")["alpha"], "0.5.4-alpha.1")
        self.assertEqual(suggestions("0.5.3")["patch"], "0.5.4")
        after_alpha = suggestions("0.5.4-alpha.1")
        self.assertEqual(after_alpha["final"], "0.5.4")
        self.assertEqual(after_alpha["next"], "0.5.4-alpha.2")
        self.assertNotIn("patch", after_alpha)


class RepositoryTest(unittest.TestCase):
    """Tags, notes and checks in a throwaway repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.env = patch_env(GIT_ENV)
        self.saved = release.ROOT, release.PYPROJECT
        release.ROOT, release.PYPROJECT = self.root, self.root / "pyproject.toml"
        self.git("init", "-q", "-b", "master")
        release.PYPROJECT.write_text(PROJECT)
        self.git("add", "pyproject.toml")
        for subject, tag in [
            ("First", "v0.4.6"),
            ("Second", "v0.5.0"),
            ("Third", "v0.5.3"),
            ("Toolchain move", None),
        ]:
            self.commit(subject)
            if tag:
                self.git("tag", "-a", tag, "-m", tag)

    def tearDown(self):
        release.ROOT, release.PYPROJECT = self.saved
        self.env.restore()
        self.tmp.cleanup()

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root, check=True, capture_output=True, text=True
        ).stdout.strip()

    def commit(self, subject):
        self.git("commit", "-q", "--allow-empty", "-m", subject)

    def test_old_tags_sort_and_alpha_is_next(self):
        self.assertEqual(release.release_tags(), ["v0.5.3", "v0.5.0", "v0.4.6"])
        self.assertEqual(release.check_version("0.5.4-alpha.1").package, "0.5.4a1")
        with self.assertRaisesRegex(ReleaseError, "exists already"):
            release.check_version("0.5.3")
        with self.assertRaisesRegex(ReleaseError, "not higher"):
            release.check_version("0.5.2")
        with self.assertRaisesRegex(ReleaseError, "not higher"):
            release.check_version("0.5.3-rc.1")

    def test_alpha_tag_sorts_between_releases(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "v0.5.4-alpha.1")
        self.assertEqual(release.release_tags()[0], "v0.5.4-alpha.1")
        for existing in ("0.5.4-alpha.1", "0.5.4a1", "v0.5.4a1"):
            with self.subTest(existing):
                with self.assertRaisesRegex(ReleaseError, "exists already"):
                    release.check_version(existing)
        self.assertEqual(release.check_version("0.5.4").package, "0.5.4")
        self.assertEqual(release.find_tag("0.5.4a1"), "v0.5.4-alpha.1")
        self.assertEqual(release.find_tag("v0.5.4-alpha.1"), "v0.5.4-alpha.1")
        self.assertIn("Toolchain move", release.release_notes("0.5.4a1"))
        self.assertNotIn("Third", release.release_notes("0.5.4-alpha.1"))
        self.commit("Schedulers")
        self.git("tag", "-a", "v0.5.4", "-m", "v0.5.4")
        self.assertEqual(release.release_tags()[:2], ["v0.5.4", "v0.5.4-alpha.1"])
        notes = release.release_notes("0.5.4")
        self.assertIn("Schedulers", notes)
        self.assertNotIn("Toolchain move", notes)

    def test_post_release_follows_its_release(self):
        self.assertEqual(release.check_version("0.5.3.post1").tag, "v0.5.3.post1")
        self.commit("v0.5.3.post1")
        self.git("tag", "-a", "v0.5.3.post1", "-m", "v0.5.3.post1")
        self.assertEqual(release.release_tags()[:2], ["v0.5.3.post1", "v0.5.3"])
        notes = release.release_notes("0.5.3.post1")
        self.assertIn("Toolchain move", notes)
        self.assertNotIn("post1", notes)
        self.assertEqual(release.check_version("0.5.4").tag, "v0.5.4")

    def test_release_page_comes_before_the_commits(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "v0.5.4-alpha.1")
        commits = release.release_notes("0.5.4-alpha.1")
        page = self.root / "docs/project/release-0.5.4-alpha.1.md"
        page.parent.mkdir(parents=True)
        # GitHub shows each line break in a release, so wrapped lines are joined.
        page.write_text(
            "# Ember 0.5.4-alpha.1\n\nTwo checks\n**are** open. Shape\n8-9-11 too.\n\n"
            "## Speed\n\n- One item\n  goes on.\n- `b`\n  1. c\n\n| A |\n| --- |\n| 1 |\n\n"
            "```sh\na\nb\n```\n"
        )
        self.assertEqual(
            release.release_notes("0.5.4a1"),
            "Two checks **are** open. Shape 8-9-11 too.\n\n"
            "## Speed\n\n- One item goes on.\n- `b`\n  1. c\n\n| A |\n| --- |\n| 1 |\n\n"
            "```sh\na\nb\n```\n\n## All changes\n\n" + commits,
        )
        for text in ("", "# Title\n", "No title\n\nText.\n"):
            page.write_text(text)
            with self.subTest(text), self.assertRaisesRegex(ReleaseError, "title line"):
                release.release_notes("0.5.4a1")
        self.assertNotIn("Two checks", release.release_notes("0.5.3"))

    def test_duplicate_aliases_fail(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "x")
        self.git("tag", "-a", "v0.5.4a1", "-m", "x")
        with self.assertRaisesRegex(ReleaseError, "same version"):
            release.release_tags()

    def test_changelog_uses_git_spelling(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "v0.5.4-alpha.1")
        text, _ = release.build_changelog()
        self.assertIn(
            "[0.5.4-alpha.1](https://github.com/nico-byte/ember/releases/tag/v0.5.4-alpha.1)",
            text,
        )
        self.assertTrue(release.RELEASE_SUBJECT_RE.match("v0.5.4-alpha.1"))
        _, section = release.build_changelog(new_version="0.5.4")
        self.assertIn("releases/tag/v0.5.4)", section)

    def test_excluded_commits_stay_out_of_notes_and_changelog(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "v0.5.4-alpha.1")
        self.commit("Schedulers")
        self.commit("Queue internals")
        internal = self.git("rev-parse", "HEAD")
        self.commit("Scheduler guide")
        (self.root / "scripts").mkdir()
        exclude = self.root / release.EXCLUDE
        exclude.write_text(f"# internal tooling\n{internal}  # queue\n")
        self.git("tag", "-a", "v0.5.4", "-m", "v0.5.4")
        notes = release.release_notes("0.5.4")
        self.assertIn("Schedulers", notes)
        self.assertIn("Scheduler guide", notes)
        self.assertNotIn("Queue internals", notes)
        self.assertNotIn("Queue internals", release.build_changelog()[0])
        exclude.write_text(internal[:7] + "\n")
        with self.assertRaisesRegex(ReleaseError, "release-exclude.txt:1: expected a full commit hash"):
            release.release_notes("0.5.4")

    def test_github_command_uses_both_spellings(self):
        cmd = release.github_release_command(parse_version("0.5.4-alpha.1"))
        self.assertIn("gh release create v0.5.4-alpha.1", cmd)
        self.assertIn("--prerelease", cmd)
        self.assertIn("dist/ember_mojo-0.5.4a1-*.whl dist/ember_mojo-0.5.4a1.tar.gz", cmd)
        self.assertNotIn("--prerelease", release.github_release_command(parse_version("0.5.4")))


class PostReleaseTest(unittest.TestCase):
    """Dry runs and real releases of a copy of the script in a throwaway repository."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = {**os.environ, **GIT_ENV, "UV_OFFLINE": "1"}
        self.git("init", "-q", "-b", "master")
        (self.root / "scripts").mkdir()
        shutil.copy(SCRIPTS / "release.py", self.root / "scripts")
        for path in [
            "ember/ops.mojo",
            "python/ember/__init__.py",
            "python/ember/optim.py",
            "python/ember_backend.py",
            "python/ember_build.py",
            "python/README.md",
            "scripts/map_generic.mojo.in",
            "docs/guide.md",
        ]:
            self.write(path, "# first\n")
        self.write(".gitignore", "__pycache__/\n")
        self.write("pyproject.toml", PROJECT)
        self.commit("First")
        self.git("tag", "-a", "v0.5.3", "-m", "v0.5.3")

    def git(self, *args):
        return subprocess.run(
            ["git", *args], cwd=self.root, env=self.env, check=True, capture_output=True, text=True
        ).stdout.strip()

    def write(self, path, text):
        """Write a file, or delete it if the text is None."""
        file = self.root / path
        if text is None:
            file.unlink()
        else:
            file.parent.mkdir(parents=True, exist_ok=True)
            file.write_text(text)

    def commit(self, subject):
        self.git("add", "-A")
        self.git("commit", "-q", "-m", subject)

    def release(self, *args):
        return subprocess.run(
            [sys.executable, "scripts/release.py", *args],
            cwd=self.root,
            env=self.env,
            check=False,
            capture_output=True,
            text=True,
        )

    def state(self):
        return self.git("rev-parse", "HEAD"), self.git("tag"), self.git("status", "--porcelain")

    def assert_refused(self, version, *reasons):
        before = self.state()
        for args in ([version, "--dry-run"], [version]):
            result = self.release(*args)
            self.assertEqual(result.returncode, 1, (args, result.stdout, result.stderr))
            for reason in reasons:
                self.assertIn(reason, result.stderr)
            self.assertEqual(self.state(), before, args)

    def assert_released(self, version, package):
        before = self.state()
        dry = self.release(version, "--dry-run")
        self.assertEqual(dry.returncode, 0, dry.stderr)
        self.assertEqual(self.state(), before)
        real = self.release(version)
        self.assertEqual(real.returncode, 0, real.stderr)
        self.assertEqual(self.git("rev-parse", f"v{version}^{{commit}}"), self.git("rev-parse", "HEAD"))
        self.assertIn(f'version = "{package}"', self.git("show", "HEAD:pyproject.toml"))

    def test_base_version_must_be_released(self):
        self.git("tag", "-a", "v0.5.4-alpha.1", "-m", "v0.5.4-alpha.1")
        self.write("docs/guide.md", "# second\n")
        self.commit("Guide")
        self.assert_refused("0.5.4.post1", "needs the release 0.5.4")
        self.assert_refused("0.6.0.post1", "needs the release 0.6.0")

    def test_unusable_page_stops_the_release(self):
        self.write("docs/project/release-0.5.4.md", "No title\n")
        self.commit("Page")
        self.assert_refused("0.5.4", "title line")
        self.write("docs/project/release-0.5.4.md", "# Ember 0.5.4\n\nAll\nchecks passed.\n")
        self.commit("Title")
        self.assertIn("All checks passed.", self.release("0.5.4", "--dry-run").stdout)
        self.assert_released("0.5.4", "0.5.4")

    def test_changed_package_is_refused(self):
        def project(old, new):
            self.assertEqual(PROJECT.count(old), 1, old)
            return PROJECT.replace(old, new)

        cases = [
            ("ember/ops.mojo", "# second\n", "ember/ops.mojo"),
            ("ember/nn/new.mojo", "# new\n", "ember/nn/new.mojo"),
            ("python/ember/optim.py", None, "python/ember/optim.py"),
            ("python/ember_backend.py", "# second\n", "python/ember_backend.py"),
            ("python/ember_build.py", "# second\n", "python/ember_build.py"),
            ("scripts/map_generic.mojo.in", "# second\n", "scripts/map_generic.mojo.in"),
            (".gitignore", "python/ember/optim.py\n", ".gitignore"),
            (".gitattributes", "*.mojo eol=crlf\n", ".gitattributes"),
            ("hatch.toml", "[build.targets.wheel]\nexclude = ['optim.py']\n", "hatch.toml"),
        ]
        for old, new, field in [
            ("dependencies = []", 'dependencies = ["numpy"]', "project.dependencies"),
            ('">=3.10"', '">=3.11"', "project.requires-python"),
            ("ember_build:main", "ember_build:other", "project.scripts"),
            ("hatchling>=1.26", "hatchling>=1.27", "build-system"),
            ('packages = ["python/ember"]', 'packages = ["python/ember"]\nexclude = ["optim.py"]', "tool.hatch"),
        ]:
            cases.append(("pyproject.toml", project(old, new), f"pyproject.toml: {field}"))
        for path, text, reason in cases:
            with self.subTest(reason):
                self.write(path, text)
                self.commit("Change")
                self.assert_refused("0.5.3.post1", "same code as 0.5.3", f"  {reason}\n")
                self.git("reset", "-q", "--hard", "v0.5.3")

    def test_metadata_and_docs_are_released(self):
        text = PROJECT.replace("Tensors", "Tensors in Mojo").replace("nico-byte", "embergrad")
        self.write("pyproject.toml", text)
        self.write("python/README.md", "# second\n")
        self.write("docs/guide.md", "# second\n")
        self.write("scripts/other.py", "# new\n")
        self.commit("New links")
        self.assert_released("0.5.3.post1", "0.5.3.post1")
        self.write("docs/guide.md", "# third\n")
        self.commit("Guide")
        self.assert_released("0.5.3.post2", "0.5.3.post2")

    def test_later_post_release_compares_with_the_base(self):
        self.write("ember/ops.mojo", "# second\n")
        self.commit("Code in a post-release tagged by hand")
        self.git("tag", "-a", "v0.5.3.post1", "-m", "v0.5.3.post1")
        self.write("docs/guide.md", "# second\n")
        self.commit("Guide")
        self.assert_refused("0.5.3.post2", "differ from v0.5.3:", "ember/ops.mojo")

    def test_other_releases_may_change_code(self):
        self.write("ember/ops.mojo", "# second\n")
        self.commit("Code")
        self.assert_released("0.5.4-alpha.1", "0.5.4a1")
        self.write("ember/ops.mojo", "# third\n")
        self.commit("More code")
        self.assert_released("0.5.4", "0.5.4")


class CommandLineTest(unittest.TestCase):
    def run_release(self, *args):
        return subprocess.run(
            [sys.executable, str(SCRIPTS / "release.py"), *args],
            capture_output=True,
            text=True,
        )

    def test_check_tag(self):
        ok = self.run_release("--check-tag", "v0.5.4-alpha.1", "--package", "0.5.4a1")
        self.assertEqual((ok.returncode, ok.stdout.strip()), (0, "0.5.4a1"))
        bad = self.run_release("--check-tag", "v0.5.4a1", "--package", "0.5.4a1")
        self.assertEqual(bad.returncode, 1)
        self.assertIn("v0.5.4-alpha.1", bad.stderr)
        bad = self.run_release("--check-tag", "v0.5.4-alpha.1", "--package", "0.5.4")
        self.assertEqual(bad.returncode, 1)

    def test_prerelease(self):
        for tag, expected in [("v0.5.4-alpha.1", "true"), ("v0.5.4", "false"), ("v0.5.4-rc.2", "true")]:
            with self.subTest(tag):
                out = self.run_release("--prerelease", tag)
                self.assertEqual((out.returncode, out.stdout.strip()), (0, expected))
        self.assertEqual(self.run_release("--prerelease", "v0.5.4-alpha").returncode, 1)


class patch_env:
    def __init__(self, values):
        self.saved = {k: os.environ.get(k) for k in values}
        os.environ.update(values)

    def restore(self):
        for k, v in self.saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
