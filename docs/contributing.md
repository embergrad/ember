# Contributing

## Contribute GPU measurements

Follow the [GPU tuning guide](performance/gpu-tuning.md) to benchmark a card,
validate its settings and submit a profile with evidence. A report showing a
regression or no improvement is useful even if the settings stay unchanged.

## Set up

Follow [Install](getting-started/install.md). Before each commit, run:

```sh
make format
make test
make docs        # strict build: a broken link or snippet stops it
```

### Pre-push hook

Run `make hooks` once per clone. It points Git at `scripts/hooks`, and from then on
`git push` checks two things first:

- **Release tags.** A tag `v<version>` must match the version in `pyproject.toml` of the
  tagged commit. The pre-release tag `v0.5.4-alpha.1` matches the package version
  `0.5.4a1`. `make release` sets both, so this only catches a tag made by hand.
- **Python bindings.** When the push changes `ember/`, `python/ember/` or
  `python/bindings.toml`, the hook runs `mojo doc` and
  `scripts/docs/gen_bindings.py --check-only` on the pushed commit. A `bound` entry that
  `ember.__all__` lacks, an entry for a Mojo name that does not exist, or a Python
  export without an entry stops the push. A Python name with no Mojo counterpart needs a
  `[python_only.<name>]` table with a `note` that gives the reason. The docs build would fail on the same
  problems. See [Python bindings](python-bindings.md).

The bindings check needs Mojo. The hook uses `$MOJO`, then `mojo` on the `PATH`, then
the project's environment through `uv run`. Without Mojo, for example in Git on Windows,
it skips the check with a note and lets the push go. To skip all checks once, run
`git push --no-verify`.

## Docstrings

The [API reference](reference/index.md) comes from docstrings, so each public name needs
one. Use the Mojo docstring format:

```mojo
def matmul_nt[
    dtype: DType
](a: Tensor[dtype], b: Tensor[dtype]) raises -> Tensor[dtype]:
    """`a @ b.T` for 2D `a` [m, k] and `b` [n, k], without copying `b.T`.

    Longer description, if necessary.

    Args:
        a: The left operand, shape [m, k].
        b: The right operand before the transpose, shape [n, k].

    Parameters:
        dtype: The element type.

    Returns:
        A new tensor with shape [m, n].

    Raises:
        An error if an operand is not 2D or the `k` dimensions do not match.
    """
```

- The first line is a summary of one sentence.
- Each module starts with a docstring.
- Give internal names a leading underscore. Then they need no docstring and they are not in
  the reference.

The documentation build checks the docstrings:

```sh
uv run mojo doc --diagnose-missing-doc-strings -Werror -o build/ember.json ember
```

Each Python export and public method needs a docstring. An override can inherit its base method's documentation.
Write Python arguments, return values and exceptions as reStructuredText fields:

```python
def matmul_nt(a, b, out: np.ndarray | None = None) -> np.ndarray:
    """Multiply two matrices after transposing the second.

    :param a: Left matrix of shape (m, k).
    :param b: Right matrix of shape (n, k).
    :param out: Optional output buffer of shape (m, n).
    :return: The product, stored in ``out`` if supplied.
    :raises ValueError: If the dimensions do not match.
    """
```

Use `:type a:` or `:rtype:` when the signature has no type annotation.
If you document arguments, include every argument except `self` or `cls` once.
`make docs` checks these names without importing the extension. It pairs the two languages
using `python/bindings.toml` and generates one page per symbol. Edit the source docstrings to change a page.

## Code in the guides

Code examples in the guides come from files in `examples/`, with
`--8<-- "examples/file.mojo:section"`. The documentation build compiles and runs each
file. Thus an example that does not compile stops the build. Mark a section in the file with
`# --8<-- [start:section]` and `# --8<-- [end:section]`.

## Writing style

The documentation uses a style based on ASD-STE100 Simplified Technical English [^ste]. This
makes the text easy to read for readers whose first language is not English, and easy to
translate.

- Write sentences of 25 words or fewer. Put one instruction in each sentence.
- Use the active voice and simple tenses.
- Do not use phrasal verbs. Use a verb, not a noun made from a verb.
- Use one name for one thing. For example, always "worker", not "worker" and "thread" for
  the same thing.
- Write paragraphs of six sentences or fewer.
- Do not use semicolons. Write two sentences.
- Keep code names, numbers and units exact.

The [asd-ste100 skill](https://github.com/danyuchn/asd-ste100-skill) gives these rules to an
AI assistant. Its linter, `scripts/ste-lint.py`, finds long sentences, semicolons and the
passive voice.

## The Python package

`make wheel` builds the wheel. The build copies the `ember/` Mojo library into the Python
package, next to the bindings in `python/ember/_ext.mojo`. `make test-python` installs
the wheel into a new environment and runs `test/python/`.

The workflow `.github/workflows/python-package.yml` tests the wheel on Linux x86-64,
Linux ARM64 and macOS. A tag `v<version>` that matches the version in `pyproject.toml`
publishes the wheel to PyPI.

## Releases

`make release` makes a release commit and a tag. It does not push.

```sh
make release
git push --atomic origin master v0.3.0
```

`make release` shows all releases, newest first, with their dates and commit counts, and
the commits since the last release. It suggests the next patch, minor and major versions.
Type a version, for example `0.3.0`, or the name of a suggestion, for example `minor`. The
script shows the release notes and asks for a confirmation. After `y`, it makes the commit
and the tag. An empty answer or Ctrl+C cancels and changes nothing.

Without the questions:

```sh
make release VERSION=0.3.0 DRY_RUN=1   # show the release notes, change nothing
make release VERSION=0.3.0             # make the commit v0.3.0 and the tag v0.3.0
```

A pre-release has two spellings. Git uses `0.5.4-alpha.1` (also `-beta.N` and `-rc.N`)
for the tag, the release commit, the changelog and the GitHub release, which the workflow
marks as a pre-release. The package uses the PEP 440 form `0.5.4a1` in `pyproject.toml`,
`uv.lock`, the wheel, the sdist and on PyPI, where only `pip install ember-mojo==0.5.4a1`
or `--pre` selects it. `make release VERSION=0.5.4-alpha.1` accepts either spelling and
always tags `v0.5.4-alpha.1`. A tag spelled `v0.5.4a1` is rejected.

A post-release such as `0.5.7.post1` republishes a release with new metadata or docs and the
same code. Tag, package and PyPI all use that spelling, and `pip install ember-mojo` selects it.

The script:

1. Checks that you are on `master`, that the working tree is clean, that `HEAD` contains
   `origin/master`, and that the version is new in either spelling and higher than the
   last release.
2. Writes the package version into `pyproject.toml` and `uv.lock`.
3. Writes `CHANGELOG.md` from the git history. The commits since the last tag go under the
   new version.
4. Makes the commit `v0.3.0` and the annotated tag `v0.3.0`. The tag message contains the
   release notes.

Push the commit and the tag with `--atomic`. Then both arrive, or neither does. The tag
starts the workflow `python-package.yml`, which tests the wheel and publishes it to PyPI.

To undo a release before the push:

```sh
git tag -d v0.3.0 && git reset --hard HEAD~1
```

`make changelog` writes `CHANGELOG.md` with an "Unreleased" section for the commits since
the last release. The commit subjects are the release notes, so write them for readers:
say what changed, in the imperative ("Add matmul_nt", not "added stuff").

For more than a commit list, write `docs/project/release-0.3.0.md` before the release. The GitHub
release then shows its text above the commits, without the title line. GitHub does not resolve
paths between docs pages, so use full URLs in it.

## Documentation site

The site uses Zensical with its classic theme and the configuration in `mkdocs.yml`.
Use Python 3.11 or newer for the docs. Both commands generate the API pages first.

```sh
make docs         # strict build into site/
make docs-serve   # http://127.0.0.1:8000, rebuilds when a file changes
```

A push to `master` builds the site and publishes it on GitHub Pages. The workflow is
`.github/workflows/docs.yml`.

[^ste]: ASD-STE100, *Simplified Technical English*, ASD. <https://www.asd-ste100.org/>

## Reporting performance

For a new performance-sensitive operation, add representative shapes and
a correctness test with the implementation. Register the cases in the
[GPU benchmark inventory](performance/gpu-playbook.md#benchmark-inventory)
or explain why the operation needs no separate measurement in the PR.
Keep existing IDs stable. Extend the appropriate model, formula or kernel
case list and add a coverage test for the expected output.

Update `SUITE_VERSION` in `benchmarks/tuning/cases.py` independently of
the package version. Increment the minor version for new cases. For changes
to timing, precision or workload semantics, use a major version and new IDs
for the affected measurements. Keep older results tied to their original
suite and runner revision. Run `make benchmark-list` and
`make test-benchmarks`
before submitting.

If a new GPU needs a kernel patch, follow
[submitting GPU results with a kernel fix](performance/gpu-contributions.md).

Link to [benchmark results](performance/results.md) from READMEs and guides.
Keep numeric comparisons in dated reports with device, software builds,
workload, precision, timing method and accuracy. Follow the
[publication steps](performance/gpu-playbook.md#publishing-results) for GPU
training. Keep kernel timings separate and label development patches explicitly.
