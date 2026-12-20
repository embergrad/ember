"""MkDocs hooks for the Ember manual and API reference."""

import tomllib
from pathlib import Path


def on_config(config):
    project = Path(config.config_file_path).with_name("pyproject.toml")
    config.extra["version"] = tomllib.loads(project.read_text())["project"]["version"]
    reference = next(
        section["API reference"] for section in config.nav if "API reference" in section
    )
    namespaces = next(item["Namespaces"] for item in reference if "Namespaces" in item)
    for section in namespaces:
        title, index = next(iter(section.items()))
        directory = (Path(config.docs_dir) / index).with_suffix("")
        children = sorted(directory.glob("*.md"))
        if children:
            section[title] = [{"Overview": index}]
            for page in children:
                # MkDocs falls back to title-casing filenames, losing ReLU and SGD.
                heading = next(
                    line[2:]
                    for line in page.read_text().splitlines()
                    if line.startswith("# ")
                )
                section[title].append(
                    {heading: page.relative_to(config.docs_dir).as_posix()}
                )


def on_post_build(config):
    # Preserve bookmarks, including the section in the URL fragment.
    site = Path(config.site_dir)
    redirect = site / "guide/testing/index.html"
    redirect.parent.mkdir(parents=True, exist_ok=True)
    redirect.write_text(
        '<meta http-equiv="refresh" content="0;url=../../project/testing/">'
        '<script>location.replace("../../project/testing/" + location.search + location.hash)</script>'
    )
