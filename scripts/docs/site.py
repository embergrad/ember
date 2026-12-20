"""MkDocs hooks for the Ember manual and API reference."""

from pathlib import Path

import tomllib


def on_config(config):
    project = Path(config.config_file_path).with_name("pyproject.toml")
    config.extra["version"] = tomllib.loads(project.read_text())["project"]["version"]


def on_post_build(config):
    # Preserve bookmarks, including the section in the URL fragment.
    site = Path(config.site_dir)
    redirect = site / "guide/testing/index.html"
    redirect.parent.mkdir(parents=True, exist_ok=True)
    redirect.write_text(
        '<meta http-equiv="refresh" content="0;url=../../project/testing/">'
        '<script>location.replace("../../project/testing/" + location.search + location.hash)</script>'
    )
