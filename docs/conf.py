# Configuration file for the Sphinx documentation builder.

import os
import subprocess

from onnx_light_cuda import __version__

project = "onnx-light-cuda"
author = "xadupre"
release = __version__

extensions = [
    "breathe",
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_gallery.gen_gallery",
]

exclude_patterns = ["_build", "_doxygen"]
html_last_updated_fmt = "%b %d, %Y"

sphinx_gallery_conf = {
    "examples_dirs": ["examples"],
    "gallery_dirs": ["auto_examples"],
    "filename_pattern": r"/plot_",
}

_docs_dir = os.path.dirname(os.path.abspath(__file__))
breathe_projects = {"onnx_light_cuda": os.path.join(_docs_dir, "_doxygen", "xml")}
breathe_default_project = "onnx_light_cuda"
breathe_domain_by_extension = {"h": "cpp"}


def _run_doxygen(app):
    """Generates the Doxygen XML consumed by Breathe before Sphinx reads it."""
    subprocess.run(["doxygen", "Doxyfile"], cwd=_docs_dir, check=True)


def setup(app):
    app.connect("builder-inited", _run_doxygen)


html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
