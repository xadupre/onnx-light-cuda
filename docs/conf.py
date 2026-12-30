# Configuration file for the Sphinx documentation builder.

import os
import subprocess

from docutils import nodes
from docutils.statemachine import StringList
from sphinx.util.docutils import SphinxDirective

from onnx_light_cuda import __version__, registered_kernels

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


class KernelInventory(SphinxDirective):
    def run(self):
        self.env.note_reread()
        lines = [
            ".. list-table::",
            "   :header-rows: 1",
            "",
            "   * - Domain",
            "     - Operator",
            "     - CUDA kernel",
            "     - Element types",
            "     - First opset",
            "     - Last opset",
        ]
        for kernel in registered_kernels():
            types = ", ".join(f"``{name}``" for name in kernel.types)
            first = kernel.since_version if kernel.since_version is not None else "Unbounded"
            last = kernel.until_version if kernel.until_version is not None else "Unbounded"
            lines.extend(
                [
                    f"   * - ``{kernel.domain}``",
                    f"     - ``{kernel.op_type}``",
                    f"     - ``{kernel.kernel_name}``",
                    f"     - {types or 'Not specified'}",
                    f"     - {first}",
                    f"     - {last}",
                ]
            )
        table = nodes.Element()
        source, _ = self.get_source_info()
        self.state.nested_parse(StringList(lines, source=source), self.content_offset, table)
        return table.children


def setup(app):
    app.connect("builder-inited", _run_doxygen)
    app.add_directive("cuda-kernel-inventory", KernelInventory)


html_theme = "pydata_sphinx_theme"
html_static_path = ["_static"]
html_logo = "_static/logo.svg"
html_favicon = "_static/logo.svg"
