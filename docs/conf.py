"""Build the reference from source without importing the training stack."""

from sphinx.util import logging

project = "QCMLForge"
html_theme = "pydata_sphinx_theme"
html_theme_options = {"github_url": "https://github.com/awallace3/qcmlforge"}
extensions = [
    "autoapi.extension",
    "sphinx.ext.napoleon",
    "sphinx_copybutton",
    "sphinx_design",
]
exclude_patterns = ["_build"]
napoleon_google_docstring = False
autoapi_dirs = ["../src"]
autoapi_add_toctree_entry = False
autoapi_options = ["members", "undoc-members", "show-inheritance"]


def setup(app):
    # dapnet_ds imports these PyG classes via pairwise_datasets. AutoAPI
    # cannot follow the second hop into a third-party package. Keep other
    # import-resolution warnings (including any new ones) fatal.
    pyg_aliases = {
        f"Cannot resolve import of apnet_pt.pairwise_datasets.{name}"
        " in apnet_pt.pt_datasets.dapnet_ds"
        for name in ("Data", "Dataset")
    }
    logger = logging.getLogger("autoapi._mapper").logger
    logger.addFilter(lambda record: record.getMessage() not in pyg_aliases)
