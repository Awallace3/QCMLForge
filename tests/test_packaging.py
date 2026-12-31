"""Checks on what the published distribution promises."""

import re
from pathlib import Path

import pytest

import apnet_pt
import qcml_dftd3
import qcmlforge
from apnet_pt.pretrained_models import _apnet3_pairs_checkpoints

ROOT = Path(__file__).resolve().parents[1]


def test_packages_share_one_version():
    assert re.fullmatch(r"\d+\.\d+\.\d+\S*", qcmlforge.__version__)
    assert apnet_pt.__version__ == qcmlforge.__version__
    assert qcml_dftd3.__version__ == qcmlforge.__version__


def test_readme_has_no_relative_links():
    """PyPI renders the README without the repository around it."""
    links = re.findall(r"\]\(([^)\s]+)", (ROOT / "README.md").read_text())
    assert [link for link in links if not link.startswith("https://")] == []


def test_apnet3_pairs_explains_missing_checkpoints(tmp_path):
    with pytest.raises(FileNotFoundError, match="source checkout of QCMLForge"):
        _apnet3_pairs_checkpoints(tmp_path)


def test_apnet3_pairs_finds_checkpoints_in_a_checkout():
    paths = _apnet3_pairs_checkpoints(ROOT / "tests/test_models/ap3_ensemble_0")
    assert set(paths) == {"atom", "hf_vw", "elst", "ap3"}
