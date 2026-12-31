# Releasing QCMLForge

The version is set once, in `src/qcmlforge/_version.py`. `apnet_pt`,
`qcml_dftd3`, `qcmlforge` and `pyproject.toml` all read it from there.

1. Update the version and [release-notes.md](release-notes.md) in a pull
   request, and merge it once the tests pass.
2. Publish a GitHub release with the tag `v<version>` on that commit. This
   starts `.github/workflows/publish.yml`, which builds the package, checks
   that the tag matches the version, and uploads to PyPI.
3. Check the result in a new environment:
   `pip install qcmlforge==<version>`.
4. For 1.0.0 only: once it is on PyPI, merge
   [#56](https://github.com/Awallace3/QCMLForge/pull/56), the documentation for
   this version.

A version can be uploaded to PyPI only once, even if it is deleted later.

## One-time setup

The workflow uses
[PyPI Trusted Publishing](https://docs.pypi.org/trusted-publishers/), so there
is no token to store.

- On PyPI, open the `qcmlforge` project, then *Publishing*, and add a GitHub
  publisher: owner `Awallace3`, repository `QCMLForge`, workflow `publish.yml`,
  environment `pypi`.
- On GitHub, open *Settings*, then *Environments*, and create `pypi`. Add
  yourself as a required reviewer to approve each upload by hand.

## Without the workflow

Build from a clean clone of the release tag:

```bash
git clone --depth 1 --branch v<version> https://github.com/Awallace3/QCMLForge.git
cd QCMLForge
python -m pip install build twine
python -m build
python -m twine check --strict dist/*
python -m twine upload dist/*
```

If you use this for a release, do not also publish a GitHub release with the
workflow enabled: its upload would fail because the version already exists.
