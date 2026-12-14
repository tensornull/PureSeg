# Local datasets

Dataset files are intentionally excluded from the repository. The parent
`data/` directory is ignored by Git except for this README.

Place a dataset under the path used by its configuration, or create a symlink
inside `data/`.

```bash
mkdir -p data/AeroRIT
ln -s /path/to/potsdam data/potsdam
ln -s /path/to/aerorit data/AeroRIT/aerorit
ln -s /path/to/isaid_patches data/iSAID_patches
```

The expected layouts are documented in the root [README](../README.md). The
configuration files under `configs/ins` that use NWPU VHR-10 or WHU Building
retain historical absolute paths, so update their dataset roots and annotation
files before running them.
