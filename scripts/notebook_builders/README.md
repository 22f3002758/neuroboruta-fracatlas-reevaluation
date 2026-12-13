# Notebook builders

These scripts generated the Kaggle notebooks in `notebooks/`. Each `build_<name>.py` combines shared code (for example `uc_fix.py` or `ts_code.py`) into a notebook and writes it, with its `kernel-metadata.json`, to a `kaggle_push_<name>/` folder for `kaggle kernels push`.

They ran from the original working folder, so their paths (`scripts/...`, `kaggle_push_...`) refer to that layout. They are kept as a record of how each notebook was made. To run the work, use the notebooks themselves.
