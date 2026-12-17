# Shared analysis code

- `config.py` reads `samples.yaml` and the AOD file lists, resolves dataset settings and builds the fetch plan.
- `query.py` handles ServiceX delivery and the recorded L1 decision. `aod.py` defines the event schema and output columns. [Fetch](../fetch/query.py) and [scoring](../test/queries.py) select their own objects.
- `processing.py` defines the veto BDT input columns and builds the jet and track features used in training and scoring.
- `weighting.py` computes background cross-section weights and per-dataset signal normalization.
- `report.py` contains plotting and HTML helpers shared by the reports.

See the [package README](../../README.md) for the commands that use these modules.
