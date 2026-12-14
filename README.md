# CalRatio BDT for Run 4 AOD

The `rjbdt` CLI fetches training data, trains the per-jet veto BDT, scores held-out events, and combines the reports.

| Analysis step | Where to read the code |
| --- | --- |
| Input containers, datasets, cuts and units | [calratiotriggerbdt/core/config.py](calratiotriggerbdt/core/config.py), [calratiotriggerbdt/core/samples.yaml](calratiotriggerbdt/core/samples.yaml) |
| Events and objects requested from ServiceX | [calratiotriggerbdt/fetch/query.py](calratiotriggerbdt/fetch/query.py) for training, [calratiotriggerbdt/test/queries.py](calratiotriggerbdt/test/queries.py) for evaluation |
| CalRatio cut, LLP matching and track features | [calratiotriggerbdt/core/processing.py](calratiotriggerbdt/core/processing.py) |
| Jet labels, training weights and train/validation split | [calratiotriggerbdt/fetch/processing.py](calratiotriggerbdt/fetch/processing.py), [calratiotriggerbdt/train/training.py](calratiotriggerbdt/train/training.py) |
| Current trigger and BDT decisions | [calratiotriggerbdt/test/base_emulation.py](calratiotriggerbdt/test/base_emulation.py), [calratiotriggerbdt/test/veto_emulation.py](calratiotriggerbdt/test/veto_emulation.py) |
| Event counts and JZ normalization | `_score_file` and `_combine_datasets` in [calratiotriggerbdt/test/scan.py](calratiotriggerbdt/test/scan.py), [calratiotriggerbdt/core/weighting.py](calratiotriggerbdt/core/weighting.py) |

The Python package lives in `calratiotriggerbdt/`. The [jet veto model](models/veto_bdt_xgb.json) is the default training output and scoring input. For track scores, the editable checkout reads `../calratio-trackbdt-run4/models/track_pileup_xgb.json` from the sibling repository.

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## Versions and saved logs

The package version is defined in `calratiotriggerbdt/__init__.py`; setuptools uses that same value for package metadata. Each fetch, train and test report records its run version and package version, along with full debug logs, stdout and stderr. Debug capture does not require `-vv`.

The run version defaults to the package version. Override it independently for a command:

```bash
rjbdt fetch --version 1.0.0-study1
rjbdt train --version 1.0.0-study1
rjbdt test --version 1.0.0-study1
```

ServiceX sample names include that run version, for example `run4_triggerbdt_1.0.0-study1_0001_JZ2`. Scoring checkpoints also use the versioned names. Combining reports preserves the version recorded by each step, even when their versions differ. The combined page shows one report at a time with navigation pinned at the top.

Release tags must exactly match the package version, for example `1.0.0` (without a `v` prefix). The release workflow checks this match and creates a GitHub release when a matching numeric version tag is pushed. A command's `--version` label does not change the package or release version.

## `rjbdt fetch` - pull training data from ServiceX

Reads a YAML config listing signal/background datasets, submits them to ServiceX, scores tracks with the track-pileup model, and writes chunked parquet files (plus a `_n_events.json` metadata sidecar) per dataset.

```bash
rjbdt fetch -v
```

The default [sample list](calratiotriggerbdt/core/samples.yaml) contains PU200 signal files (DSID 537850). By default, fetch submits the first 10 files to ServiceX (about 500 events each). The event limit applies locally after delivery. The full scoring run reads all listed files and excludes the reserved events. Use a fresh output directory and checkpoints for a new input sample or menu.

Both commands use [the same inclusive query](calratiotriggerbdt/core/aod.py). It reads uncalibrated `HLT_AntiKt4EMTopoJets_nojcalib`, `HLT_IDTrack_FS_FTF`, primary vertices and signal truth. Jet width is unavailable and becomes NaN. Jet timing is read when present and becomes NaN when missing. The recorded `L1_jJ160` after-veto decision uses CTP ID 148 and menu SMK 167914670. Check `seed_name`, `seed_ctp_id` and `seed_menu_smk` against the embedded menu before changing samples. Only the numeric settings select the bit.

By default, fetch reserves up to the first 5,000 input events per dataset for training and validation, including L1 failures, then builds features for seeded events. Signal jets must be near an LLP. Scoring counts all held-out events before applying L1 and the fiducial signal selection. Its LLP-matched efficiency differs from the inclusive emulation in the study notebook.

**Training and ROC analysis require Run 4 background samples and their cross sections.** Add them under `samples.background` and `background_xsec` in a custom YAML file. The bundled veto model is inherited from Run 3 and has not been retrained for PU200.

(Uses `calratiotriggerbdt/core/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

Fetch requires complete ServiceX delivery. It warns if a dataset contains fewer events than requested or if an existing smaller fetch is skipped. To keep a previous run intact, use a fresh directory for the parquet, model, reports and checkpoints. For example,

```bash
rjbdt fetch -d test-output/new/training_data -r test-output/new/fetch_report.html
rjbdt train test-output/new/training_data -o test-output/new/veto.json -r test-output/new/train_report.html
rjbdt test --training-dir test-output/new/training_data --model test-output/new/veto.json --checkpoint-dir test-output/new/checkpoints -r test-output/new/test_report.html
```

Once fetching is done, every run also writes a fetch report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `pages/fetch_report.html` by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a fetch report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [calratiotriggerbdt/train/README.md](calratiotriggerbdt/train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train -o models/veto_bdt_xgb.json
```

Defaults to the fetch default output directory; pass a path to target a different one. Every run also writes `pages/train_report.html` by default - a self-contained report with the training log and the standard diagnostic plots (eval-metric curve, overtraining check, ROC, feature importance); pass `--no-report` to skip it, or `--report-path` for a different location.

## `rjbdt test` - score the veto BDT on held-out data

Scoring excludes training events by dataset DID, run number and event number. Point `--training-dir` to the fetch output used for the model (default `training_data/` or the configured `output_dir`). New fetch metadata records every reserved event. Older fetches exclude all IDs represented in the training parquet and verify its row count against the metadata. By default, the command scores every eligible event in every available file. Use `--limited-events` to take up to 10,000 eligible events per dataset in sorted file order. With signal alone, the report plots efficiency versus the BDT threshold alongside the baseline track veto. With background, the ROC dropdown opens on all datasets combined. Choose a signal dataset to compare it with the combined background, or a background dataset to compare it with the combined signal. Each ROC includes the corresponding current-trigger operating point.

```bash
rjbdt test
rjbdt test --limited-events
```


### Comparing at fixed background acceptance

The bundled PU200 input is signal only. Negative jets from this sample cannot measure QCD rejection. The report shows the BDT at 0.75 for illustration until background data are present.

For a QCD study, copy the bundled YAML and add compatible Run 4 PU200 JZ AOD dataset names under `samples.background`. Supply verified replicas under `file_lists` or use Rucio DIDs. Each dataset name must include its six-digit DSID. Provide numeric DSID entries in `background_xsec` with `cross_section_pb`, `filter_efficiency` and optionally `k_factor`. Use the same trigger menu and containers as signal. Pass the same `--config` to fetch, train and test in a fresh run. Reserve additional files for held-out scoring.

With complete coverage, the report chooses the lowest scanned BDT threshold whose weighted full-trigger background acceptance stays at or below the current trigger's measured acceptance. It shows the achieved acceptance and applies that threshold to both signal views. Discrete scores can leave a gap below the target. This comparison uses the held-out background to choose the cut, so confirm the chosen cut on fresh background before quoting a rate. No matched cut is reported when the baseline accepts zero background events.

With both classes available, each dataset selection shows a full-trigger ROC (all held-out events in the denominator) and an after-preselection ROC (events passing the seed, with a fiducial LLP required for signal). Both use the same passing events and show the current trigger. The “All datasets except JZ1” option shows both ROCs with all contributing signal datasets.

The scoring query retains generator weights, event IDs and the preselection decision for both classes, including LLP truth for signal failing the seed. Training IDs are excluded before counting either denominator. Each JZ slice is normalized using its inclusive held-out generator weight and expected yield. Its selected yield therefore includes the preselection fraction once. Signal datasets contribute equally in each view. Selected-only checkpoints lack the inclusive signal denominator. Dual-ROC runs use a separate checkpoint directory.

Work is split one **file** per worker process, so a single large dataset uses the whole pool rather than one core, and only one file's events are ever in memory at a time. `--workers` defaults to the CPU quota this process is actually allowed (a cgroup quota on a cluster pod, not the node's core count), since oversubscribing makes every worker slower and multiplies memory.

Each file's contribution is written to `--checkpoint-dir` (default `test_checkpoints_inclusive_all/` for all events and `test_checkpoints_inclusive_limited/` for limited runs) as soon as it is scored, recording which dataset and file it came from. A rerun skips any file already recorded there and restores its saved contribution instead, so an interrupted scan resumes rather than starting over - a full `--all-events` scan is hours long, and analysis-facility pods get recycled mid-run. Resuming reproduces the uninterrupted totals exactly: restored files are folded in before any normalization, because a dataset's weight scaling depends on the sum of weights over all of its files.

If the corresponding default test checkpoint directory is absent, the command reuses the existing `results_checkpoints_inclusive_*` directory. Pass `--no-resume` to rescore everything (still writing checkpoints), or delete the directory. Changing the score cuts or the veto model makes existing checkpoints meaningless, so a manifest of those inputs is verified on resume and a mismatch is refused rather than silently mixed.

The test command shows progress while checking checkpoints and scoring files. Restored files count toward the total. Interactive runs show active datasets and worker counts, and redirected logs record each completed dataset.

## `rjbdt pages` - combine the reports into one file

Combines whichever of the three reports above exist (`pages/fetch_report.html`, `pages/train_report.html`, `pages/test_report.html`) into a single self-contained HTML file: one shared header with navigation pinned at the top, showing one report at a time with a short "what this page shows" description. Each step retains its recorded version and debug logs. Plots offer Copy and Download buttons. Missing reports are skipped. When the default test report is absent, `rjbdt pages` also looks for the legacy `pages/results_report.html`.

```bash
rjbdt pages
```

The individual reports in `pages/` are gitignored. To publish a snapshot, run `rjbdt pages` and commit `pages/site/index.html`. GitHub Actions runs the offline tests on pull requests and pushes to `main`. After the tests pass on `main`, it deploys `pages/site/` to GitHub Pages. Set the publishing source to **GitHub Actions** under **Settings → Pages**. Use `--fetch-report`, `--train-report`, and `--test-report` for custom input paths or `--output` for a different combined file.

## Testing

```bash
pytest
```

Merge requests and the default branch run the offline suite with `pytest -m "not servicex"`.

To run the live ServiceX integration test locally, use `pytest -m servicex` with your
usual ServiceX credentials. The test queries one PU200 signal file, compares the fetched parquet
with the ServiceX output, and writes plots to `test-output/servicex_vs_parquet/`.
