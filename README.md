# CalRatio BDT for Run 4 AOD and DAOD

The `rjbdt` CLI fetches training data, trains the per-jet veto BDT, scores held-out events, and combines the reports.

| Analysis step | Where to read the code |
| --- | --- |
| Input containers, datasets, cuts and units | [calratiotriggerbdt/core/config.py](calratiotriggerbdt/core/config.py), [calratiotriggerbdt/core/samples.yaml](calratiotriggerbdt/core/samples.yaml) |
| Events and objects requested from ServiceX | [calratiotriggerbdt/fetch/query.py](calratiotriggerbdt/fetch/query.py) for training, [calratiotriggerbdt/test/queries.py](calratiotriggerbdt/test/queries.py) for evaluation |
| CalRatio cut, LLP matching and track features | [calratiotriggerbdt/core/processing.py](calratiotriggerbdt/core/processing.py) |
| Jet labels, training weights and train/validation split | [calratiotriggerbdt/fetch/processing.py](calratiotriggerbdt/fetch/processing.py), [calratiotriggerbdt/train/training.py](calratiotriggerbdt/train/training.py) |
| Current trigger and BDT decisions | [calratiotriggerbdt/test/base_emulation.py](calratiotriggerbdt/test/base_emulation.py), [calratiotriggerbdt/test/veto_emulation.py](calratiotriggerbdt/test/veto_emulation.py) |
| Event counts and JZ normalization | `_score_file` and `_combine_datasets` in [calratiotriggerbdt/test/scan.py](calratiotriggerbdt/test/scan.py), [calratiotriggerbdt/core/weighting.py](calratiotriggerbdt/core/weighting.py) |

The Python package lives in `calratiotriggerbdt/`. The [jet veto model](models/veto_bdt_aod.json) is the default training output and scoring input. For track scores, the editable checkout reads `../calratio-trackbdt-run4/models/track_pileup_xgb.json` from the sibling repository.

## Setup

Install it editable into your venv:

```bash
pip install -e ".[dev]"
```

## CERN GitLab mirror

For a CERN GitLab mirror of this repository, use GitLab’s native pull mirror for branches and tags. Check the last successful pull and any errors under **Settings → Repository → Mirroring repositories**. After a retry, compare the branch and release-tag commit IDs on GitHub and CERN GitLab. A successful tag update can accompany a failed branch update.

## Versions and saved logs

The package version is defined in `calratiotriggerbdt/__init__.py`; setuptools uses that same value for package metadata. Each fetch, train and test report records its run version and package version, along with full debug logs, stdout and stderr. Debug capture does not require `-vv`.

The run version defaults to the package version. Override it independently for a command:

```bash
rjbdt fetch --version 1.2.0-study1
rjbdt train --version 1.2.0-study1
rjbdt test --version 1.2.0-study1
```

ServiceX sample names include the input format, run version and step. For example, the same dataset uses `run4_triggerbdt_AOD_1.2.0-study1_fetch_0001_JZ2` during fetch and `run4_triggerbdt_AOD_1.2.0-study1_test_0001_JZ2` during scoring. Separate preselection queries use `preselection`. The client retries ServiceX HTTP 500 errors up to twice, retrying only affected samples when ServiceX returns per-sample errors. Scoring checkpoints also use the versioned names. Combining reports preserves the version recorded by each step, even when their versions differ. The combined page shows one report at a time with navigation pinned at the top.

Release tags must exactly match the package version, for example `1.2.0` (without a `v` prefix). The release workflow checks this match and creates a GitHub release when a matching numeric version tag is pushed. A command's `--version` label does not change the package or release version.

## `rjbdt fetch` - pull training data from ServiceX

Reads a YAML config listing signal/background datasets, submits them to ServiceX, scores tracks with the track-pileup model, and writes chunked parquet files (plus a `_n_events.json` metadata sidecar) per dataset.

```bash
rjbdt fetch -v
```

The default [sample list](calratiotriggerbdt/core/samples.yaml) contains both available PU200 signal mass points, mH125_mS35_ct1310 (537838) and mH1000_mS475_ct6039 (537850), and QCD JZ2, JZ3 and JZ4 (801167–801169). All five use ATLAS `mc23_valid` detector simulation and reconstruction tags `s4680_r17880`. AMI reports a generator energy of 13.6 TeV for these samples. Fetch submits 10 files per dataset, with 500 events per file. The event limit applies locally after delivery. The signal list was checked in Rucio on 2026-12-13 for all `mc23_valid.*mH*mS*.recon.AOD.*r17880*` datasets. Fetch without `--only` selects all five datasets; existing parquet outputs are skipped, so rerunning retries failed datasets while keeping completed data. Use fresh outputs and checkpoints when changing the sample or trigger menu.

[Fetch](calratiotriggerbdt/fetch/query.py) and [scoring](calratiotriggerbdt/test/queries.py) build separate queries. Both read uncalibrated `HLT_AntiKt4EMTopoJets_nojcalib`, `HLT_IDTrack_FS_FTF`, primary vertices and signal truth. Jet width is unavailable and becomes NaN. Jet timing is read when present and becomes NaN when missing. The recorded `L1_jJ160` after-veto decision uses CTP ID 148 and menu SMK 167914670. Check `seed_name`, `seed_ctp_id` and `seed_menu_smk` against the embedded menu before changing samples. Only the numeric settings select the bit.

By default, fetch reserves up to the first 5,000 input events per dataset for training and validation, including L1 failures, then builds features for seeded events. Signal jets must be near an LLP. Scoring counts all held-out events before applying L1 and the fiducial signal selection. Its LLP-matched efficiency differs from the inclusive emulation in the study notebook.

Fetch keeps all jets and tracks from L1-passing events so that training can record jets below threshold. Scoring transfers jets with pT ≥ 30 GeV and tracks within ΔR < 0.41 of any such jet. The BDT still uses ΔR < 0.4. Both queries keep failed-event IDs, weights and L1 decisions. By default they omit failed-event objects. Use a fresh scoring checkpoint directory when switching to these queries.

The [JZ catalog](run4-jz-catalog/datasets.csv) lists the input AOD datasets and disk replicas. The packaged `core/run4_jz.json.gz` contains all 3,916 background URLs. Verify model provenance before testing. Run `rjbdt train` on the matching fetch output to produce a fresh PU200 model.

(Uses `calratiotriggerbdt/core/samples.yaml` by default; pass `--config` to override. See `rjbdt fetch --help` for options like `--output-dir`, `--max-events`, `--num-files`, and `--only`.)

Fetch requires complete ServiceX delivery. It warns if a dataset contains fewer events than requested or if an existing smaller fetch is skipped. To keep a previous run intact, use a fresh directory for the parquet, model, reports and checkpoints. For example,

```bash
rjbdt fetch -d test-output/new/training_data -r test-output/new/fetch_report.html
rjbdt train test-output/new/training_data -o test-output/new/veto.json -r test-output/new/train_report.html
rjbdt test --training-dir test-output/new/training_data --model test-output/new/veto.json --checkpoint-dir test-output/new/checkpoints -r test-output/new/test_report.html
```

Once fetching is done, every run also writes a fetch report by default: it scans every dataset's output parquet in `output_dir` (not just what this run just fetched - so previously-skipped datasets are included too), summarizes each one (event/jet counts, signal/background split, GEV/CalRatio pass counts, sanity-check warnings), and writes a single self-contained HTML report with signal-vs-background histograms - one section per dataset, plus an aggregate section across every dataset found. Writes `pages/run4_aod_fetch_report.html` by default; pass `--report-path`/`-r` for a different location, or `--no-report` to skip it entirely.

## `rjbdt fetch clear` - delete fetched output

Deletes `rjbdt fetch`'s output files (chunked `*.parquet` + `*_n_events.json` sidecars) from a directory - anything else in the directory (like a fetch report) is left alone.

```bash
rjbdt fetch clear
```

Defaults to the fetch default output directory; pass a path to target a different one. Prompts for confirmation before deleting - pass `--yes`/`-y` to skip the prompt.

## `rjbdt train` - train the jet-level veto BDT

Trains an XGBoost model to replace the fixed-dR track veto with a jet-level BDT, from `rjbdt fetch`'s parquet output. See [calratiotriggerbdt/train/README.md](calratiotriggerbdt/train/README.md) for full details (features, weighting, train/val split).

```bash
rjbdt train -o models/veto_bdt_aod.json
```

Defaults to the fetch default output directory; pass a path to target a different one. Every run also writes `pages/run4_aod_train_report.html` by default - a self-contained report with the training log and the standard diagnostic plots (eval-metric curve, overtraining check, ROC, feature importance); pass `--no-report` to skip it, or `--report-path` for a different location.

## `rjbdt test` - score the veto BDT on held-out data

Scoring excludes training events by dataset DID, run number and event number. Point `--training-dir` to the fetch output used for the model (default `training_data/` or the configured `output_dir`). New fetch metadata records every reserved event. Older fetches exclude all IDs represented in the training parquet and verify its row count against the metadata. By default, `--all-events` requests all 4,277 configured files and scores every held-out event, which requires substantial local ServiceX cache space. Use `--limited-events` to request 30 files per dataset and score up to 10,000 held-out events per dataset. Use a fresh checkpoint directory for a new model or split. With signal alone, the report plots efficiency versus the BDT threshold alongside the baseline track veto. When JZ2 and another background slice are available, the first combined view in Fetch, Training diagnostics, Results and Datasets excludes JZ2. The next view includes all contributing backgrounds. The Training selector updates the score distributions and validation ROC on the original split using the same fitted models. The Results selector uses the chosen background mixture for both the baseline and veto BDT, including the matched cuts. Individual dataset views remain available. Choose a signal dataset to compare it with the combined background, or a background dataset to compare it with the combined signal. Each ROC includes the corresponding current-trigger operating point.

```bash
rjbdt test
# Optional bounded scan
rjbdt test --limited-events
```


### Comparing at fixed background acceptance

The nominal JZ cross sections, filter efficiencies and k-factors come from `/cvmfs/atlas.cern.ch/repo/sw/database/GroupData/dev/PMGTools/PMGxsecDB_mc23.txt` for generator tag `e8514`. AMI values for individual AOD productions differ slightly. The PMG constants match the Run 3 analysis. Each JZ contribution uses its generator weights divided by their inclusive sum for that split, multiplied by its cross section, filter efficiency, k-factor and luminosity. Events failing L1 contribute to the inclusive denominator.

Check the per-slice event counts before interpreting a weighted ROC. JZ2, JZ3 and JZ4 cover only part of the QCD spectrum. The report measures acceptance for this mixture, not an inclusive trigger rate.

With complete coverage, the report chooses the lowest scanned BDT threshold whose weighted full-trigger background acceptance stays at or below the current trigger's measured acceptance. It shows the achieved acceptance and applies that threshold to both signal views. Discrete scores can leave a gap below the target. This comparison uses the held-out background to choose the cut, so confirm the chosen cut on fresh background before quoting a rate. When the baseline accepts zero background events, the report shows a reference score near 0.75 and makes no matched-cut claim.

With both classes available, each dataset selection shows a full-trigger ROC (all held-out events in the denominator) and an after-preselection ROC (events passing the seed, with a fiducial LLP required for signal). Both use the same passing events and show the current trigger.

The scoring query retains generator weights, event IDs and the preselection decision for both classes, including events that fail the seed. Training IDs are excluded before counting either denominator. Each JZ slice is normalized using its inclusive held-out generator weight and expected yield. Its selected yield therefore includes the preselection fraction once. Signal datasets contribute equally in each view. Selected-only checkpoints lack the inclusive signal denominator. Dual-ROC runs use a separate checkpoint directory.

Workers process one file at a time in batches of 32 events to bound memory for jet–track pairs. The default uses up to four available CPUs. Override with `--workers` when appropriate.

Each file's contribution is written to `--checkpoint-dir` (default `test_checkpoints_inclusive_all/` for all events and `test_checkpoints_inclusive_limited/` for limited runs) as soon as it is scored, recording which dataset and file it came from. A rerun skips any file already recorded there and restores its saved contribution instead, so an interrupted scan resumes rather than starting over - a full `--all-events` scan is hours long, and analysis-facility pods get recycled mid-run. Resuming reproduces the uninterrupted totals exactly: restored files are folded in before any normalization, because a dataset's weight scaling depends on the sum of weights over all of its files.

If the corresponding default test checkpoint directory is absent, the command reuses the existing `results_checkpoints_inclusive_*` directory. Pass `--no-resume` to rescore everything (still writing checkpoints), or delete the directory. Before restoring checkpoints, the scanner verifies the held-out selection, the track and veto model hashes, and the scoring configuration, including the Run 4 trigger menu and seed bit. Use a fresh `--checkpoint-dir` for checkpoints created before this manifest format or for a different scoring configuration.

The test command shows progress while checking checkpoints and scoring files. Restored files count toward the total. Interactive runs show active datasets and worker counts, and redirected logs record each completed dataset.

## `rjbdt pages` - combine the reports into one file

The page builder groups the available stages under one header. Use `rjbdt pages` for AOD and `rjbdt pages --daod` for DAOD. A build with no matching inputs leaves the existing page unchanged.

The sticky toolbar keeps the dataset picker and log downloads in reach. Each step offers its debug log when recorded, and Training also offers its training log. On GitHub Pages, use **Switch to Run 3** to load the other report in place. Both repositories publish independently. The switch requires both sites to have the updated viewer. Local HTML remains standalone.

The **Datasets** tab (`#datasets`) lists the fetched samples with full Rucio `scope:name` identifiers, tags and available DSIDs. Expand a sample for event and jet counts, trigger passes, weights, warnings and background normalization. The fetch report also shows each identifier beside its plots. The catalog travels with the fetch HTML. Regenerate older fetch reports with `rjbdt fetch` before combining to include this tab.

### AOD and DAOD reports

The site root redirects to `aod.html` and preserves the selected tab. Use the AOD and DAOD selector to switch studies at the same report tab. The Run 3 switch is available on AOD only. Until the final DAOD reports are ready, keep the pending DAOD page in place.

| Stage | Default AOD file | File with `--daod` |
| --- | --- | --- |
| Fetch | `pages/run4_aod_fetch_report.html` | `pages/run4_daod_fetch_report.html` |
| Training | `pages/run4_aod_train_report.html` | `pages/run4_daod_train_report.html` |
| Test | `pages/run4_aod_test_report.html` | `pages/run4_daod_test_report.html` |
| Pages | `pages/site/aod.html` | `pages/site/daod.html` |

## Run 4 DAOD study

By default `--daod` selects only the two [PU200 JETM42 signals](calratiotriggerbdt/core/samples_daod.yaml) at `s4680_r17880_p7427`. Fetch requests one file per point and reserves up to 5,000 events each. Test reads the 13 and 11 signal files and excludes the reserved event IDs. AOD continues to use both signals and JZ2–JZ4.

Training labels jets matched to fiducial LLPs as positive and nonfiducial matches as negative. The validation AUC describes this distinction. The test report measures signal efficiency versus score cut, including the current trigger, for each mass point and their equal-weight average. The 0.75 cut is illustrative. This study cannot measure QCD rejection or select a rate-matched cut.

```bash
rjbdt fetch --daod
rjbdt train --daod
rjbdt test --daod
rjbdt pages --daod
```

Both DAOD queries read the recorded `L1_jJ160` after-veto bit from `xTrigDecision` without HLT jet matching. Both use the same SMK 167914670 and CTP ID 148 as AOD. This avoids the AnalysisBase 25.2.80 trigger menu parser failure on `gRISTRETTO`. A missing bit or unexpected menu raises an error during processing. For another seed, verify the embedded menu and set `trigger`, `seed_name`, `seed_ctp_id` and `seed_menu_smk` together. Only passing events produce training rows. Failures remain in the full-trigger denominator. DAOD fetch and test both require a trigger matching `seed_name`. Use fresh data and checkpoints when changing the seed or input collections.

DAOD uses `AntiKt4EMTopoJets`, `InDetTrackParticles`, `TruthBSMWithDecayParticles` and `AntiKt4TruthJets`. DAOD training saves `models/veto_bdt_daod.json` with width and `models/veto_bdt_daod_without_width.json` without it. AOD training drops the unavailable width feature. Scoring follows the saved feature names for compatibility with older models. DAOD defaults to `training_data_daod/` and a separate `daod/` checkpoint directory. Use the same custom `--config` throughout a study. An explicit `--report-path` overrides the stage filename.

### Compare jet width on existing DAOD inputs

If the DAOD parquet and training metadata are already available, skip fetch. Run `rjbdt train --daod` to fit both models on the same event split and weights. A custom `--output` also sets the companion filename by adding `_without_width` before the extension.

Run `rjbdt test --daod` with the same config, version, file limits and ServiceX cache as the original DAOD study. Pass the primary filename to `--model` if customized. Both scans share one delivery. A cache miss may still require a transform. Each model has its own scoring checkpoints and the report checks that the held-out selections agree.

The signal-only report overlays the two efficiency curves and gives both efficiencies at the same illustrative score cut. When JZ samples are included, the report overlays both ROCs and shows the signal efficiency difference in percentage points (with minus without width). Each model uses its lowest scanned cut satisfying the current trigger’s background acceptance limit. Incomplete coverage or a nonpositive measured limit suppresses the matched comparison.

Keep `training_data_daod/` free of older background chunks. Use distinct output and checkpoint directories for the optional [signal plus JZ config](calratiotriggerbdt/core/samples_daod_with_jz.yaml), passed with `--config` at each stage.

By default, each query transfers jets, tracks and truth objects only for events passing L1. It keeps event IDs, weights and the recorded decision for failures so they still contribute to the full-trigger denominator. Both width variants share the same scoring delivery. Set `skip_failed_objects: false` to include objects from failed events. Scoring cuts still apply.

Commit the updated file under `pages/site/` and merge its pull request to publish it.

The individual reports in `pages/` are gitignored. GitHub Actions runs the offline tests on pull requests and pushes to `main`. After the tests pass on `main`, it deploys `pages/site/` to GitHub Pages. Set the publishing source to **GitHub Actions** under **Settings → Pages**. Use `--fetch-report`, `--train-report`, and `--test-report` for custom input paths or `--output` for a different combined file.

## Testing

```bash
pytest
```

Merge requests and the default branch run the offline suite with `pytest -m "not servicex"`.

To run the live ServiceX integration tests locally, use `pytest -m servicex` with your
usual ServiceX credentials. The signal check queries one PU200 file, compares the fetched parquet
with the ServiceX output, and writes plots to `test-output/servicex_vs_parquet/`.
The JZ check reads the ten training files for each background slice and verifies the seed, pileup, identifiers, labels and jet counts against the ServiceX outputs.
