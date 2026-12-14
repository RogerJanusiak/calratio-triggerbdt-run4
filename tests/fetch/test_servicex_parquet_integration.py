"""Compare Run 4 signal jets from one live ServiceX file with the training parquet."""
from pathlib import Path

import awkward as ak
import matplotlib.pyplot as plt
import numpy as np
import pytest
import uproot
from scipy.stats import ks_2samp
from servicex.configuration import Configuration

from calratiotriggerbdt.fetch.check import build_histogram_figure
from calratiotriggerbdt.core.config import DEFAULT_CONFIG_FILE, load_config, parse_dataset
from calratiotriggerbdt.core.processing import build_jets, jets_near_llps, seeded_events
from calratiotriggerbdt.fetch.driver import run_fetch
from calratiotriggerbdt.fetch.query import build_sample, deliver_all, load_track_model

pytestmark = pytest.mark.servicex

TINY_TRACK_MODEL_PATH = Path(__file__).parent / "fixtures" / "tiny_track_model.json"

COMPARE_FIELDS = ["jet_pt", "jet_eta", "jet_phi", "jet_timing", "jet_emf"]

PLOT_DIR = Path(__file__).resolve().parents[2] / "test-output" / "servicex_vs_parquet"

KS_P_VALUE_MIN = 0.99  # distributions should be all but identical


def _servicex_credentials_available() -> bool:
    try:
        config = Configuration.read()
    except NameError:
        return False
    return any(endpoint.token for endpoint in config.api_endpoints)


@pytest.mark.skipif(
    not _servicex_credentials_available(),
    reason="No ServiceX credentials found (.servicex/servicex.yaml) - see README's Testing section",
)
def test_fetch_parquet_matches_raw_servicex_output_for_signal_dataset(tmp_path):
    config = load_config(DEFAULT_CONFIG_FILE)
    config.num_files = 1
    config.max_events = None
    dataset = config.signal[0]
    sample = build_sample("run4", dataset, is_signal=True, config=config)
    files = deliver_all([sample], config, fail_if_incomplete=True)["run4"]
    assert files
    with uproot.open(files[0]) as handle:
        raw = seeded_events(handle["atlas_xaod_tree"].arrays())
    assert len(raw) > 0
    matched = jets_near_llps(raw, build_jets(raw), config)
    raw_arrays = {field: ak.to_numpy(ak.flatten(raw[field][matched])) for field in COMPARE_FIELDS}

    model = load_track_model(TINY_TRACK_MODEL_PATH)
    info = parse_dataset(dataset, is_signal=True)
    output = str(tmp_path / "signal.parquet")
    n_jets = run_fetch(dataset, files, info, config, output, model=model)
    assert n_jets == len(raw_arrays["jet_pt"]) > 0
    chunk_files = sorted(tmp_path.glob("signal_*.parquet"))
    written = ak.concatenate([ak.from_parquet(p) for p in chunk_files])
    parquet_arrays = {field: ak.to_numpy(written[field]) for field in COMPARE_FIELDS}

    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    failures = []
    for field in COMPARE_FIELDS:
        raw_vals = raw_arrays[field]
        parquet_vals = parquet_arrays[field]

        raw_finite = raw_vals[np.isfinite(raw_vals)]
        parquet_finite = parquet_vals[np.isfinite(parquet_vals)]

        fig = build_histogram_figure(
            field,
            [
                ("raw ServiceX", raw_finite, np.ones_like(raw_finite), "#4C72B0"),
                ("fetch parquet", parquet_finite, np.ones_like(parquet_finite), "#DD8452"),
            ],
        )
        fig.savefig(PLOT_DIR / f"{field}.png", dpi=100)
        plt.close(fig)

        # Primary check: matched signal jets retain their order, so
        # the two sides should be the very same values in the very same order.
        if not np.allclose(parquet_vals, raw_vals, rtol=1e-6, atol=1e-9, equal_nan=True):
            failures.append(f"{field}: values differ element-by-element")
            continue

        # Missing Run 4 timing has already been checked element by element.
        if not raw_finite.size:
            continue
        _, p_value = ks_2samp(raw_finite, parquet_finite)
        if p_value <= KS_P_VALUE_MIN:
            failures.append(f"{field}: KS test p={p_value:.4g}, distributions diverge")

    assert not failures, "\n".join(failures)


@pytest.mark.skipif(not _servicex_credentials_available(), reason="ServiceX credentials required")
def test_pu200_jz_seed_and_parquet(tmp_path):
    """Compare each slice to its own inclusive ServiceX output, including L1 failures."""
    from calratiotriggerbdt.core.config import build_fetch_plan
    from calratiotriggerbdt.test.split import training_ids

    config = load_config(DEFAULT_CONFIG_FILE)
    config.output_dir = tmp_path
    plan, _ = build_fetch_plan(config.datasets(), config)
    backgrounds = [item for item in plan if not item.is_signal]
    samples = [build_sample(item.name, item.dataset, False, config) for item in backgrounds]
    delivered = deliver_all(samples, config, fail_if_incomplete=True)
    model = load_track_model(TINY_TRACK_MODEL_PATH)
    for item in backgrounds:
        files = list(delivered[item.name])
        assert len(files) == config.num_files_for(item.dataset)
        expected_ids = set()
        expected_jets = 0
        for file in files:
            with uproot.open(file) as handle:
                data = handle["atlas_xaod_tree"].arrays(
                    ["runNumber", "eventNumber", "passedPreselection", "jet_pt", "mu"]
                )
            assert 195 < ak.mean(data.mu) < 205
            assert ak.all((data.passedPreselection == 0) | (data.passedPreselection == 1))
            expected_ids.update(zip(data.runNumber.tolist(), data.eventNumber.tolist()))
            expected_jets += int(ak.sum(ak.num(data.jet_pt[data.passedPreselection == 1])))
        actual = run_fetch(item.dataset, files, item.info, config, str(item.output), model)
        assert actual == expected_jets > 0
        assert len(expected_ids) == config.max_events
        assert training_ids(tmp_path, item.dataset) == expected_ids
        rows = ak.from_parquet(next(tmp_path.glob(f"{item.output.stem}_*.parquet")))
        assert ak.all(rows.dsid == item.info.dsid)
        assert ak.all(rows.signal == 0) and ak.all(rows.is_signal == 0)
