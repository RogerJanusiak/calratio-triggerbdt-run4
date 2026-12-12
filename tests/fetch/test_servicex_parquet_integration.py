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

        _, p_value = ks_2samp(raw_finite, parquet_finite)
        if p_value <= KS_P_VALUE_MIN:
            failures.append(f"{field}: KS test p={p_value:.4g}, distributions diverge")

    assert not failures, "\n".join(failures)
