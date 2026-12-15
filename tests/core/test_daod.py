import pytest
import typer

from calratiotriggerbdt.core.config import (
    DEFAULT_CONFIG_FILE, DEFAULT_DAOD_OUTPUT_DIR, FetchConfig, load_study_config,
)
from calratiotriggerbdt.fetch.query import build_sample
from calratiotriggerbdt.test.queries import build_samples


@pytest.mark.parametrize("signal", [True, False])
@pytest.mark.parametrize("trigger", ["L1_jJ160", None])
def test_daod_shared_inclusive_projection(signal, trigger):
    cfg = FetchConfig(input_format="daod", trigger=trigger)
    did = "mc23_valid:mc23_valid.537850.mH1000_mS475_ct6039.deriv.DAOD_LLP1.test"
    (cfg.signal if signal else cfg.background).append(did)
    fetch = build_sample("0001_mH1000_mS475_ct6039", did, signal, cfg)
    [score] = build_samples(cfg)
    assert fetch.Name == score.Name and "_DAOD_" in score.Name
    query = fetch.Query.generate_selection_string()
    assert query == score.Query.generate_selection_string()
    for token in ("AntiKt4EMTopoJets", "InDetTrackParticles", "AntiKt4TruthJets",
                  "passedPreselection", "'Width'", "jet_width"):
        assert token in query
    assert ("llp_Lxy" in query) == signal
    assert ("tdt_chain_fired" in query) == bool(trigger)
    assert ("L1_jJ160" in query) == bool(trigger)
    assert "tdt_jet_passed" not in query and "l1_tav_decision" not in query


def test_daod_study_rejects_aod_inputs(tmp_path):
    with pytest.raises(typer.BadParameter):
        load_study_config(DEFAULT_CONFIG_FILE, True)
    path = tmp_path / "config.yaml"
    path.write_text("samples:\n  signal: [mc23_valid.537850.recon.AOD.test]\n")
    with pytest.raises(typer.BadParameter):
        load_study_config(path, True)
    path.write_text("input_format: daod\ntrigger: null\nsamples:\n  signal: [local]\n")
    with pytest.raises(typer.BadParameter):
        load_study_config(path, False)
    cfg = load_study_config(path, True)
    assert cfg.trigger is None and cfg.output_dir == DEFAULT_DAOD_OUTPUT_DIR


def test_default_daod_replica_lists_match_aod_points():
    from calratiotriggerbdt.core.config import parse_dataset

    aod = load_study_config(None, False)
    daod = load_study_config(None, True)
    assert daod.background_xsec == aod.background_xsec
    assert [parse_dataset(*d) for d in daod.datasets()] == [parse_dataset(*d) for d in aod.datasets()]
    assert [len(set(daod.file_lists[d])) for d, _ in daod.datasets()] == [13, 11, 159, 77, 85]
    for did, _ in daod.datasets():
        assert "s4680_r17880_p7427" in did
        tid = did.split("_tid")[1].split("_")[0]
        assert all(f"/DAOD_JETM42.{tid}." in url for url in daod.file_lists[did])
