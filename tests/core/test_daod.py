import pytest
import typer

from calratiotriggerbdt.core.config import (
    DEFAULT_CONFIG_FILE, DEFAULT_DAOD_OUTPUT_DIR, FetchConfig, load_study_config,
)
from calratiotriggerbdt.fetch.query import build_sample
from calratiotriggerbdt.test.queries import build_samples


@pytest.mark.parametrize("signal", [True, False])
def test_daod_fetch_and_scoring_projections(signal):
    cfg = FetchConfig(input_format="daod")
    did = "mc23_valid:mc23_valid.537850.mH1000_mS475_ct6039.deriv.DAOD_LLP1.test"
    (cfg.signal if signal else cfg.background).append(did)
    fetch = build_sample("0001_mH1000_mS475_ct6039", did, signal, cfg)
    [score] = build_samples(cfg)
    assert "_DAOD_" in fetch.Name and "_fetch_" in fetch.Name
    assert "_DAOD_" in score.Name and "_test_" in score.Name
    training = fetch.Query.generate_selection_string()
    scoring = score.Query.generate_selection_string()
    assert "DeltaR" not in training and "30.0" not in training
    assert "DeltaR" in scoring and "0.41" in scoring and "30.0" in scoring
    for query in (training, scoring):
        # One TopLevelEvent projection and one output dictionary.
        assert query.count("(call Select ") == 2
        for token in ("AntiKt4EMTopoJets", "InDetTrackParticles", "AntiKt4TruthJets",
                      "passedPreselection", "'Width'", "jet_width"):
            assert token in query
        assert ("llp_Lxy" in query) == signal
        assert "l1_tav_decision 148 167914670" in query
        assert "xTrigDecision" in query
        assert "TrigDecisionTool" not in query and "xAODConfigTool" not in query
        assert "tdt_chain_fired" not in query and "tdt_jet_passed" not in query


def test_daod_requires_trigger():
    cfg = FetchConfig(input_format="daod", trigger=None)
    with pytest.raises(ValueError, match="DAOD requires a trigger"):
        build_sample("signal", "mc23_valid:mc23_valid.537850.deriv.DAOD_LLP1.test", True, cfg)


def test_daod_seed_override_requires_matching_label():
    cfg = load_study_config(None, True)
    cfg.trigger = "L1_other"
    with pytest.raises(ValueError, match="seed_name"):
        build_samples(cfg)
    cfg.seed_name = cfg.trigger
    cfg.seed_ctp_id, cfg.seed_menu_smk = 42, 1234
    assert "l1_tav_decision 42 1234" in build_samples(cfg)[0].Query.generate_selection_string()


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
    assert not daod.background and not daod.background_xsec
    assert daod.signal and len(daod.signal) == len(aod.signal) == 2
    assert [len(sample.Dataset.files) for sample in build_samples(daod)] == [1, 1]
    daod.num_files = None
    assert [len(sample.Dataset.files) for sample in build_samples(daod)] == [13, 11]
    assert all("JZ" not in sample.Name for sample in build_samples(daod))
    full = load_study_config(DEFAULT_CONFIG_FILE.with_name("samples_daod_with_jz.yaml"), True)
    assert full.signal == daod.signal
    assert full.background_xsec == aod.background_xsec
    assert [parse_dataset(*d) for d in full.datasets()] == [parse_dataset(*d) for d in aod.datasets()]
    assert [len(set(daod.file_lists[d])) for d, _ in full.datasets()] == [13, 11, 159, 77, 85]
    for did, _ in full.datasets():
        assert "s4680_r17880_p7427" in did
        tid = did.split("_tid")[1].split("_")[0]
        assert all(f"/DAOD_JETM42.{tid}." in url for url in daod.file_lists[did])


def test_default_object_filter_preserves_inclusive_fields_and_can_be_disabled():
    cfg = load_study_config(None, True)
    query = build_samples(cfg)[0].Query.generate_selection_string()
    cfg.skip_failed_objects = False
    original = build_samples(cfg)[0].Query.generate_selection_string()
    assert query != original
    # Keep the event decision in both modes. Only the default gates all four collections.
    assert query.count("(call l1_tav_decision ") == 5
    assert original.count("(call l1_tav_decision ") == 1
    assert "(call Where " not in query
    for field in ("eventNumber", "runNumber", "mcEventWeight", "passedPreselection"):
        assert field in query


def test_signal_only_directory_refuses_old_background_chunks(tmp_path):
    from calratiotriggerbdt.core.config import sanitize_for_filename, validate_study_directory

    cfg = load_study_config(None, True)
    stem = sanitize_for_filename(cfg.signal[0])
    (tmp_path / f"{stem}_000.parquet").touch()
    (tmp_path / f"{stem}_n_events.json").touch()
    validate_study_directory(cfg, tmp_path)
    (tmp_path / "JZ2_000.parquet").touch()
    with pytest.raises(typer.BadParameter, match="signal-only"):
        validate_study_directory(cfg, tmp_path)
