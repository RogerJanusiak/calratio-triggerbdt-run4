import pytest

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.fetch.query import build_query
from calratiotriggerbdt.test.queries import get_full_query


@pytest.mark.parametrize("signal", [True, False])
def test_run4_aod_selection(signal):
    config = FetchConfig()
    fetch = build_query(config, signal).generate_selection_string()
    score = get_full_query(config, signal).generate_selection_string()
    assert "DeltaR" not in fetch and "30.0" not in fetch
    assert "DeltaR" in score and "0.41" in score and "30.0" in score
    for selection in (fetch, score):
        assert selection.count("(call Select ") == 2
        assert selection.count("(call l1_tav_decision ") == 5
        assert "(call Where " not in selection
        assert "hasJetAndTrackInputs" in selection
        for expected in ("HLT_AntiKt4EMTopoJets_nojcalib", "HLT_IDTrack_FS_FTF",
                         "l1_tav_decision 148 167914670", "xTrigDecision", "passedPreselection"):
            assert expected in selection
        assert ("llp_Lxy" in selection) == signal
        assert "TrigDecisionTool" not in selection
        assert "timingAcc.isAvailable(*input_jet)" in selection
        assert "quiet_NaN()" in selection
        assert 'getAttribute<float>("Timing")' not in selection


def test_menu_and_container_override():
    config = FetchConfig(seed_ctp_id=42, seed_menu_smk=1234, jet_container="OtherJets")
    selection = build_query(config, True).generate_selection_string()
    assert "l1_tav_decision 42 1234" in selection
    assert "OtherJets" in selection


def test_missing_width_becomes_nan():
    import awkward as ak
    import numpy as np
    from calratiotriggerbdt.core.config import MISSING_JET_WIDTH
    from calratiotriggerbdt.core.processing import build_jets

    chunk = ak.Array({"jet_pt": [[40.0]], "jet_eta": [[0.1]], "jet_phi": [[0.2]],
                      "jet_timing": [[1.0]], "jet_width": [[MISSING_JET_WIDTH]], "jet_emf": [[0.1]]})
    assert np.isnan(ak.to_numpy(ak.flatten(build_jets(chunk).width))[0])


def test_aod_has_no_truth_jet_container_so_the_stream_is_always_empty():
    c = FetchConfig().containers

    assert c.truth_jets is None
    assert c.truth_jet_source == c.jets  # nothing new is requested from the file
    assert c.truth_jet_pt_floor > 1e20  # no jet can pass, so truth_jet_pt is []


def test_training_and_scoring_use_disjoint_inclusive_windows(tmp_path, monkeypatch):
    import awkward as ak
    import numpy as np
    import uproot

    from calratiotriggerbdt.core.config import DEFAULT_CONFIG_FILE, load_config, parse_dataset, sanitize_for_filename
    from calratiotriggerbdt.fetch.driver import run_fetch
    from calratiotriggerbdt.test import veto_emulation
    from calratiotriggerbdt.test.scan import _score_file
    from calratiotriggerbdt.test.split import heldout_files
    from tests.fetch.test_processing import make_full_chunk, load_tiny_track_model

    cfg = load_config(DEFAULT_CONFIG_FILE)
    cfg.max_events = 2
    dataset = cfg.signal[0]
    path = tmp_path / "input.root"
    data = ak.concatenate([make_full_chunk(True)] * 4)
    data["jet_width"] = ak.full_like(data.jet_pt, -999.)
    data["truth_jet_pt"] = data.jet_pt[:, :0]
    data["eventNumber"] = [1, 2, 3, 4]
    data["passedPreselection"] = [0, 1, 1, 0]
    with uproot.recreate(path) as f:
        f.mktree("atlas_xaod_tree", {k: data[k] for k in data.fields})

    model = load_tiny_track_model()
    output = tmp_path / (sanitize_for_filename(dataset) + ".parquet")
    assert run_fetch(dataset, [path], parse_dataset(dataset, True), cfg, str(output), model) == 2
    assert ak.from_parquet(next(tmp_path.glob("*.parquet"))).eventNumber.tolist() == [2, 2]

    [(file, entries)] = heldout_files([path], tmp_path, dataset, True, include_unselected=True)
    assert entries.tolist() == [2, 3]
    monkeypatch.setattr(veto_emulation, "_track_model", model)
    monkeypatch.setattr(veto_emulation, "_veto_bdt", None)
    result = _score_file(dataset, True, file, entries, True, np.array([0.5]), cfg)
    assert result["inclusive_count"] == 2
    assert result["event_count"] == 1


@pytest.mark.parametrize("signal", [True, False])
@pytest.mark.parametrize("jet_pt, track_eta", [(29.0, 0.01), (30.0, 2.0), (50.0, 0.01)])
def test_scoring_reduction_preserves_weights_and_decisions(monkeypatch, signal, jet_pt, track_eta):
    import awkward as ak
    import numpy as np
    from calratiotriggerbdt.test import scan, veto_emulation
    from tests.fetch.test_processing import make_full_chunk, load_tiny_track_model

    dataset = "mc:mc.mH125_mS55_ct5320" if signal else "mc.999999.JZ2.deriv"
    rows = make_full_chunk(signal)
    rows["passedPreselection"] = [1]
    rows["hasJetAndTrackInputs"] = [True]
    rows["jet_pt"] = [[jet_pt, 5.0]]
    rows["track_eta"] = [[track_eta]]
    monkeypatch.setattr(veto_emulation, "_track_model", load_tiny_track_model())
    monkeypatch.setattr(veto_emulation, "_veto_bdt", None)

    def score(data):
        monkeypatch.setattr(scan, "selected_batches", lambda *_: [data])
        return scan._score_file(dataset, signal, "input", None, True,
                                np.array([0.0, 0.5, 1.0]))

    reduced = ak.copy(rows)
    for key in rows.fields:
        if key.startswith("jet_"):
            reduced[key] = rows[key][rows.jet_pt >= 30.0]
        elif key.startswith("track_") and (jet_pt < 30.0 or track_eta > 0.41):
            reduced[key] = rows[key][:, :0]
    before, after = score(rows), score(reduced)
    assert before["event_count"] == after["event_count"] == 1
    for counter in ("trigger_counter", "veto_counter"):
        assert before[counter].total_weight == after[counter].total_weight
        np.testing.assert_allclose(before[counter].fired_weight, after[counter].fired_weight)
