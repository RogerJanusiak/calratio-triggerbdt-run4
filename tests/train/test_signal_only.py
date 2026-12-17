import pandas as pd
import pytest

from calratiotriggerbdt.core.processing import FEATURES, LABEL
from calratiotriggerbdt.train import training


def test_signal_only_training_uses_nonfiducial_negatives_without_jz(tmp_path, monkeypatch):
    df = pd.DataFrame({name: range(200) for name in FEATURES})
    df["dsid"] = 537850
    df["runNumber"] = df["is_signal"] = df["mcEventWeight"] = 1
    df["eventNumber"] = range(len(df))
    df[LABEL] = df["jet_pt"] = df.index % 2
    monkeypatch.setattr(training, "load_data", lambda *args, **kwargs: df.copy())
    monkeypatch.setattr(training, "NUM_BOOST_ROUND", 2)
    report = tmp_path / "training.html"
    model = training.train(tmp_path, tmp_path / "model.json", report_path=report, daod=True)
    assert "jet_width" in model.feature_names
    assert "nonfiducial LLP matches" in report.read_text()
    df[LABEL] = 1
    with pytest.raises(ValueError, match="both fiducial and nonfiducial"):
        training.train(tmp_path, tmp_path / "invalid.json", daod=True)
