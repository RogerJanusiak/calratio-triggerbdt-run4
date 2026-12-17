import numpy as np
import pytest

from calratiotriggerbdt.test import report
from calratiotriggerbdt.test.utils import WeightedCounter


def test_reject_mismatched_events(tmp_path):
    scan = dict(heldout_digest="original", event_counts={}, inclusive_counts={})
    with pytest.raises(ValueError, match="identical held-out"):
        report.render_report(scan, tmp_path / "paired.html", without_width=dict(scan, heldout_digest="other"))


def test_width_comparison_selects_cuts_independently():
    def counter(values):
        result = WeightedCounter(len(values))
        result.total_weight = 100
        result.fired_weight[:] = values
        return result

    primary = (counter([90, 60, 45]), counter([20, 10, 5]), counter([50]), counter([10]))
    companion = (counter([95, 70, 55]), counter([30, 11, 8]))
    table = report._width_comparison("Full trigger", [.1, .2, .3], primary, companion)
    assert "+5.0000 percentage points" in table
    assert "With jet width</td><td>0.2" in table
    assert "Without jet width</td><td>0.3" in table


def test_width_roc_draws_both_models_and_current_trigger():
    import matplotlib.pyplot as plt

    current = WeightedCounter()
    current.add(np.ones(2), [np.array([True, False])])
    other = WeightedCounter()
    other.add(np.ones(2), [np.array([True, True])])
    fig = report.build_roc_figure(current, current, current, current, True, without_width=(other, current))
    try:
        axes = fig.axes[0]
        labels = axes.get_legend_handles_labels()[1]
        assert labels[:2] == ["With jet width", "Without jet width"]
        assert labels[2].startswith("Current trigger")
        assert axes.containers[1].lines[0].get_ydata()[0] == 1.0
    finally:
        plt.close(fig)


def test_paired_report_shows_both_stages_and_suppresses_incomplete_matches(tmp_path):
    from copy import deepcopy

    def counter(passes):
        value = WeightedCounter()
        value.total_weight = value.total_weight_sq = 100
        value.fired_weight[:] = value.fired_count[:] = passes
        return value

    signal, background, base_s, base_b = map(counter, (45, 8, 30, 10))
    view = dict(veto_signal=signal, veto_background=background,
                current_trigger_signal=base_s, current_trigger_background=base_b,
                per_dataset={"sig": (True, base_s, signal), "bg": (False, base_b, background)})
    scan = dict(view, full_trigger=view, heldout_digest="same", score_cuts=np.array([0.5]),
                inclusive_counts={"sig": 100, "bg": 100}, event_counts={"sig": 100, "bg": 100},
                signal_datasets=["sig"], dataset_status={"sig": "Scored", "bg": "Scored"},
                preselection_trigger=None, all_events=True,
                fiducial=dict(lxy_min=0, lxy_max=1, pt_min=0, abs_eta_max=1, matched_jet_delta_r=0.4))
    companion = deepcopy(scan)
    companion["veto_signal"].fired_weight[:] = 40
    path = tmp_path / "report.html"
    report.render_report(scan, path, without_width=companion)
    for stage in ("Full trigger", "After preselection"):
        assert path.read_text().count(f"{stage} · Jet width effect +5.0000 percentage points") == 3
    scan["file_coverage"] = {"bg": (1, 2)}
    report.render_report(scan, path, without_width=companion)
    assert "Incomplete dataset coverage" in path.read_text()
    assert "Jet width effect" not in path.read_text()


def test_signal_only_comparison_reports_both_efficiencies(tmp_path):
    from copy import deepcopy

    signal = WeightedCounter(2)
    signal.add([1., 1.], [[True, True], [True, False]])
    current = WeightedCounter()
    current.add([1., 1.], [[True, False]])
    scan = dict(veto_signal=signal, veto_background=WeightedCounter(2),
                current_trigger_signal=current, current_trigger_background=WeightedCounter(),
                signal_datasets=["sig"], dataset_status={"sig": "Scored"},
                per_dataset={"sig": (True, current, signal)}, score_cuts=np.array([0.2, 0.75]),
                preselection_trigger="L1_jJ160", all_events=True, heldout_digest="same",
                event_counts={"sig": 2}, inclusive_counts={"sig": 2}, file_coverage={"sig": (13, 13)},
                fiducial=dict(lxy_min=0, lxy_max=1, pt_min=0, abs_eta_max=1, matched_jet_delta_r=0.4))
    scan["full_trigger"] = scan.copy()
    other = deepcopy(scan)
    other["veto_signal"].fired_weight[1] = 2
    path = tmp_path / "signal.html"
    report.render_report(scan, path, without_width=other)
    document = path.read_text()
    assert document.count("With jet width</td><td>50.0000%") == 4
    assert document.count("Without jet width</td><td>100.0000%") == 4
    assert "background acceptance" not in document.lower()
    assert "13 / 13" in document
