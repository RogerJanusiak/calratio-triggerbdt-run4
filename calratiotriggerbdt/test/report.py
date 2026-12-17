import html
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from calratiotriggerbdt.core.report import figure_to_data_uri, write_report
from calratiotriggerbdt.test.utils import WeightedCounter, colors
from calratiotriggerbdt.core.config import parse_dataset


def build_roc_figure(
    signal, background, current_signal, current_background, preselection, *,
    title="After preselection", x_window=0.001, without_width=None,
) -> Figure:
    import matplotlib.pyplot as plt

    signal_efficiency, signal_efficiency_error = signal.efficiency()
    background_acceptance, background_acceptance_error = background.efficiency()
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = current_signal.efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = current_background.efficiency()

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.errorbar(
        background_acceptance,
        signal_efficiency,
        xerr=background_acceptance_error,
        yerr=signal_efficiency_error,
        fmt="o-",
        color=colors["track"],
        linewidth=2,
        markersize=5,
        capsize=3,
        label="Veto BDT scan" if without_width is None else "With jet width",
    )

    if without_width is not None:
        other_signal, other_background = without_width
        y, dy = other_signal.efficiency()
        x, dx = other_background.efficiency()
        ax.errorbar(x, y, xerr=dx, yerr=dy, fmt="s--", color=colors["calratio"],
                    markersize=4, capsize=2, label="Without jet width")

    ax.errorbar(
        [current_trigger_background_acceptance[0]],
        [current_trigger_signal_efficiency[0]],
        xerr=[current_trigger_background_acceptance_error[0]],
        yerr=[current_trigger_signal_efficiency_error[0]],
        fmt="*",
        color=colors["l1"],
        markersize=15,
        capsize=3,
        zorder=6,
        label="Current trigger (GEV+CalRatio+track veto)",
    )

    trigger_upper = current_trigger_background_acceptance[0] + current_trigger_background_acceptance_error[0]
    ax.set_xlim(0, max(x_window, 1.1 * trigger_upper))
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
    ax.set_xlabel("Background acceptance after preselection" if preselection else "Background acceptance")
    ax.set_ylabel("Fiducial signal event efficiency" if preselection else "Signal event efficiency")
    ax.set_title(f"{title} ROC (held-out data)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    return fig


def operating_point_rows(scan):
    """Choose a discrete cut from background alone, then use it in both views."""
    full = scan["full_trigger"]
    cuts = np.asarray(scan["score_cuts"])
    background = full["veto_background"]
    current = full["current_trigger_background"]
    if full["veto_signal"].total_weight <= 0:
        return [("BDT comparison", "No held-out signal available.")]
    rows = []
    matched = False
    if current.total_weight <= 0 or background.total_weight <= 0:
        index = int(np.argmin(abs(cuts - 0.75)))
        rows.append(("BDT reference cut", f"{cuts[index]:.6g} (illustrative only, no background sample)"))
    else:
        incomplete = any(requested is not None and received < requested
                         for received, requested in scan.get("file_coverage", {}).values())
        if incomplete or any(status != "Scored" for status in scan["dataset_status"].values()):
            return [("BDT comparison", "Incomplete dataset coverage. No matched cut reported.")]
        target = current.efficiency()[0][0]
        acceptance, error = background.efficiency()
        if target <= 0:
            index = int(np.argmin(abs(cuts - 0.75)))
            rows.extend([
                ("BDT comparison", "No measured positive background acceptance for the current trigger. "
                 "Zero observed events cannot establish an equal-acceptance threshold."),
                ("BDT reference cut", f"{cuts[index]:.6g} (illustrative only)"),
            ])
        else:
            allowed = np.flatnonzero(acceptance <= target)
            if not len(allowed):
                return [("BDT comparison", "No scanned threshold meets the background limit.")]
            index = allowed[np.argmin(cuts[allowed])]
            matched = True
            rows.extend([
                ("Full-trigger background limit", f"{target:.5%} (current trigger)"),
                ("Minimum BDT score meeting the limit", f"{cuts[index]:.6g}"),
            ])
        passing = background.fired_count[index]
        measured = f"{acceptance[index]:.5%} ± {error[index]:.5%}" if passing else "No observed passes"
        rows.append(("BDT background acceptance", f"{measured} ({passing:,} passing events)"))
    for label, view in (("Full trigger", full), ("After preselection", scan)):
        if view["veto_signal"].total_weight <= 0:
            continue
        eff, err = view["veto_signal"].efficiency()
        baseline = view["current_trigger_signal"].efficiency()[0][0]
        value = f"{eff[index]:.3%} ± {err[index]:.3%}"
        if matched:
            value += f" ({100 * (eff[index] - baseline):+.3f} percentage points vs current)"
        rows.append((f"{label} BDT signal efficiency", value))
    return rows


def build_summary_rows(scan: dict, *, background_comparison: bool = True) -> list[tuple[str, str]]:
    current_trigger_signal_efficiency, current_trigger_signal_efficiency_error = scan[
        "current_trigger_signal"
    ].efficiency()
    current_trigger_background_acceptance, current_trigger_background_acceptance_error = scan[
        "current_trigger_background"
    ].efficiency()

    rows = [
        (
            "Current trigger background acceptance after preselection" if scan.get("preselection_trigger") else "Current trigger background acceptance",
            f"{current_trigger_background_acceptance[0]:.4%} +/- {current_trigger_background_acceptance_error[0]:.4%}",
        ),
        (
            "Current trigger signal efficiency after preselection",
            f"{current_trigger_signal_efficiency[0]:.4%} +/- {current_trigger_signal_efficiency_error[0]:.4%}",
        ),
    ]
    signal_only = not any(not item[0] for item in scan.get("per_dataset", {}).values())
    if signal_only or not background_comparison:
        rows.pop(0)
    elif scan["current_trigger_background"].total_weight <= 0:
        rows[0] = ("Background acceptance", "No selected background events available")
    elif scan["current_trigger_background"].fired_count[0] == 0:
        rows[0] = (rows[0][0], "No observed passes")
    if background_comparison and not signal_only and scan.get("preselection_trigger") and scan["inclusive_background_yield"] > 0:
        full_acceptance = scan["current_trigger_background"].fired_weight[0] / scan["inclusive_background_yield"]
        rows.extend([
            ("Background preselection", scan["preselection_trigger"]),
            ("Background acceptance including preselection (scored datasets)", f"{100 * full_acceptance:.5g}%" if full_acceptance else "No observed passes"),
        ])
    full_signal, full_signal_error = scan["full_trigger"]["current_trigger_signal"].efficiency()
    rows.append(("Full-trigger signal efficiency", f"{full_signal[0]:.4%} +/- {full_signal_error[0]:.4%}"))
    if background_comparison and not signal_only and "score_cuts" in scan:
        rows.extend(operating_point_rows(scan))
    if "inclusive_counts" in scan:
        rows.append(("Held-out event counts", f"{sum(scan['inclusive_counts'].values()):,} inclusive, "
                     f"{sum(scan['event_counts'].values()):,} after preselection"))
        for did, count in scan["inclusive_counts"].items():
            is_signal, current, _ = scan["full_trigger"]["per_dataset"][did]
            tag = parse_dataset(did, is_signal).tag
            rows.append((f"{tag} held-out events",
                         f"{count:,} inclusive, {scan['event_counts'][did]:,} after preselection, "
                         f"{current.fired_count[0]:,} passed the current trigger"))
    window = "All eligible events" if scan["all_events"] else "Up to 10,000 eligible events per dataset"
    rows.append(("Held-out sample", window + ", excluding fetch-reserved training IDs by dataset, run and event."))
    fid = scan["fiducial"]
    seed = scan["preselection_trigger"] or "no trigger preselection"
    rows.append(("Signal efficiency definition",
                 f"The full-trigger denominator includes all held-out signal events. The after-preselection "
                 f"denominator requires {seed} and at least one LLP with "
                 f"{fid['lxy_min']:g} < Lxy < {fid['lxy_max']:g} mm, "
                 f"pT > {fid['pt_min']:g} GeV and |η| < {fid['abs_eta_max']:g}. "
                 f"Both numerators count preselected events with a passing jet within ΔR < {fid['matched_jet_delta_r']:g} of a fiducial LLP. "
                 "The aggregate gives equal weight to each contributing signal dataset."))
    return rows


def _without_jz2(view):
    """Sum the normalized counters for all contributing background slices except JZ2."""
    background = WeightedCounter(len(view["score_cuts"]))
    current = WeightedCounter()
    for did, (is_signal, base, veto) in view["per_dataset"].items():
        if not is_signal and parse_dataset(did, False).tag != "JZ2":
            background += veto
            current += base
    return dict(view, veto_background=background, current_trigger_background=current)


def _roc_counters(view, did):
    signal, background = view["veto_signal"], view["veto_background"]
    current_signal, current_background = view["current_trigger_signal"], view["current_trigger_background"]
    if did is not None:
        is_signal, current, veto = view["per_dataset"][did]
        if is_signal:
            signal, current_signal = veto, current
        else:
            background, current_background = veto, current
    return signal, background, current_signal, current_background


def _width_comparison(stage, cuts, primary, companion):
    current_signal, current_background = primary[2:]
    limit = current_background.efficiency()[0][0]
    baseline = current_signal.efficiency()[0][0]
    if not np.isfinite(limit) or limit <= 0:
        return f"<p>{stage} comparison unavailable. No positive background limit measured.</p>"
    rows = []
    efficiencies = []
    for label, (signal, background) in [("With jet width", primary[:2]), ("Without jet width", companion)]:
        acceptance = background.efficiency()[0]
        efficiency, error = signal.efficiency()
        eligible = np.flatnonzero(acceptance <= limit)
        if not eligible.size:
            return f"<p>{stage} comparison unavailable. No scanned cut meets the background limit for the model {label.lower()}.</p>"
        i = eligible[np.argmin(np.asarray(cuts)[eligible])]
        efficiencies.append(efficiency[i])
        rows.append(f"<tr><td>{label}</td><td>{cuts[i]:.6g}</td><td>{acceptance[i]:.5%}</td>"
                    f"<td>{efficiency[i]:.4%} ± {error[i]:.4%}</td>"
                    f"<td>{100 * (efficiency[i] - baseline):+.4f} pp</td></tr>")
    delta = 100 * (efficiencies[0] - efficiencies[1])
    return (f"<h3>{stage} · Jet width effect {delta:+.4f} percentage points</h3>"
            f"<p>With minus without jet width. Each row uses the lowest scanned score cut with background acceptance "
            f"at or below the current trigger’s background acceptance ({limit:.5%}). "
            f"Current signal efficiency is {baseline:.4%}.</p>"
            '<div style="overflow-x:auto"><table style="max-width:none"><thead><tr>'
            '<th>Model</th><th>Score cut</th><th>Background acceptance</th>'
            '<th>Signal efficiency</th><th>Gain vs current</th></tr></thead>'
            f'<tbody>{"".join(rows)}</tbody></table></div>')


def build_coverage_section(scan: dict) -> tuple[str, str]:
    """Describe the actual inputs before presenting aggregate results."""
    statuses = scan["dataset_status"]
    coverage = scan.get("file_coverage", {})
    included = scan["per_dataset"]
    missing = partial = unknown = 0
    rows = []
    for did, status in statuses.items():
        contributes = did in included
        missing += not contributes
        delivered, requested = coverage.get(did, (None, None))
        is_partial = delivered is not None and requested is not None and delivered < requested
        partial += bool(is_partial)
        unknown += requested is None
        counts = f"{delivered if delivered is not None else 'not recorded'} / {requested if requested is not None else 'unknown'}"
        detail = status
        if is_partial:
            detail += "; partially delivered" if delivered else "; no usable files delivered"
        elif requested is None:
            detail += "; file coverage unverified"
        else:
            detail += "; full delivery"
        kind = "signal" if did in scan["signal_datasets"] else "background"
        cells = (did, kind, counts, "Included" if contributes else "Excluded", detail)
        rows.append('<tr>' + ''.join(f'<td>{html.escape(cell)}</td>' for cell in cells) + '</tr>')

    incomplete = missing or partial
    label = ("Contributing datasets (incomplete coverage)" if incomplete else
             "Contributing datasets (coverage unverified)" if unknown else "All datasets")
    warning = ""
    if incomplete:
        warning = ('<div class="warnings" role="status"><strong>Incomplete dataset coverage.</strong> '
                   f'{missing} configured dataset(s) excluded. {partial} dataset(s) delivered fewer files than requested. '
                   'Only the contributing datasets enter the aggregate. '
                   'Missing files can change the measured efficiency.</div>')
    if unknown:
        warning += ('<div class="warnings" role="status"><strong>File coverage unverified.</strong> '
                    f'Requested file counts are unknown for {unknown} dataset(s). '
                    'Complete delivery cannot be confirmed.</div>')
    section = (f'<div class="dataset-coverage"><h3>Dataset coverage</h3>{warning}'
               f'<p>{len(included)} of {len(statuses)} configured datasets included in the aggregate. '
               'File counts describe ServiceX delivery before the held-out event selection.</p>'
               '<div style="overflow-x:auto"><table style="max-width:none">'
               '<thead><tr><th scope="col">Dataset</th><th scope="col">Kind</th>'
               '<th scope="col">Files delivered / requested</th><th scope="col">Aggregate</th>'
               '<th scope="col">Status / reason</th></tr></thead>'
               f'<tbody>{"".join(rows)}</tbody></table></div></div>')
    return section, label


def _signal_table(cuts, current, models):
    index = int(np.argmin(abs(np.asarray(cuts) - 0.75)))
    rows = []
    selections = [("Current trigger", current, 0)]
    selections.extend((label, counter, index) for label, counter in models)
    for label, counter, i in selections:
        efficiency, error = counter.efficiency()
        rows.append(f"<tr><td>{label}</td><td>{efficiency[i]:.4%} ± {error[i]:.4%}</td></tr>")
    return (f"<p>Illustrative minimum BDT score {cuts[index]:.6g}. No rate matching.</p>"
            "<table><thead><tr><th>Selection</th><th>Signal efficiency</th></tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def render_report(scan, report_path: Path, *, without_width=None):
    if without_width is not None:
        if any(scan[key] != without_width[key] for key in ("heldout_digest", "event_counts", "inclusive_counts")):
            raise ValueError("Jet width scans must use identical held-out events")
    coverage_section, aggregate_label = build_coverage_section(scan)
    options = []
    panels = []
    signal_only = not any(not item[0] for item in scan["per_dataset"].values())
    heading = "Signal efficiency by BDT threshold" if signal_only else "Event-level ROC"

    def plot(selected, companion, did, stage):
        conditional = stage == "After preselection"
        view = selected if conditional else selected["full_trigger"]
        primary = _roc_counters(view, did)
        signal, background, current_signal, current_background = primary
        other = None
        if companion is not None:
            alternate = companion if conditional else companion["full_trigger"]
            other = _roc_counters(alternate, did)[:2]
        if signal_only and signal.total_weight <= 0:
            return f"<p>{stage} efficiency unavailable. No positive signal denominator.</p>"
        if signal_only:
            fig = Figure(figsize=(8, 5))
            ax = fig.subplots()
            cuts = scan["score_cuts"]
            models = [("Veto BDT", signal)] if other is None else [
                ("With jet width", signal), ("Without jet width", other[0])
            ]
            for (label, counter), style, color in zip(models, ("-", "--"), (colors["l1"], colors["calratio"])):
                efficiency, error = counter.efficiency()
                ax.plot(cuts, efficiency, style, color=color, label=label)
                ax.fill_between(cuts, efficiency - error, efficiency + error, color=color, alpha=0.16)
            ax.axhline(current_signal.efficiency()[0][0], linestyle=":", color="black",
                       label="CalRatio track veto")
            ax.set(xlabel="Minimum BDT score", ylabel="Signal efficiency", title=stage)
            ax.set_ylim(bottom=0)
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.legend()
            table = _signal_table(cuts, current_signal, models)
            return f'<figure><img src="{figure_to_data_uri(fig)}" alt="{stage} signal efficiency"></figure>{table}'
        if signal.total_weight <= 0 or background.total_weight <= 0:
            return f"<p>{stage} ROC requires positive signal and background totals.</p>"
        window = 0.001
        if not conditional:
            selected_background = _roc_counters(selected, did)[1]
            if selected_background.total_weight > 0:
                window *= selected_background.total_weight / background.total_weight
        fig = build_roc_figure(signal, background, current_signal, current_background,
                               conditional, title=stage, x_window=window, without_width=other)
        comparison = ""
        if other:
            incomplete = any(status != "Scored" for status in scan["dataset_status"].values()) or any(
                requested is not None and received < requested
                for received, requested in scan.get("file_coverage", {}).values()
            )
            comparison = ("<p>Incomplete dataset coverage. No matched cut reported.</p>" if incomplete
                          else _width_comparison(stage, scan["score_cuts"], primary, other))
        return f'<figure><img src="{figure_to_data_uri(fig)}" alt="{stage} ROC"></figure>' + comparison

    tags = {parse_dataset(did, False).tag for did, (is_signal, _, _) in scan["per_dataset"].items()
            if not is_signal}
    compare = "JZ2" in tags and len(tags) > 1

    def add_panel(label, description, did=None, *, available=True, exclude_jz2=False):
        key = len(options)
        options.append(f'<option value="{key}">{html.escape(label)}</option>')
        images = ""
        if available:
            selected, companion = scan, without_width
            if exclude_jz2:
                selected = dict(_without_jz2(scan), full_trigger=_without_jz2(scan["full_trigger"]))
                if companion is not None:
                    companion = dict(_without_jz2(companion), full_trigger=_without_jz2(companion["full_trigger"]))
            images = plot(selected, companion, did, "Full trigger") + plot(selected, companion, did, "After preselection")
            if compare and did is None:
                rows = []
                for stage, view in (("Full trigger", selected["full_trigger"]), ("After preselection", selected)):
                    current = view["current_trigger_background"]
                    value, error = current.efficiency()
                    rate = f"{value[0]:.5%} ± {error[0]:.4%}" if current.total_weight > 0 else "Unavailable"
                    rows.append((f"{stage} current trigger background acceptance", rate))
                rows.extend(operating_point_rows(selected))
                images = "<dl>" + "".join(f"<dt>{html.escape(name)}</dt><dd>{html.escape(value)}</dd>"
                                         for name, value in rows) + "</dl>" + images
        hidden = "" if key == 0 else " hidden"
        panels.append(f'<div data-roc-panel="{key}"{hidden}><p>{html.escape(description)}</p>{images}</div>')

    if compare:
        add_panel(aggregate_label.replace("datasets", "datasets without JZ2", 1),
                  "All contributing signals and all backgrounds except JZ2.", exclude_jz2=True)
        aggregate_label = aggregate_label.replace("datasets", "datasets with JZ2", 1)
    add_panel(aggregate_label, "Signal samples only. Each contributing mass point has equal weight."
              if signal_only else "All contributing signal and background datasets.")
    for did, status in scan["dataset_status"].items():
        is_signal = did in scan["signal_datasets"]
        kind = "signal" if is_signal else "background"
        tag = parse_dataset(did, is_signal).tag
        label = f"{tag if tag != 'unknown' else did} ({kind})"
        if did not in scan["per_dataset"]:
            add_panel(label, f"{did} — {status}.", available=False)
        else:
            description = (f"{did} against all contributing backgrounds." if is_signal
                           else f"All contributing signals against {did}.")
            add_panel(label, did if signal_only else description, did)

    section = (f'<section class="card"><h2>{heading}</h2>{coverage_section}'
               f'<label for="roc-dataset">Dataset </label><select id="roc-dataset">{"".join(options)}</select>'
               f'{"".join(panels)}'
               """<script>
               (() => {
                 const section = document.currentScript.parentElement;
                 const select = section.querySelector("#roc-dataset");
                 function showDataset() {
                   section.querySelectorAll("[data-roc-panel]").forEach(panel => {
                     panel.hidden = panel.dataset.rocPanel !== select.value;
                   });
                 }
                 select.addEventListener("change", showDataset);
                 showDataset();
               })();
               </script></section>""")
    summary = build_summary_rows(scan, background_comparison=not compare)
    if without_width is not None and not signal_only:
        summary.insert(0, ("BDT summary", "With jet width. Both models appear in the plots below."))
    write_report(report_path, "results", "Veto BDT results report", summary, {}, extra_section=section)
