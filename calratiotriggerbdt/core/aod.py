"""Inclusive Run 4 AOD and DAOD projection shared by training and evaluation."""
from dataclasses import dataclass

from func_adl import func_adl_callable
from func_adl_servicex_xaodr25 import FADLStream, FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from calratiotriggerbdt.core.config import MISSING_JET_WIDTH, FetchConfig
from calratiotriggerbdt.core.query import l1_tav_decision


def _jet_timing_processor(stream, call):
    # Keep the availability check and the read together in the generated C++.
    return stream.MetaData({
        "metadata_type": "add_cpp_function",
        "name": "jet_timing_or_nan",
        "include_files": ["xAODJet/Jet.h", "limits"],
        "arguments": ["input_jet"],
        "code": [
            'static const SG::AuxElement::ConstAccessor<float> timingAcc("Timing");',
            "const float timing = timingAcc.isAvailable(*input_jet) "
            "? timingAcc(*input_jet) : std::numeric_limits<float>::quiet_NaN();",
        ],
        "result_name": "timing",
        "return_type": "float",
    }), call


@func_adl_callable(_jet_timing_processor)
def jet_timing_or_nan(input_jet: Jet_v1) -> float: ...


@dataclass
class TopLevelEvent:
    event_info: EventInfo_v1
    jets: FADLStream[Jet_v1]
    tracks: FADLStream[TrackParticle_v1]
    primary_vertices: FADLStream[Vertex_v1]
    truth_jets: FADLStream[Jet_v1]
    llps: FADLStream[TruthParticle_v1]


def build_query(config: FetchConfig, is_signal: bool = False):
    containers = config.containers
    query = FuncADLQueryPHYS()
    query_preselection = query.Select(
        lambda e: TopLevelEvent(
            event_info=e.EventInfo("EventInfo"),
            jets=e.Jets(containers.jets, calibrate=False),
            tracks=e.TrackParticles(containers.tracks, calibrate=False),
            primary_vertices=e.Vertices(containers.primary_vertices),
            truth_jets=e.Jets(containers.truth_jet_source, calibrate=False).Where(
                lambda j: j.pt() >= containers.truth_jet_pt_floor
            ),
            llps=(
                e.TruthParticles(containers.llps).Where(
                    lambda t: t.absPdgId() == 35
                )
            ),
        )
    )

    if config.input_format == "daod":
        return _daod_projection(query_preselection, config, is_signal)

    ctp_id = config.seed_ctp_id
    smk = config.seed_menu_smk

    if is_signal:
        return query_preselection.Select(
            lambda e: {
                "runNumber": e.event_info.runNumber(),
                "eventNumber": e.event_info.eventNumber(),
                "mcEventWeight": e.event_info.mcEventWeight(0),
                "passedPreselection": l1_tav_decision(ctp_id, smk),
                "mu": e.event_info.averageInteractionsPerCrossing(),

                "jet_pt": [j.pt() / 1000.0 for j in e.jets],
                "jet_eta": [j.eta() for j in e.jets],
                "jet_phi": [j.phi() for j in e.jets],
                "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
                "jet_width": [MISSING_JET_WIDTH for j in e.jets],
                "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

                "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

                "llp_pt": [p.pt() / 1000.0 for p in e.llps],
                "llp_eta": [p.eta() for p in e.llps],
                "llp_phi": [p.phi() for p in e.llps],
                "llp_Lxy": [
                    p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps
                ],

                "track_pt": [t.pt() / 1000.0 for t in e.tracks],
                "track_eta": [t.eta() for t in e.tracks],
                "track_phi": [t.phi() for t in e.tracks],
                "track_d0": [t.d0() for t in e.tracks],
                "track_z0": [t.z0() for t in e.tracks],
                "track_theta": [t.theta() for t in e.tracks],
                "track_qOverP": [t.qOverP() for t in e.tracks],
                "track_vz": [t.vz() for t in e.tracks],
                "track_pv_z": [
                    (
                        e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                        if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                        else -999.0
                    )
                    for t in e.tracks
                ],
            }
        )

    return query_preselection.Select(
        lambda e: {
            "runNumber": e.event_info.runNumber(),
            "eventNumber": e.event_info.eventNumber(),
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "passedPreselection": l1_tav_decision(ctp_id, smk),
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
            "jet_width": [MISSING_JET_WIDTH for j in e.jets],
            "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

            "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

            "track_pt": [t.pt() / 1000.0 for t in e.tracks],
            "track_eta": [t.eta() for t in e.tracks],
            "track_phi": [t.phi() for t in e.tracks],
            "track_d0": [t.d0() for t in e.tracks],
            "track_z0": [t.z0() for t in e.tracks],
            "track_theta": [t.theta() for t in e.tracks],
            "track_qOverP": [t.qOverP() for t in e.tracks],
            "track_vz": [t.vz() for t in e.tracks],
            "track_pv_z": [
                (
                    e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                    if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                    else -999.0
                )
                for t in e.tracks
            ],
        }
    )


@dataclass
class DAODEvent(TopLevelEvent):
    passed: int


def _daod_projection(events, config: FetchConfig, is_signal: bool):
    # Keep failed events for the full-trigger denominator. Never match offline jets to HLT.
    if config.trigger:
        # AnalysisBase 25.2.80 cannot decode the gRISTRETTO algorithm in this
        # Run 4 menu. Read the recorded TAV bit with the same SMK check as AOD.
        if config.trigger != config.seed_name:
            raise ValueError("DAOD trigger must match seed_name. Verify seed_ctp_id and seed_menu_smk.")
        ctp_id, smk = config.seed_ctp_id, config.seed_menu_smk
        selected = events.Select(lambda e: DAODEvent(
            event_info=e.event_info, jets=e.jets, tracks=e.tracks,
            primary_vertices=e.primary_vertices, truth_jets=e.truth_jets, llps=e.llps,
            passed=l1_tav_decision(ctp_id, smk),
        ))
        if config.skip_failed_objects:
            # Drop objects only. Failed events still contribute their IDs and weights.
            selected = selected.Select(lambda e: DAODEvent(
                event_info=e.event_info,
                jets=e.jets.Where(lambda j: e.passed == 1),
                tracks=e.tracks.Where(lambda t: e.passed == 1),
                primary_vertices=e.primary_vertices,
                truth_jets=e.truth_jets.Where(lambda j: e.passed == 1),
                llps=e.llps.Where(lambda p: e.passed == 1),
                passed=e.passed,
            ))
    else:
        selected = events.Select(lambda e: DAODEvent(
            event_info=e.event_info, jets=e.jets, tracks=e.tracks,
            primary_vertices=e.primary_vertices, truth_jets=e.truth_jets, llps=e.llps,
            passed=1,
        ))
    if is_signal:
        return selected.Select(
            lambda e: {
                "runNumber": e.event_info.runNumber(),
                "eventNumber": e.event_info.eventNumber(),
                "mcEventWeight": e.event_info.mcEventWeight(0),
                "passedPreselection": e.passed,
                "mu": e.event_info.averageInteractionsPerCrossing(),

                "jet_pt": [j.pt() / 1000.0 for j in e.jets],
                "jet_eta": [j.eta() for j in e.jets],
                "jet_phi": [j.phi() for j in e.jets],
                "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
                "jet_width": [j.getAttribute[cpp_float]("Width") for j in e.jets],
                "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

                "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

                "llp_pt": [p.pt() / 1000.0 for p in e.llps],
                "llp_eta": [p.eta() for p in e.llps],
                "llp_phi": [p.phi() for p in e.llps],
                "llp_Lxy": [
                    p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps
                ],

                "track_pt": [t.pt() / 1000.0 for t in e.tracks],
                "track_eta": [t.eta() for t in e.tracks],
                "track_phi": [t.phi() for t in e.tracks],
                "track_d0": [t.d0() for t in e.tracks],
                "track_z0": [t.z0() for t in e.tracks],
                "track_theta": [t.theta() for t in e.tracks],
                "track_qOverP": [t.qOverP() for t in e.tracks],
                "track_vz": [t.vz() for t in e.tracks],
                "track_pv_z": [
                    (
                        e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                        if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                        else -999.0
                    )
                    for t in e.tracks
                ],
            }
        )

    return selected.Select(
        lambda e: {
            "runNumber": e.event_info.runNumber(),
            "eventNumber": e.event_info.eventNumber(),
            "mcEventWeight": e.event_info.mcEventWeight(0),
            "passedPreselection": e.passed,
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
            "jet_width": [j.getAttribute[cpp_float]("Width") for j in e.jets],
            "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],

            "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],

            "track_pt": [t.pt() / 1000.0 for t in e.tracks],
            "track_eta": [t.eta() for t in e.tracks],
            "track_phi": [t.phi() for t in e.tracks],
            "track_d0": [t.d0() for t in e.tracks],
            "track_z0": [t.z0() for t in e.tracks],
            "track_theta": [t.theta() for t in e.tracks],
            "track_qOverP": [t.qOverP() for t in e.tracks],
            "track_vz": [t.vz() for t in e.tracks],
            "track_pv_z": [
                (
                    e.primary_vertices.Where(lambda v: v.vertexType() == 1).First().z()
                    if e.primary_vertices.Where(lambda v: v.vertexType() == 1).Count() > 0
                    else -999.0
                )
                for t in e.tracks
            ],
        }
    )
