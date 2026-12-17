"""Run 4 event schema and output columns shared by fetch and scoring."""
from dataclasses import dataclass

from func_adl import func_adl_callable
from func_adl_servicex_xaodr25 import FADLStream, cpp_float
from func_adl_servicex_xaodr25.xAOD.eventinfo_v1 import EventInfo_v1
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1
from func_adl_servicex_xaodr25.xAOD.trackparticle_v1 import TrackParticle_v1
from func_adl_servicex_xaodr25.xAOD.truthparticle_v1 import TruthParticle_v1
from func_adl_servicex_xaodr25.xAOD.vertex_v1 import Vertex_v1

from calratiotriggerbdt.core.config import MISSING_JET_WIDTH, FetchConfig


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
    passed: int
    has_inputs: bool


def _jet_width(jets, dtype, missing):
    return [jet.getAttribute[dtype]("Width") for jet in jets]


def _missing_width(jets, dtype, missing):
    return [missing for jet in jets]


def validate_seed(config: FetchConfig):
    daod = config.input_format == "daod"
    if daod and not config.trigger:
        raise ValueError("Run 4 DAOD requires a trigger")
    if daod and config.trigger != config.seed_name:
        raise ValueError("DAOD trigger must match seed_name. Verify seed_ctp_id and seed_menu_smk.")


def select_columns(query_preselection, config: FetchConfig, is_signal: bool):
    width = _jet_width if config.input_format == "daod" else _missing_width
    if is_signal:
        return query_preselection.Select(
            lambda e: {
                "runNumber": e.event_info.runNumber(),
                "eventNumber": e.event_info.eventNumber(),
                "mcEventWeight": e.event_info.mcEventWeight(0),
                "passedPreselection": e.passed,
                "hasJetAndTrackInputs": e.has_inputs,
                "mu": e.event_info.averageInteractionsPerCrossing(),

                "jet_pt": [j.pt() / 1000.0 for j in e.jets],
                "jet_eta": [j.eta() for j in e.jets],
                "jet_phi": [j.phi() for j in e.jets],
                "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
                "jet_width": width(e.jets, cpp_float, MISSING_JET_WIDTH),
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
            "passedPreselection": e.passed,
            "hasJetAndTrackInputs": e.has_inputs,
            "mu": e.event_info.averageInteractionsPerCrossing(),

            "jet_pt": [j.pt() / 1000.0 for j in e.jets],
            "jet_eta": [j.eta() for j in e.jets],
            "jet_phi": [j.phi() for j in e.jets],
            "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
            "jet_width": width(e.jets, cpp_float, MISSING_JET_WIDTH),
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
