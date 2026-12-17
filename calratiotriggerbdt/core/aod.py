"""Inclusive Run 4 AOD and DAOD projection shared by training and evaluation."""
from func_adl import func_adl_callable
from func_adl_servicex_xaodr25 import FuncADLQueryPHYS, cpp_float
from func_adl_servicex_xaodr25.xAOD.jet_v1 import Jet_v1

from calratiotriggerbdt.core.config import MISSING_JET_WIDTH, FetchConfig
from calratiotriggerbdt.core.query import l1_tav_decision, select_fields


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


def build_query(config: FetchConfig, is_signal: bool = False):
    containers = config.containers
    daod = config.input_format == "daod"
    # AnalysisBase 25.2.80 cannot decode gRISTRETTO. Read the recorded TAV bit.
    if daod and config.trigger and config.trigger != config.seed_name:
        raise ValueError("DAOD trigger must match seed_name. Verify seed_ctp_id and seed_menu_smk.")
    use_seed = not daod or bool(config.trigger)
    ctp_id, smk = config.seed_ctp_id, config.seed_menu_smk
    truth_container = containers.truth_jets
    unavailable = set()
    omitted = set()
    if not is_signal:
        unavailable.add("llps")
        omitted.update(("llp_pt", "llp_eta", "llp_phi", "llp_Lxy"))
    if truth_container is None:
        unavailable.add("truth_jets")
        omitted.add("truth_jet_pt")

    events = select_fields(lambda e: {
        "event_info": e.EventInfo("EventInfo"),
        "passed": l1_tav_decision(ctp_id, smk) if use_seed else 1,
        "jets": e.Jets(containers.jets, calibrate=False),
        "tracks": e.TrackParticles(containers.tracks, calibrate=False),
        "primary_vertices": e.Vertices(containers.primary_vertices).Where(lambda v: v.vertexType() == 1),
        "truth_jets": e.Jets(truth_container, calibrate=False).Where(lambda j: j.pt() >= -1.0),
        "llps": e.TruthParticles(containers.llps).Where(lambda p: p.absPdgId() == 35),
    }, FuncADLQueryPHYS(), unavailable)
    if daod and use_seed and config.skip_failed_objects:
        # Keep event IDs, weights and decisions for the inclusive denominator.
        events = select_fields(lambda e: {
            "event_info": e.event_info,
            "passed": e.passed,
            "jets": e.jets.Where(lambda j: e.passed == 1),
            "tracks": e.tracks.Where(lambda t: e.passed == 1),
            "primary_vertices": e.primary_vertices,
            "truth_jets": e.truth_jets.Where(lambda j: e.passed == 1),
            "llps": e.llps.Where(lambda p: e.passed == 1),
        }, events, unavailable)

    return select_fields(lambda e: {
        "runNumber": e.event_info.runNumber(),
        "eventNumber": e.event_info.eventNumber(),
        "mcEventWeight": e.event_info.mcEventWeight(0),
        "passedPreselection": e.passed,
        "mu": e.event_info.averageInteractionsPerCrossing(),
        "jet_pt": [j.pt() / 1000.0 for j in e.jets],
        "jet_eta": [j.eta() for j in e.jets],
        "jet_phi": [j.phi() for j in e.jets],
        "jet_timing": [jet_timing_or_nan(j) for j in e.jets],
        "jet_width": [j.getAttribute[cpp_float]("Width") if daod else MISSING_JET_WIDTH for j in e.jets],
        "jet_emf": [j.getAttribute[cpp_float]("EMFrac") for j in e.jets],
        "truth_jet_pt": [j.pt() / 1000.0 for j in e.truth_jets],
        "llp_pt": [p.pt() / 1000.0 for p in e.llps],
        "llp_eta": [p.eta() for p in e.llps],
        "llp_phi": [p.phi() for p in e.llps],
        "llp_Lxy": [p.decayVtx().perp() if p.hasDecayVtx() else 0.0 for p in e.llps],
        "track_pt": [t.pt() / 1000.0 for t in e.tracks],
        "track_eta": [t.eta() for t in e.tracks],
        "track_phi": [t.phi() for t in e.tracks],
        "track_d0": [t.d0() for t in e.tracks],
        "track_z0": [t.z0() for t in e.tracks],
        "track_theta": [t.theta() for t in e.tracks],
        "track_qOverP": [t.qOverP() for t in e.tracks],
        "track_vz": [t.vz() for t in e.tracks],
        "track_pv_z": [
            e.primary_vertices.First().z() if e.primary_vertices.Count() > 0 else -999.0
            for t in e.tracks
        ],
    }, events, omitted)
