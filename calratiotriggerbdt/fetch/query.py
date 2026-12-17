import logging

import xgboost as xgb

from servicex import Sample

from func_adl_servicex_xaodr25 import FuncADLQueryPHYS

from calratiotriggerbdt.core.aod import TopLevelEvent, select_columns, validate_seed
from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.query import deliver_all, servicex_name, servicex_dataset, l1_tav_decision


def load_track_model(model_path) -> xgb.Booster:
    logging.info(f"Loading track-pileup model from {model_path}")
    model = xgb.Booster()
    model.load_model(str(model_path))
    return model


def build_query(config: FetchConfig, is_signal: bool = False):
    """Reserve all input IDs and weights. Training records even subthreshold jets."""
    validate_seed(config)
    containers = config.containers
    ctp_id, smk = config.seed_ctp_id, config.seed_menu_smk
    query = FuncADLQueryPHYS()

    if config.skip_failed_objects:
        # Preserve event IDs and weights even when no objects pass.
        query_preselection = query.Select(
            lambda e: TopLevelEvent(
                event_info=e.EventInfo("EventInfo"),
                passed=l1_tav_decision(ctp_id, smk),
                has_inputs=(
                    e.Jets(containers.jets, calibrate=False).Count() > 0
                    and e.TrackParticles(containers.tracks, calibrate=False).Count() > 0
                ),
                jets=e.Jets(containers.jets, calibrate=False).Where(
                    lambda obj: l1_tav_decision(ctp_id, smk) == 1
                ),
                tracks=e.TrackParticles(containers.tracks, calibrate=False).Where(
                    lambda obj: l1_tav_decision(ctp_id, smk) == 1
                ),
                primary_vertices=e.Vertices(containers.primary_vertices),
                truth_jets=e.Jets(containers.truth_jet_source, calibrate=False).Where(
                    lambda j: l1_tav_decision(ctp_id, smk) == 1 and j.pt() >= containers.truth_jet_pt_floor
                ),
                llps=e.TruthParticles(containers.llps).Where(
                    lambda t: l1_tav_decision(ctp_id, smk) == 1 and t.absPdgId() == 35
                ),
            )
        )
    else:
        query_preselection = query.Select(
            lambda e: TopLevelEvent(
                event_info=e.EventInfo("EventInfo"),
                passed=l1_tav_decision(ctp_id, smk),
                has_inputs=(
                    e.Jets(containers.jets, calibrate=False).Count() > 0
                    and e.TrackParticles(containers.tracks, calibrate=False).Count() > 0
                ),
                jets=e.Jets(containers.jets, calibrate=False),
                tracks=e.TrackParticles(containers.tracks, calibrate=False),
                primary_vertices=e.Vertices(containers.primary_vertices),
                truth_jets=e.Jets(containers.truth_jet_source, calibrate=False).Where(
                    lambda j: j.pt() >= containers.truth_jet_pt_floor
                ),
                llps=e.TruthParticles(containers.llps).Where(
                    lambda t: t.absPdgId() == 35
                ),
            )
        )

    return select_columns(query_preselection, config, is_signal)


def build_sample(name: str, dataset: str, is_signal: bool, config: FetchConfig) -> Sample:
    return Sample(
        Name=servicex_name(name, config.input_format, step="fetch"),
        Dataset=servicex_dataset(dataset, config),
        Query=build_query(config, is_signal),
    )

