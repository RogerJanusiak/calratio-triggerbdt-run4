import json
import logging
import re
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

import typer
import yaml


DEFAULT_MODEL_PATH = (
    Path(__file__).resolve().parents[3]
    / "calratio-trackbdt-run4/models/track_pileup_xgb.json"
)
DEFAULT_OUTPUT_DIR = Path("training_data")
DEFAULT_CONFIG_FILE = Path(__file__).resolve().parent / "samples.yaml"
DEFAULT_VETO_MODEL_PATH = Path("models/veto_bdt_aod.json")


@dataclass(frozen=True)
class InputContainers:
    jets: str
    tracks: str
    llps: str
    primary_vertices: str = "PrimaryVertices"
    truth_jets: Optional[str] = None

    @property
    def truth_jet_source(self) -> str:
        """Use an empty reco-jet stream when hard-scatter truth jets are unavailable."""
        return self.truth_jets or self.jets

    @property
    def truth_jet_pt_floor(self) -> float:
        return -1.0 if self.truth_jets else 1.0e30


AOD_CONTAINERS = InputContainers(
    jets="HLT_AntiKt4EMTopoJets_nojcalib",
    tracks="HLT_IDTrack_FS_FTF",
    llps="TruthParticles",
)
DAOD_CONTAINERS = InputContainers(
    jets="AntiKt4EMTopoJets",
    tracks="InDetTrackParticles",
    llps="TruthBSMWithDecayParticles",
    truth_jets="AntiKt4TruthJets",
)
DEFAULT_DAOD_CONFIG_FILE = DEFAULT_CONFIG_FILE.with_name("samples_daod.yaml")
DEFAULT_DAOD_MODEL_PATH = Path("models/veto_bdt_daod.json")
DEFAULT_DAOD_OUTPUT_DIR = Path("training_data_daod")
MISSING_JET_WIDTH = -999.0

_SPECIAL_KEYS = {"samples", "num_files_overrides", "signal", "background", "file_lists", "file_lists_file"}


@dataclass
class FetchConfig:
    output_dir: Path = DEFAULT_OUTPUT_DIR
    signal: list[str] = field(default_factory=list)
    background: list[str] = field(default_factory=list)

    input_format: str = "aod"
    skip_failed_objects: bool = True
    trigger: Optional[str] = "L1_jJ160"
    seed_ctp_id: int = 148
    seed_menu_smk: int = 167914670
    seed_name: str = "L1_jJ160"
    jet_container: Optional[str] = None
    jet_pt_min: float = 30.0
    calratio_log_ratio_cut: float = 1.2
    track_jet_delta_r: float = 0.4
    llp_jet_delta_r: float = 0.4

    llp_lxy_min: float = 2000.0  # mm
    llp_lxy_max: float = 3800.0  # mm
    llp_pt_min: float = 30.0  # GeV
    llp_abs_eta_max: float = 1.4

    num_files: Optional[int] = 1
    max_events: Optional[int] = 5_000
    num_files_overrides: dict[str, int] = field(default_factory=dict)

    file_lists: dict[str, list[str]] = field(default_factory=dict)

    luminosity_fb: float = 1.0
    background_xsec: dict[int, dict] = field(default_factory=dict)

    results_preselection_efficiencies: dict[str, float] = field(default_factory=dict)

    track_model: Path = DEFAULT_MODEL_PATH
    ignore_cache: bool = False
    skip_existing: bool = True

    def __post_init__(self):
        self.output_dir = Path(self.output_dir)
        if self.input_format not in ("aod", "daod"):
            raise ValueError("Expected input_format aod or daod")
        if self.seed_ctp_id < 0 or self.seed_menu_smk < 0:
            raise ValueError("Expected nonnegative L1 CTP ID and menu SMK")

    @property
    def containers(self) -> InputContainers:
        base = DAOD_CONTAINERS if self.input_format == "daod" else AOD_CONTAINERS
        if self.jet_container:
            return replace(base, jets=self.jet_container)
        return base

    def datasets(self) -> list[tuple[str, bool]]:
        return [(d, True) for d in self.signal] + [(d, False) for d in self.background]

    def num_files_for(self, dataset: str) -> Optional[int]:
        return self.num_files_overrides.get(dataset, self.num_files)


def set_logging(verbosity: int) -> None:
    levels = (logging.WARNING, logging.INFO, logging.DEBUG)
    level = levels[min(verbosity, 2)]
    console = logging.StreamHandler()
    # Propagated records bypass the root logger's level.
    console.setLevel(level)
    logging.basicConfig(level=level, handlers=[console], format="%(message)s", force=True)


def validate_study_directory(config: FetchConfig, directory: Path) -> None:
    """Keep stale background chunks out of signal-only fetch reports and fits."""
    if config.input_format != "daod" or config.background:
        return
    stems = {sanitize_for_filename(did) for did in config.signal}
    for pattern in ("*.parquet", "*_n_events.json"):
        for path in directory.glob(pattern):
            stem = re.sub(r"(_[0-9]+)?\.parquet$|_n_events\.json$", "", path.name)
            if stem not in stems:
                raise typer.BadParameter(
                    f"{path} is outside this signal-only study. Choose a clean DAOD directory."
                )


def validate_output_dir(output_dir: Path) -> None:
    if not output_dir.exists():
        raise FileNotFoundError(f"Output directory does not exist: {output_dir}")
    if not output_dir.is_dir():
        raise NotADirectoryError(f"Output path is not a directory: {output_dir}")


def _load_file_lists(raw: dict, config_path: Path) -> dict[str, list[str]]:
    file_lists: dict[str, list[str]] = {}
    list_file = raw.get("file_lists_file")
    if list_file:
        file_path = Path(list_file)
        if not file_path.is_absolute():
            file_path = config_path.parent / file_path
        import gzip

        opener = gzip.open if file_path.suffix == ".gz" else open
        with opener(file_path, "rt") as stream:
            file_lists.update(json.load(stream))
    file_lists.update(raw.get("file_lists", {}) or {})
    return {str(did): [str(url) for url in urls] for did, urls in file_lists.items()}


def load_config(path: Path) -> FetchConfig:
    raw = yaml.safe_load(path.read_text())
    if not raw:
        raise ValueError(f"Config file is empty: {path}")

    samples = raw.get("samples", {}) or {}
    signal: list[str] = [str(dataset) for dataset in samples.get("signal", []) or []]
    background: list[str] = [
        str(dataset) for dataset in samples.get("background", []) or []
    ]

    overrides = {k: v for k, v in raw.items() if k not in _SPECIAL_KEYS}

    file_lists = _load_file_lists(raw, path)

    return FetchConfig(
        signal=signal,
        background=background,
        num_files_overrides=raw.get("num_files_overrides", {}) or {},
        file_lists=file_lists,
        **overrides,
    )


@dataclass
class DatasetInfo:
    dsid: int
    is_signal: bool
    tag: str
    mH: int
    mS: int
    ct: int


JZ_BASE_DSID = 801165
JZ2_DSID = JZ_BASE_DSID + 2


def parse_dataset(dataset: str, is_signal: bool) -> DatasetInfo:
    dsid_match = re.search(r"\.(\d{6})\.", dataset)
    dsid = int(dsid_match.group(1)) if dsid_match else -1

    point = re.search(r"(mH(\d+)_mS(\d+)_ct(\d+))", dataset)
    if point:
        return DatasetInfo(
            dsid=dsid,
            is_signal=is_signal,
            tag=point.group(1),
            mH=int(point.group(2)),
            mS=int(point.group(3)),
            ct=int(point.group(4)),
        )

    jz = re.search(r"(JZ\d+)", dataset)
    if jz and dsid == -1:
        dsid = JZ_BASE_DSID + int(jz.group(1)[2:])
    return DatasetInfo(
        dsid=dsid,
        is_signal=is_signal,
        tag=jz.group(1) if jz else "unknown",
        mH=0,
        mS=0,
        ct=0,
    )


def jz_index(dataset: str) -> Optional[int]:
    m = re.search(r"JZ(\d+)", dataset)
    return int(m.group(1)) if m else None


def sanitize_for_filename(dataset: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", dataset)


@dataclass
class PlanItem:
    name: str
    index: int
    dataset: str
    is_signal: bool
    info: DatasetInfo
    output: Path


def build_fetch_plan(
    datasets: list[tuple[str, bool]], config: FetchConfig
) -> tuple[list[PlanItem], int]:
    plan: list[PlanItem] = []
    n_skip = 0

    for i, (dataset, is_signal) in enumerate(datasets, 1):
        info = parse_dataset(dataset, is_signal)
        stem = sanitize_for_filename(dataset)
        output = config.output_dir / f"{stem}.parquet"
        first_chunk = config.output_dir / f"{stem}_000.parquet"

        if config.skip_existing and first_chunk.exists():
            metadata = config.output_dir / f"{stem}_n_events.json"
            if config.max_events is not None and metadata.exists():
                n_events = json.loads(metadata.read_text())["n_events"]
                if n_events < config.max_events:
                    logging.warning("Skipping existing %s with only %d/%d events. "
                                    "Use --output-dir with a fresh directory to refetch.",
                                    dataset, n_events, config.max_events)
            n_skip += 1
            continue

        name = f"{i:04d}_{info.tag}"
        plan.append(
            PlanItem(
                name=name,
                index=i,
                dataset=dataset,
                is_signal=is_signal,
                info=info,
                output=output,
            )
        )

    return plan, n_skip


def load_study_config(path: Optional[Path], daod: bool) -> FetchConfig:
    config = load_config(path or (DEFAULT_DAOD_CONFIG_FILE if daod else DEFAULT_CONFIG_FILE))
    if daod:
        config.input_format = "daod"
        if config.output_dir == DEFAULT_OUTPUT_DIR:
            config.output_dir = DEFAULT_DAOD_OUTPUT_DIR
    elif config.input_format == "daod":
        raise typer.BadParameter("Pass --daod for a DAOD config.")
    for did, _ in config.datasets():
        if daod and re.search(r"[._]AOD[._]", did):
            raise typer.BadParameter(f"DAOD mode received an AOD dataset: {did}")
        if not daod and ".DAOD_" in did:
            raise typer.BadParameter(f"Pass --daod for {did}")
    return config


def without_width_path(path: Path) -> Path:
    return path.with_name(f"{path.stem}_without_width{path.suffix}")
