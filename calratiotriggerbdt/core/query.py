import ast
import logging
import re
import sys
from time import sleep
from contextlib import contextmanager
from typing import Tuple, TypeVar

from func_adl import ObjectStream, func_adl_callable
from func_adl.util_ast import parse_as_ast
from rich.logging import RichHandler
from servicex import Sample, ServiceXSpec, deliver
from servicex import dataset as sx_dataset

from calratiotriggerbdt.core.config import FetchConfig
from calratiotriggerbdt.core.versioning import get_run_version


class _FoldConstantConditionals(ast.NodeTransformer):
    def visit_IfExp(self, node):
        # Fold captured Python flags before FuncADL checks the types of both branches.
        if isinstance(node.test, ast.Constant):
            return self.visit(node.body if node.test.value else node.orelse)
        return self.generic_visit(node)


def select_fields(projection, events, omitted):
    """Remove unavailable fields before FuncADL resolves collection and method calls."""
    selection = parse_as_ast(projection, "select_fields")
    fields = [(key, value) for key, value in zip(selection.body.keys, selection.body.values)
              if key.value not in omitted]
    selection.body.keys = [key for key, _ in fields]
    selection.body.values = [value for _, value in fields]
    return events.Select(_FoldConstantConditionals().visit(selection))


def servicex_name(name: str, input_format: str, *, step: str) -> str:
    return f"run4_triggerbdt_{input_format.upper()}_{get_run_version()}_{step}_{name}"


def servicex_dataset(dataset: str, config: FetchConfig):
    num_files = config.num_files_for(dataset)
    files = config.file_lists.get(dataset)
    if files is None:
        return sx_dataset.Rucio(dataset, num_files=num_files)
    return sx_dataset.FileList(files[:num_files] if num_files else files)


class _DeliveryFailures(logging.Filter):
    """Collect ServiceX terminal status records before its console handlers render them."""

    failure_pattern = re.compile(r'Transform "([^"]+)" completed with failures: (\d+)/\d+ files failed\.(?:Will not cache\.)?')

    def __init__(self):
        super().__init__()
        self.failed = {}
        self.canceled = set()
        self.terminal_messages = set()

    def filter(self, record):
        show = self._filter(record)
        if not show:
            from calratiotriggerbdt.core.debug_logs import record_suppressed_log

            record_suppressed_log(record)
        return show

    def _filter(self, record):
        message = record.getMessage()
        # The completion callback and asyncio can repeat the same terminal exception.
        if record.exc_info and str(record.exc_info[1]) in self.terminal_messages:
            return False

        if record.name != "servicex.query_core":
            return True
        failure = self.failure_pattern.fullmatch(message)
        if failure:
            self.terminal_messages.add(message)
            self.failed[failure[1]] = int(failure[2])
            return False
        cancellation = re.fullmatch(r'Request "([^"]+)" canceled: \d+/\d+ files completed', message)
        if cancellation:
            self.terminal_messages.add(f'Request "{cancellation[1]}" was canceled')
            self.canceled.add(cancellation[1])
            return False
        if message.partition("\n")[0] in self.terminal_messages:
            return False
        if self.failed and message.startswith(("A list of failed files is at ", "Transform Request id: ",
                                               "Will continue to download what is available")):
            return False
        return not any(message.startswith(f"More information of '{name}' ") for name in self.failed)


@contextmanager
def _summarize_delivery_failures():
    failures = _DeliveryFailures()
    loggers = [logging.getLogger(name) for name in ("servicex.query_core", "asyncio")]
    # ServiceX can install its own console after report capture enables DEBUG.
    # Let records propagate to the CLI console and report without a second echo.
    query_logger = loggers[0]
    consoles = [h for h in query_logger.handlers if isinstance(h, RichHandler)]
    for handler in consoles:
        query_logger.removeHandler(handler)
    for logger in loggers:
        logger.addFilter(failures)
    try:
        yield
    finally:
        for logger in loggers:
            logger.removeFilter(failures)
        for handler in consoles:
            query_logger.addHandler(handler)
        parts = []
        if failures.failed:
            files = sum(failures.failed.values())
            datasets = len(failures.failed)
            parts.append(f"{files} file{'s' if files != 1 else ''} failed across "
                         f"{datasets} dataset{'s' if datasets != 1 else ''}")
        if failures.canceled:
            datasets = len(failures.canceled)
            parts.append(f"{datasets} dataset{'s' if datasets != 1 else ''} canceled")
        if parts:
            print("ServiceX: " + ", ".join(parts) + ".", file=sys.stderr)


def _is_http_500(error: Exception) -> bool:
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) == 500:
        return True
    # The pinned ServiceX adapter converts HTTP failures to RuntimeError.
    # GuardList wraps that error, preserving its message in a traceback.
    return bool(re.search(
        r"ServiceX WebAPI Error during transformation(?: submission| status retrieval)?: 500\b"
        r"|ServiceX access token request rejected \[500\b"
        r"|Failed to get datasets: 500\b",
        str(error),
    ))


def _failed_with_500(files) -> bool:
    # ServiceX defers per-sample exceptions until the file list is accessed.
    try:
        len(files)
    except Exception as error:
        return _is_http_500(error)
    return False


def deliver_all(
    samples: list[Sample], config: FetchConfig, *, fail_if_incomplete: bool = False, progress_bar="compact"
) -> dict:
    spec = ServiceXSpec(Sample=samples)
    if config.ignore_cache:
        for sample in spec.Sample:
            sample.IgnoreLocalCache = True

    results = {}
    with _summarize_delivery_failures():
        for attempt in range(3):
            try:
                batch = deliver(spec, progress_bar=progress_bar, fail_if_incomplete=fail_if_incomplete)
            except Exception as error:
                if attempt == 2 or not _is_http_500(error):
                    raise
            else:
                if not batch:
                    raise ValueError("No results downloaded from ServiceX!")
                results.update(batch)
                pending = [sample for sample in spec.Sample
                           if sample.Name in batch and _failed_with_500(batch[sample.Name])]
                if not pending or attempt == 2:
                    # Keep the original deferred exception for the caller on exhaustion.
                    return results
                spec = ServiceXSpec(Sample=pending)
            delay = 2 ** attempt
            logging.getLogger(__name__).warning(
                "ServiceX HTTP 500, retrying %d sample(s) in %ds (attempt %d/3)",
                len(spec.Sample), delay, attempt + 2,
            )
            sleep(delay)


T = TypeVar("T")


def _l1_tav_decision_processor(
    stream: ObjectStream[T], call: ast.Call
) -> Tuple[ObjectStream[T], ast.Call]:
    stream = stream.MetaData({
        "metadata_type": "inject_code",
        "name": "l1_tav_decision_library",
        "link_libraries": ["xAODTrigger"],
    })
    stream = stream.MetaData({
        "metadata_type": "add_cpp_function",
        "name": "l1_tav_decision",
        "include_files": ["xAODTrigger/TrigDecision.h"],
        "arguments": ["ctp_id", "expected_smk"],
        "code": [
            "const xAOD::TrigDecision* trigger_decision = nullptr;",
            'ANA_CHECK(evtStore()->retrieve(trigger_decision, "xTrigDecision"));',
            "const auto& words = trigger_decision->tav();",
            "const auto word_index = static_cast<std::size_t>(ctp_id / 32);",
            "const bool valid_bit = trigger_decision->smk() == expected_smk && ctp_id >= 0 && word_index < words.size();",
            "const int decision = valid_bit ? static_cast<int>((words[word_index] >> (ctp_id % 32)) & 1u) : -1;",
        ],
        "result_name": "decision",
        "return_type": "int",
    })
    return stream, call


@func_adl_callable(_l1_tav_decision_processor)
def l1_tav_decision(ctp_id: int, expected_smk: int) -> int:
    """Return the recorded L1 accept bit, or -1 for an unexpected menu or missing bit."""
    ...
