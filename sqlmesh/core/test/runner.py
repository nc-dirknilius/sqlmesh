from __future__ import annotations

import gc
import time
import threading
import typing as t
import unittest
from io import StringIO

import concurrent
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from sqlmesh.core.engine_adapter import EngineAdapter
from sqlmesh.core.model import Model
from sqlmesh.core.test.definition import ModelTest as ModelTest, generate_test as generate_test
from sqlmesh.core.test.discovery import (
    ModelTestMetadata as ModelTestMetadata,
)
from sqlmesh.core.config.connection import BaseDuckDBConnectionConfig
from sqlmesh.core.test.result import ModelTextTestResult as ModelTextTestResult
from sqlmesh.utils import UniqueKeyDict, Verbosity
from sqlmesh.utils.process import create_process_pool_executor
from sqlmesh.utils.windows import IS_WINDOWS


if t.TYPE_CHECKING:
    from sqlmesh.core.config import Config
    from sqlmesh.core.config.loader import C


class ModelTextTestRunner(unittest.TextTestRunner):
    def __init__(
        self,
        **kwargs: t.Any,
    ) -> None:
        # StringIO is used to capture the output of the tests since we'll
        # run them in parallel and we don't want to mix the output streams
        from io import StringIO

        super().__init__(
            stream=StringIO(),
            resultclass=ModelTextTestResult,
            **kwargs,
        )


class _WorkerArgs(t.NamedTuple):
    """What the worker processes need to run tests. They inherit it when they are forked."""

    model_test_metadata: t.List[ModelTestMetadata]
    models: UniqueKeyDict[str, Model]
    config: Config
    selected_gateway: str
    dialect: t.Optional[str]
    verbosity: Verbosity
    preserve_fixtures: bool
    default_catalog: t.Optional[str]
    default_catalog_dialect: str


class _TestOutcome(t.NamedTuple):
    """The picklable outcome of a test that ran in a worker process."""

    test_name: str
    path: t.Optional[Path]
    model_fqn: str
    description: str
    short_description: t.Optional[str]
    tests_run: int
    succeeded: bool
    failures: t.List[str]
    failure_tables: t.List[t.Tuple[t.Any, ...]]
    errors: t.List[str]
    skipped: t.List[str]


class _WorkerModelTest(ModelTest):
    """Stands in for a test that ran in a worker process, so that it can be reported."""

    def __init__(self, outcome: _TestOutcome, model: Model) -> None:
        unittest.TestCase.__init__(self)
        self.test_name = outcome.test_name
        self.path = outcome.path
        self.model = model
        self._description = outcome.description
        self._short_description = outcome.short_description

    def __str__(self) -> str:
        return self._description

    def shortDescription(self) -> t.Optional[str]:
        return self._short_description

    def runTest(self) -> None:
        raise NotImplementedError("This test already ran in a worker process.")


_worker_args: t.Optional[_WorkerArgs] = None


def create_testing_engine_adapters(
    model_test_metadata: list[ModelTestMetadata],
    config: C,
    selected_gateway: str,
    default_catalog: str | None = None,
    default_catalog_dialect: str = "",
) -> t.Dict[ModelTestMetadata, EngineAdapter]:
    testing_adapter_by_gateway: t.Dict[str, EngineAdapter] = {}
    metadata_to_adapter = {}

    for metadata in model_test_metadata:
        gateway = metadata.body.get("gateway") or selected_gateway
        test_connection = config.get_test_connection(
            gateway, default_catalog, default_catalog_dialect
        )

        concurrent_tasks = test_connection.concurrent_tasks

        is_duckdb_connection = isinstance(test_connection, BaseDuckDBConnectionConfig)
        adapter = None
        if is_duckdb_connection:
            # Ensure DuckDB connections are fully isolated from each other
            # by forcing the creation of a new adapter with SingletonConnectionPool
            test_connection.concurrent_tasks = 1
            adapter = test_connection.create_engine_adapter(register_comments_override=False)
            test_connection.concurrent_tasks = concurrent_tasks
        elif gateway not in testing_adapter_by_gateway:
            # All other engines can share connections between threads
            testing_adapter_by_gateway[gateway] = test_connection.create_engine_adapter(
                register_comments_override=False
            )

        metadata_to_adapter[metadata] = adapter or testing_adapter_by_gateway[gateway]

    return metadata_to_adapter


def _init_test_worker(args: _WorkerArgs) -> None:
    global _worker_args
    _worker_args = args


def _run_tests_in_worker(indexes: t.List[int]) -> t.List[_TestOutcome]:
    """Runs the selected tests at the given indexes one after the other in a worker process.

    Each test gets its own connection, which is closed after the test.
    """
    from sqlmesh.core.console import get_console

    args = t.cast(_WorkerArgs, _worker_args)
    outcomes = []
    for index in indexes:
        metadata = args.model_test_metadata[index]
        engine_adapter = create_testing_engine_adapters(
            model_test_metadata=[metadata],
            config=args.config,
            selected_gateway=args.selected_gateway,
            default_catalog=args.default_catalog,
            default_catalog_dialect=args.default_catalog_dialect,
        )[metadata]
        try:
            test = ModelTest.create_test(
                body=metadata.body,
                test_name=metadata.test_name,
                models=args.models,
                engine_adapter=engine_adapter,
                dialect=args.dialect,
                path=metadata.path,
                default_catalog=args.default_catalog,
                preserve_fixtures=args.preserve_fixtures,
                verbosity=args.verbosity,
            )
            if not test:
                continue
            result = t.cast(
                ModelTextTestResult,
                ModelTextTestRunner().run(t.cast(unittest.TestCase, test)),
            )
        finally:
            engine_adapter.close()

        # Merge the result like the in-process runner does, so that the same progress character
        # is printed and the same failures and errors are kept.
        merged = ModelTextTestResult(
            stream=unittest.runner._WritelnDecorator(StringIO()),  # type: ignore
            descriptions=True,
            verbosity=1,
            console=get_console(),
        )
        merged.merge(result)
        outcomes.append(
            _TestOutcome(
                test_name=test.test_name,
                path=test.path,
                model_fqn=test.model.fqn,
                description=str(test),
                short_description=test.shortDescription(),
                tests_run=merged.testsRun,
                succeeded=bool(merged.successes),
                failures=[failure for _, failure in merged.failures],
                failure_tables=merged.failure_tables,
                errors=[error for _, error in merged.errors],
                skipped=[reason for _, reason in merged.skipped],
            )
        )
    return outcomes


def _run_tests_in_processes(
    args: _WorkerArgs, processes: int, combined_results: ModelTextTestResult
) -> None:
    """Runs the tests in forked worker processes and adds their outcomes to `combined_results`.

    The workers inherit the loaded project, so it is neither reloaded nor pickled. They take
    small batches of the tests and return picklable outcomes, which are added in the order in
    which the tests were selected.
    """
    from sqlmesh.core.console import get_console

    num_tests = len(args.model_test_metadata)

    # Connect once before forking, so that the workers don't race to install the extensions
    # of the test connection.
    for engine_adapter in create_testing_engine_adapters(
        model_test_metadata=args.model_test_metadata[:1],
        config=args.config,
        selected_gateway=args.selected_gateway,
        default_catalog=args.default_catalog,
        default_catalog_dialect=args.default_catalog_dialect,
    ).values():
        engine_adapter.fetchone("SELECT 1")
        engine_adapter.close()

    get_console().log_status_update(f"created: {processes}/{processes} workers [{num_tests} tests]")

    # Small batches balance the load between the workers.
    batch_size = max(1, min(8, num_tests // (processes * 4)))
    batches = [
        list(range(start, min(start + batch_size, num_tests)))
        for start in range(0, num_tests, batch_size)
    ]
    # The workers must not destroy objects they inherit, such as unreachable DuckDB connections
    # of earlier tests: a DuckDB database destroyed in a forked process waits forever for its
    # threads, which only exist in this process. So collect the garbage here and freeze the rest
    # before forking, which keeps the workers' garbage collection away from inherited objects.
    gc.collect()
    gc.freeze()
    try:
        with create_process_pool_executor(
            initializer=_init_test_worker, initargs=(args,), max_workers=processes
        ) as pool:
            futures = [pool.submit(_run_tests_in_worker, batch) for batch in batches]
            # The batches are consecutive, so their outcomes are in selection order.
            outcomes = [outcome for future in futures for outcome in future.result()]
    finally:
        gc.unfreeze()

    for outcome in outcomes:
        test = _WorkerModelTest(outcome, args.models[outcome.model_fqn])
        combined_results.testsRun += outcome.tests_run
        if outcome.succeeded:
            combined_results.successes.append(test)
        combined_results.failures.extend((test, failure) for failure in outcome.failures)
        combined_results.failure_tables.extend(outcome.failure_tables)
        combined_results.errors.extend((test, error) for error in outcome.errors)
        combined_results.skipped.extend((test, reason) for reason in outcome.skipped)


def run_tests(
    model_test_metadata: list[ModelTestMetadata],
    models: UniqueKeyDict[str, Model],
    config: C,
    selected_gateway: str,
    dialect: str | None = None,
    verbosity: Verbosity = Verbosity.DEFAULT,
    preserve_fixtures: bool = False,
    stream: t.TextIO | None = None,
    default_catalog: str | None = None,
    default_catalog_dialect: str = "",
    processes: int = 1,
) -> ModelTextTestResult:
    """Create a test suite of ModelTest objects and run it.

    Args:
        model_test_metadata: A list of ModelTestMetadata named tuples.
        models: All models to use for expansion and mapping of physical locations.
        verbosity: The verbosity level.
        preserve_fixtures: Preserve the fixture tables in the testing database, useful for debugging.
        processes: The number of forked worker processes to run the tests in. With 0 or 1, and
            on Windows, the tests run in this process, in `concurrent_tasks` threads of the
            test connection.
    """
    default_test_connection = config.get_test_connection(
        gateway_name=selected_gateway,
        default_catalog=default_catalog,
        default_catalog_dialect=default_catalog_dialect,
    )

    lock = threading.Lock()

    from sqlmesh.core.console import get_console

    combined_results = ModelTextTestResult(
        stream=unittest.runner._WritelnDecorator(stream or StringIO()),  # type: ignore
        verbosity=2 if verbosity >= Verbosity.VERBOSE else 1,
        descriptions=True,
        console=get_console(),
    )

    if processes > 1 and len(model_test_metadata) > 1 and not IS_WINDOWS:
        start_time = time.perf_counter()
        _run_tests_in_processes(
            _WorkerArgs(
                model_test_metadata=model_test_metadata,
                models=models,
                config=config,
                selected_gateway=selected_gateway,
                dialect=dialect,
                verbosity=verbosity,
                preserve_fixtures=preserve_fixtures,
                default_catalog=default_catalog,
                default_catalog_dialect=default_catalog_dialect,
            ),
            processes=min(processes, len(model_test_metadata)),
            combined_results=combined_results,
        )
        combined_results.duration = round(time.perf_counter() - start_time, 2)
        return combined_results

    metadata_to_adapter = create_testing_engine_adapters(
        model_test_metadata=model_test_metadata,
        config=config,
        selected_gateway=selected_gateway,
        default_catalog=default_catalog,
        default_catalog_dialect=default_catalog_dialect,
    )

    # Ensure workers are not greater than the number of tests
    num_workers = min(len(model_test_metadata) or 1, default_test_connection.concurrent_tasks)

    def _run_single_test(test: ModelTest) -> ModelTextTestResult:
        result = t.cast(
            ModelTextTestResult,
            ModelTextTestRunner().run(t.cast(unittest.TestCase, test)),
        )

        with lock:
            combined_results.merge(result)

        return result

    test_results = []

    start_time = time.perf_counter()
    try:
        # Build ModelTest instances on the calling thread before workers start. create_test()
        # can call to_datetime() / ttl_cache (time.time()), which races with another worker's
        # time_machine freeze when execution_time is set under concurrent_tasks > 1.
        # NOTE: We can run create_tests in a separate parallel stage for a future optimization.
        # We just can't overlap runs/creations.
        tests: list[ModelTest] = []
        for metadata, engine_adapter in metadata_to_adapter.items():
            test = ModelTest.create_test(
                body=metadata.body,
                test_name=metadata.test_name,
                models=models,
                engine_adapter=engine_adapter,
                dialect=dialect,
                path=metadata.path,
                default_catalog=default_catalog,
                preserve_fixtures=preserve_fixtures,
                concurrency=num_workers > 1,
                verbosity=verbosity,
            )
            if test:
                tests.append(test)

        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = [pool.submit(_run_single_test, test) for test in tests]

            for future in concurrent.futures.as_completed(futures):
                test_results.append(future.result())
    finally:
        for engine_adapter in set(metadata_to_adapter.values()):
            # The engine adapters list might have duplicates, so we ensure that we close each adapter once
            if engine_adapter:
                engine_adapter.close()

    end_time = time.perf_counter()

    combined_results.duration = round(end_time - start_time, 2)

    return combined_results
