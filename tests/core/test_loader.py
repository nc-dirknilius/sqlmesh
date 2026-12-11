import os
import time
import typing as t
from pathlib import Path

import pytest
from pytest_mock.plugin import MockerFixture

from sqlmesh.cli.project_init import init_example_project
from sqlmesh.core import constants as c
from sqlmesh.core.config import Config, ModelDefaultsConfig
from sqlmesh.core.context import Context
from sqlmesh.core.loader import SqlMeshLoader
from sqlmesh.utils.errors import ConfigError

MACRO = """
from sqlmesh import macro


@macro()
def one(evaluator):
    return 1
"""


@pytest.fixture
def sample_models(request):
    models = {
        "sql": {
            "contents": """
MODEL (
    name test_schema.test_model,
    kind FULL,
);

SELECT 1;
""",
            "path": "models/sql_model.sql",
        },
        "python": {
            "contents": """import typing as t
import pandas as pd  # noqa: TID253
from sqlmesh import ExecutionContext, model

@model(
    "test_schema.test_model",
    kind="FULL",
    columns={
        "id": "int",
    }
)
def execute(
    context: ExecutionContext,
    **kwargs: t.Any,
) -> pd.DataFrame:
    return pd.DataFrame([
        {"id": 1}
    ])
""",
            "path": "models/python_model.py",
        },
        "external": {
            "contents": """
- name: test_schema.test_model
  columns:
    id: INT
""",
            "path": "external_models/external_model.yaml",
        },
    }
    requested_models = request.param.split("_")
    return [v for k, v in models.items() if k in requested_models]


@pytest.mark.parametrize(
    "sample_models",
    ["sql_python", "python_external", "sql_external", "sql_python_external"],
    indirect=True,
)
def test_duplicate_model_names_different_kind(tmp_path: Path, sample_models):
    """Test different (SQL, Python and external) models with duplicate model names raises ValueError."""
    model_1, *models = sample_models
    if len(models) == 2:
        model_2, model_3 = models
    else:
        model_2, model_3 = models[0], None

    init_example_project(tmp_path, engine_type="duckdb")
    config = Config(model_defaults=ModelDefaultsConfig(dialect="duckdb"))

    path_1: Path = tmp_path / model_1["path"]
    path_2: Path = tmp_path / model_2["path"]

    path_1.parent.mkdir(parents=True, exist_ok=True)
    path_1.write_text(model_1["contents"])
    path_2.parent.mkdir(parents=True, exist_ok=True)
    path_2.write_text(model_2["contents"])

    if model_3:
        path_3: Path = tmp_path / model_3["path"]
        path_3.parent.mkdir(parents=True, exist_ok=True)
        path_3.write_text(model_3["contents"])

    with pytest.raises(
        ConfigError, match=r'Duplicate model name\(s\) found: "memory"."test_schema"."test_model".'
    ):
        Context(paths=tmp_path, config=config)


@pytest.mark.parametrize("sample_models", ["sql", "external"], indirect=True)
def test_duplicate_model_names_same_kind(tmp_path: Path, sample_models):
    """Test same (SQL and external) models with duplicate model names raises ConfigError."""

    def duplicate_model_path(fpath):
        return Path(fpath).parent / ("duplicate" + Path(fpath).suffix)

    model = sample_models[0]
    init_example_project(tmp_path, engine_type="duckdb")
    config = Config(model_defaults=ModelDefaultsConfig(dialect="duckdb"))

    path_1: Path = tmp_path / model["path"]
    path_1.parent.mkdir(parents=True, exist_ok=True)
    path_1.write_text(model["contents"])

    duplicate_fpath = tmp_path / duplicate_model_path(model["path"])
    duplicate_fpath.write_text(model["contents"])

    with pytest.raises(
        ConfigError,
        match=r".*Duplicate .* model name: 'test_schema.test_model'",
    ):
        Context(paths=tmp_path, config=config)


@pytest.mark.registry_isolation
def test_duplicate_python_model_names_raise_error(tmp_path: Path) -> None:
    """Test python models with duplicate model names raises ConfigError if the functions are not identical."""
    init_example_project(tmp_path, engine_type="duckdb")
    config = Config(model_defaults=ModelDefaultsConfig(dialect="duckdb"))
    model_name = "test_schema.test_model"

    path_a = tmp_path / "models/test_schema/test_model_a.py"
    path_b = tmp_path / "models/test_schema/test_model_b.py"

    model_payload_a = f"""from sqlmesh import model
@model(
    name="{model_name}",
    columns={{'"COL"': "int"}},
)
def my_model(context, **kwargs):
    pass"""

    model_payload_b = f"""import typing as t
import pandas as pd  # noqa: TID253
from sqlmesh import ExecutionContext, model

@model(
    name="{model_name}",
    kind="FULL",
    columns={{
        "id": "int",
    }}
)
def execute(
    context: ExecutionContext,
    **kwargs: t.Any,
) -> pd.DataFrame:
    return pd.DataFrame([
        {{"id": 1}}
    ])
"""

    path_a.parent.mkdir(parents=True, exist_ok=True)
    path_a.write_text(model_payload_a)
    path_b.write_text(model_payload_b)

    with pytest.raises(
        ConfigError,
        match=r"Failed to load model from file '.*'.\n\n  Duplicate name: 'test_schema.test_model'.",
    ):
        Context(paths=tmp_path, config=config)


@pytest.mark.slow
def test_duplicate_python_model_names_no_error(tmp_path: Path) -> None:
    """Test python models with duplicate model names raises no error if the functions are identical."""
    init_example_project(tmp_path, engine_type="duckdb")
    config = Config(model_defaults=ModelDefaultsConfig(dialect="duckdb"))
    model_name = "test_schema.test_model"

    path_a = tmp_path / "models/test_schema1/test_model_a.py"
    path_b = tmp_path / "models/test_schema2/test_model_b.py"

    model_payload_a = f"""from sqlmesh import model
@model(
    name="{model_name}",
    columns={{'"COL"': "int"}},
    description="model_payload_a",
)
def my_model(context, **kwargs):
    pass"""

    model_payload_b = f"""from sqlmesh import model
@model(
    name="{model_name}",
    columns={{'"COL"': "int"}},
    description="model_payload_b",
)
def my_model(context, **kwargs):
    pass"""

    path_a.parent.mkdir(parents=True, exist_ok=True)
    path_b.parent.mkdir(parents=True, exist_ok=True)
    path_a.write_text(model_payload_a)
    context = Context(paths=tmp_path, config=config)
    context.load()
    model = context.get_model(f"{model_name}")
    assert model.description == "model_payload_a"
    path_b.write_text(model_payload_b)
    context.load()  # raise no error to duplicate key if the functions are identical (by registry class_method)


def test_find_model_test_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    init_example_project(tmp_path, engine_type="duckdb")
    with open(tmp_path / "config.yaml", "a", encoding="utf-8") as config_file:
        config_file.write("\nignore_patterns:\n  - tests/test_ignored.yaml\n")
    tests_path = tmp_path / "tests"
    test_path = tests_path / "test_full_model.yaml"
    (tests_path / "test_ignored.yaml").write_text(test_path.read_text())
    (tests_path / "fixture.yaml").write_text(test_path.read_text())

    loader = Context(paths=tmp_path)._loaders[0]

    assert loader.find_model_test_file(test_path) == test_path
    assert [test.test_name for test in loader.load_model_test_file(test_path)] == [
        "test_example_full_model"
    ]

    # A relative path finds the test file under the same path that loading all tests uses.
    monkeypatch.chdir(tmp_path)
    assert loader.find_model_test_file(Path("tests/test_full_model.yaml")) == test_path
    assert [test.path for test in loader.load_model_tests()] == [test_path]

    assert loader.find_model_test_file(tests_path / "test_ignored.yaml") is None
    assert loader.find_model_test_file(tests_path / "fixture.yaml") is None
    assert loader.find_model_test_file(tests_path / "test_missing.yaml") is None
    assert loader.find_model_test_file(tmp_path / "models" / "full_model.sql") is None


def _load_model_cache_hits(context: Context, mocker: MockerFixture) -> t.Dict[str, bool]:
    """Loads the context and returns, per SQL model file, whether its models came from the cache.

    Seed models are not cached, so only the example project's other SQL models are reported.
    """
    get = mocker.spy(SqlMeshLoader._Cache, "get")
    context.load()
    mocker.stop(get)
    hits: t.Dict[str, bool] = {}
    for call, models in zip(get.call_args_list, get.spy_return_list):
        # A model file that missed is read from the cache again after it was loaded.
        hits.setdefault(call.args[1].name, bool(models))
    return {name: hits[name] for name in ("full_model.sql", "incremental_model.sql")}


def _write_preserving_mtime(path: Path, content: str) -> None:
    stat = path.stat()
    path.write_text(content)
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))


def test_model_cache_survives_modification_time_changes(
    tmp_path: Path, mocker: MockerFixture
) -> None:
    init_example_project(tmp_path, engine_type="duckdb")
    Context(paths=tmp_path)

    # A fresh checkout gives every file a new modification time.
    later = time.time() + 60
    for path in tmp_path.rglob("*"):
        if path.is_file() and c.CACHE not in path.relative_to(tmp_path).parts:
            os.utime(path, (later, later))

    assert _load_model_cache_hits(Context(paths=tmp_path, load=False), mocker) == {
        "full_model.sql": True,
        "incremental_model.sql": True,
    }


def test_model_cache_misses_only_changed_model(tmp_path: Path, mocker: MockerFixture) -> None:
    init_example_project(tmp_path, engine_type="duckdb")
    Context(paths=tmp_path)

    full_model = tmp_path / "models" / "full_model.sql"
    _write_preserving_mtime(full_model, full_model.read_text() + "\n-- changed\n")

    assert _load_model_cache_hits(Context(paths=tmp_path, load=False), mocker) == {
        "full_model.sql": False,
        "incremental_model.sql": True,
    }


@pytest.mark.parametrize(
    "change_dependency",
    [
        lambda root: _write_preserving_mtime(
            root / "macros" / "my_macro.py", MACRO.replace("1", "2")
        ),
        lambda root: (root / "macros" / "my_macro.py").unlink(),
        lambda root: _write_preserving_mtime(
            root / "audits" / "assert_positive_order_ids.sql",
            (root / "audits" / "assert_positive_order_ids.sql").read_text() + "\n-- changed\n",
        ),
        lambda root: _write_preserving_mtime(
            root / "config.yaml", (root / "config.yaml").read_text() + "\n# changed\n"
        ),
    ],
    ids=["edit_macro", "delete_macro", "edit_audit", "edit_config"],
)
def test_model_cache_is_invalidated_by_dependency_changes(
    tmp_path: Path, mocker: MockerFixture, change_dependency: t.Callable[[Path], None]
) -> None:
    init_example_project(tmp_path, engine_type="duckdb")
    (tmp_path / "macros" / "my_macro.py").write_text(MACRO)
    Context(paths=tmp_path)

    change_dependency(tmp_path)

    assert _load_model_cache_hits(Context(paths=tmp_path, load=False), mocker) == {
        "full_model.sql": False,
        "incremental_model.sql": False,
    }
