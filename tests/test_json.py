import optype as op


def test_value_in_dir() -> None:
    assert "Value" in dir(op.json)


def test_star_import_value() -> None:
    namespace: dict[str, object] = {}
    exec("from optype.json import *\nbound = Value", namespace)  # ruff: ignore[exec-builtin]
    assert namespace["bound"] is op.json.Value


def test_private_value_alias_remains_exported() -> None:
    namespace: dict[str, object] = {}
    exec("from optype.json import *\nbound = _Value", namespace)  # ruff: ignore[exec-builtin]
    assert namespace["bound"] is op.json._Value  # ruff: ignore[private-member-access]
