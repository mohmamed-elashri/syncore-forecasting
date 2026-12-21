"""Guard the vocabulary the team agreed on, at the identifier level.

``numeric_observations_*`` means "a numeric sales value exists". The old name
implied confirmed uncensored demand, which this data cannot support, so it must
not come back as a column, a variable, a function or a keyword argument.

This is deliberately AST-based, not a text search: prose that explains the
rename in docs/ is fine, and this file's own ``BANNED`` string is assembled at
runtime, but a real identifier fails the build.
"""
import ast
from pathlib import Path

from src.forecasting.features import COUNT_COLUMNS, FEATURE_COLUMNS

REPO = Path(__file__).resolve().parents[1]

BANNED = "valid_" + "observations"


def _python_files():
    for folder in ("src", "scripts", "tests"):
        yield from sorted((REPO / folder).rglob("*.py"))


def _banned_identifiers(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and BANNED in node.id:
            found.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and BANNED in node.attr:
            found.append((node.lineno, node.attr))
        elif isinstance(node, ast.arg) and BANNED in node.arg:
            found.append((node.lineno, node.arg))
        elif isinstance(node, ast.keyword) and node.arg and BANNED in node.arg:
            found.append((node.lineno, node.arg))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if BANNED in node.name:
                found.append((node.lineno, node.name))
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            if BANNED in node.value:
                found.append((node.lineno, node.value))
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    if BANNED in key.value:
                        found.append((node.lineno, key.value))

    return found


def test_the_old_count_name_does_not_reappear_as_an_identifier():
    violations = []

    for path in _python_files():
        tree = ast.parse(path.read_text(), filename=str(path))
        for lineno, name in _banned_identifiers(tree):
            violations.append(f"{path.relative_to(REPO)}:{lineno} {name!r}")

    assert not violations, (
        f"'{BANNED}' is back as a real identifier. The count means a numeric "
        "sales value, so it is numeric_observations_*:\n" + "\n".join(violations)
    )


def test_the_guard_actually_catches_the_name():
    """The guard has to fail on a real usage, not just pass by accident."""
    assert _banned_identifiers(ast.parse('frame["%s_7"] = 0' % BANNED))
    assert _banned_identifiers(
        ast.parse("def f(%s_7):\n    return %s_7" % (BANNED, BANNED))
    )
    assert _banned_identifiers(ast.parse("f(%s_7=1)" % BANNED))


def test_the_guard_ignores_prose_outside_python():
    """docs/*.md is where the history lives; it is not scanned."""
    scanned = {p.suffix for p in _python_files()}
    assert scanned == {".py"}


def test_the_count_columns_are_named_numeric():
    counts = [
        c for c in FEATURE_COLUMNS
        if c.endswith("_observations_7") or c.endswith("_observations_14")
    ]
    assert counts
    for column in counts:
        assert column.startswith(
            ("numeric_", "observed_", "unobserved_", "stockout_", "missing_")
        ), column
    assert set(COUNT_COLUMNS) == set(counts)
