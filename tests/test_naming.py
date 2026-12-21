"""Guard the vocabulary the team agreed on, at the identifier level.

``numeric_observations_*`` means "a numeric sales value exists". The old name
implied confirmed uncensored demand, which this data cannot support, so it must
not come back as a column, a variable, a function or a keyword argument.

The guard parses every .py file under src/, scripts/ and tests/ and inspects the
AST. What it catches: a string constant used as a column name or dict key, an
``ast.Name``, an ``ast.Attribute``, a parameter (``ast.arg``), a keyword
argument (``ast.keyword``), a function or class name, an import or import alias
(``ast.alias``, both the module path and the ``as`` name), an ``except ... as``
binding, ``global`` and ``nonlocal`` declarations, and ``match`` capture, star
and mapping-rest names. A literal part of an f-string is a constant too, so it
is caught.

What it cannot catch, by construction: a name assembled at runtime (``"valid_"
+ "observations"``, ``"".join([...])``, ``f"{prefix}_observations"``), a name
reached through ``getattr`` or a dict built from a variable, a column name that
arrives from a config file or a caller outside this repository, or a name that
lives only in a non-Python file. Those are outside static analysis of this
repository's source; the guard narrows the hole, it does not close every path.

Docs are not parsed, which is where the history of the rename belongs.
"""
import ast
from pathlib import Path

from src.forecasting.features import COUNT_COLUMNS, FEATURE_COLUMNS

REPO = Path(__file__).resolve().parents[1]

# Assembled at runtime so this file cannot match itself.
BANNED = "valid_" + "observations"


def _python_files():
    for folder in ("src", "scripts", "tests"):
        yield from sorted((REPO / folder).rglob("*.py"))


def _banned_identifiers(tree: ast.AST) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []

    def hit(lineno: int, name: str | None) -> None:
        if name and BANNED in name:
            found.append((lineno, name))

    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            hit(node.lineno, node.id)
        elif isinstance(node, ast.Attribute):
            hit(node.lineno, node.attr)
        elif isinstance(node, ast.arg):
            hit(node.lineno, node.arg)
        elif isinstance(node, ast.keyword):
            hit(node.lineno, node.arg)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            hit(node.lineno, node.name)
        elif isinstance(node, ast.alias):
            hit(node.lineno, node.name)
            hit(node.lineno, node.asname)
        elif isinstance(node, ast.ExceptHandler):
            hit(node.lineno, node.name)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            for name in node.names:
                hit(node.lineno, name)
        elif isinstance(node, ast.MatchAs):
            hit(node.lineno, node.name)
        elif isinstance(node, ast.MatchStar):
            hit(node.lineno, node.name)
        elif isinstance(node, ast.MatchMapping):
            hit(node.lineno, node.rest)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str):
            hit(node.lineno, node.value)
        elif isinstance(node, ast.Dict):
            for key in node.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    hit(node.lineno, key.value)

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


def test_the_guard_catches_a_column_string():
    assert _banned_identifiers(ast.parse('frame["%s_7"] = 0' % BANNED))


def test_the_guard_catches_a_variable_and_a_function_name():
    tree = ast.parse(
        "def %s_fn():\n    %s_7 = 1\n    return %s_7" % (BANNED, BANNED, BANNED)
    )
    names = {name for _, name in _banned_identifiers(tree)}
    assert BANNED + "_fn" in names
    assert BANNED + "_7" in names


def test_the_guard_catches_a_parameter_and_a_keyword_argument():
    assert _banned_identifiers(ast.parse("def f(%s_7):\n    pass" % BANNED))
    assert _banned_identifiers(ast.parse("f(%s_7=1)" % BANNED))


def test_the_guard_catches_imports_and_aliases():
    assert _banned_identifiers(ast.parse("import %s_helpers" % BANNED))
    assert _banned_identifiers(
        ast.parse("from x import y as %s_helpers" % BANNED)
    )


def test_the_guard_catches_an_except_binding():
    tree = ast.parse(
        "try:\n    pass\nexcept Exception as %s_err:\n    pass" % BANNED
    )
    assert _banned_identifiers(tree)


def test_the_guard_catches_global_and_nonlocal_declarations():
    assert _banned_identifiers(
        ast.parse("def f():\n    global %s_7" % BANNED)
    )
    tree = ast.parse(
        "def outer():\n"
        "    %s_7 = 1\n"
        "    def inner():\n"
        "        nonlocal %s_7\n" % (BANNED, BANNED)
    )
    assert _banned_identifiers(tree)


def test_the_guard_catches_match_pattern_names():
    tree = ast.parse(
        "match value:\n"
        "    case [%s_first, *%s_rest]:\n"
        "        pass\n"
        "    case {'k': v, **%s_map_rest}:\n"
        "        pass\n"
        % (BANNED, BANNED, BANNED)
    )
    names = {name for _, name in _banned_identifiers(tree)}
    assert any(name.endswith("_first") for name in names)
    assert any(name.endswith("_rest") for name in names)
    assert any(name.endswith("_map_rest") for name in names)


def test_the_guard_catches_an_f_string_literal_part():
    # A literal part of an f-string is a constant, so this is caught; a name
    # assembled entirely at runtime is not, and the module docstring says so.
    assert _banned_identifiers(ast.parse('f"%s_{x}_7"' % BANNED))


def test_the_guard_does_not_scan_prose():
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
