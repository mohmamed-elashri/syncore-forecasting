"""Standalone AST guard enforcing zero cross-module private imports or attribute accesses.

Scans every ``*.py`` file under ``src/forecasting/`` and reports any:
1. ``from <module> import _private_name`` (excluding dunder names ``__...__``).
2. ``<obj>._private_attr`` (excluding ``self._...``, ``cls._...``, and dunder names).

Returns exit code 0 when clean, 1 if any violations are found.
"""

from __future__ import annotations

import argparse
import ast
import sys
from collections.abc import Sequence
from pathlib import Path

DEFAULT_SRC_ROOT: Path = Path(__file__).resolve().parents[1] / "src" / "forecasting"


def _is_single_underscore_private(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def find_private_import_violations(src_root: Path | None = None) -> list[str]:
    """Return sorted list of private import / attribute access violations under ``src_root``."""
    root = DEFAULT_SRC_ROOT if src_root is None else Path(src_root)
    if not root.is_dir():
        raise FileNotFoundError(f"Source directory not found: {root}")

    py_files = sorted(root.rglob("*.py"))
    if not py_files:
        raise ValueError(f"No Python files found under {root}")

    violations: list[str] = []
    for py_file in py_files:
        rel_path = py_file.relative_to(root).as_posix()
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if _is_single_underscore_private(alias.name):
                        violations.append(
                            f"{rel_path}:{node.lineno}: imports private symbol "
                            f"{alias.name!r} from {node.module!r}"
                        )
            elif isinstance(node, ast.Attribute) and _is_single_underscore_private(node.attr):
                if isinstance(node.value, ast.Name) and node.value.id in {"self", "cls"}:
                    continue
                violations.append(
                    f"{rel_path}:{node.lineno}: accesses private attribute "
                    f"{ast.unparse(node.value)}.{node.attr}"
                )

    return sorted(violations)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Check src/forecasting for cross-module private imports or attribute accesses."
    )
    parser.add_argument(
        "--src-root",
        type=Path,
        default=DEFAULT_SRC_ROOT,
        help=f"Root package directory to scan (default: {DEFAULT_SRC_ROOT}).",
    )
    args = parser.parse_args(argv)

    violations = find_private_import_violations(args.src_root)
    if violations:
        print(
            f"FAILED: found {len(violations)} private cross-module violation(s) under {args.src_root}:",
            file=sys.stderr,
        )
        for item in violations:
            print(f"  - {item}", file=sys.stderr)
        return 1

    checked_count = len(list(args.src_root.rglob("*.py")))
    print(f"OK: checked {checked_count} Python files under {args.src_root}; 0 violations.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
