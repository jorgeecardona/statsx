"""The simulation of ``scripts/correlation_coverage.py``, run small (the docs hold the full table)."""

import importlib.util
import math
import sys
from pathlib import Path
from types import ModuleType

import pytest


def _script() -> ModuleType:
    path = Path(__file__).resolve().parent.parent / "scripts" / "correlation_coverage.py"
    spec = importlib.util.spec_from_file_location("correlation_coverage", path)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_the_true_values_without_ties_are_the_closed_forms_and_with_ties_are_close() -> None:
    script = _script()
    assert script.truth(0.5, ties=False) == (0.5, 6.0 / math.pi * math.asin(0.25))
    pearson_true, spearman_true = script.truth(0.5, ties=True)
    assert 0.40 < pearson_true < 0.50
    assert 0.40 < spearman_true < 0.50


def test_a_small_run_has_coverage_near_95_and_the_tables_have_one_line_per_row() -> None:
    script = _script()
    rows = [
        script.run(20, 0.5, 150, seed=5, ties=False),
        script.run(20, 0.0, 150, seed=6, ties=True),
    ]
    first = rows[0]
    for cell in (first.pearson_fisher, first.spearman_bonett_wright, first.spearman_bootstrap):
        assert cell.coverage == pytest.approx(95.0, abs=8.0)
        assert 0.3 < cell.width < 1.2
        assert cell.samples == 150
    assert 0.0 <= rows[1].pearson_size < 15.0
    lines = script.tables(rows).splitlines()
    assert (
        sum(line.startswith("| 20 ") for line in lines) == 5
    )  # two in each of two tables, one size
