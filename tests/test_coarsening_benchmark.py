"""The stored comparison of the coarsening methods, and what the guide says about it."""

import csv
import importlib.util
import statistics
from collections import defaultdict
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "_data" / "coarsening_benchmark.csv"
SCRIPT = ROOT / "scripts" / "run_coarsening_benchmark.py"
if not DATA.exists() or not SCRIPT.exists():
    pytest.skip("docs or scripts not available", allow_module_level=True)

_spec = importlib.util.spec_from_file_location("run_coarsening_benchmark", SCRIPT)
script = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(script)
NEIGHBORS = {"communities", "matching_coarsening", "spectral_coarsening"}
SIMILAR = {
    "reconstruction_coarsening",
    "structural_equivalence",
    "automorphic_equivalence",
}

with open(DATA, encoding="utf-8", newline="") as handle:
    HEADER, *ROWS = csv.reader(handle)


@pytest.mark.parametrize("network", ["karate_club", "les_miserables", "florida_bay"])
def test_stored_values_are_current(network):
    stored = [row for row in ROWS if row[0] == network]
    for new, old in zip(script.rows(network), stored, strict=True):
        assert [str(value) for value in new[:5]] == old[:5]
        expected = [float(value) for value in old[5:]]
        assert [float(value) for value in new[5:]] == pytest.approx(
            expected, rel=0.01, abs=1e-6
        )


def test_every_network_keeps_half_of_its_nodes():
    assert {row[0] for row in ROWS} == set(script.NETWORKS)
    assert all(2 * int(row[3]) - int(row[2]) in (0, 1) for row in ROWS)


def test_the_guide_says_what_the_values_show():
    error, fit = defaultdict(dict), defaultdict(dict)
    for row in ROWS:
        record = dict(zip(HEADER, row, strict=True))
        error[record["network"]][record["method"]] = float(record["eigenvalue_error"])
        fit[record["network"]][record["method"]] = float(record["r_squared"])
    assert all(min(e, key=e.get) == "spectral_coarsening" for e in error.values())
    assert min(f[m] for f in fit.values() for m in SIMILAR) == pytest.approx(
        0.74, abs=0.005
    )

    def median(table, method):
        return statistics.median(values[method] for values in table.values())

    chance = median(error, "random pairs")
    assert all(median(error, m) < chance / 10 for m in NEIGHBORS)
    assert all(median(fit, m) < 0.5 for m in NEIGHBORS)
    worse = [e[m] > e["random pairs"] for e in error.values() for m in SIMILAR]
    assert sum(worse) > len(worse) / 2
