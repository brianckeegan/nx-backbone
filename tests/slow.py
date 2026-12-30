"""The example networks as test parameters, most of them marked as slow.

A pull request tests one network of each kind and the smallest; the full run tests all of them
(see "Continuous integration" in docs/contributing.rst).
"""

import pytest

import nx_backbone as nb

QUICK = ("florida_bay", "us_senators", "drug_classes", "southern_women", "karate_club")
NETWORKS = [
    name if name in QUICK else pytest.param(name, marks=pytest.mark.slow)
    for name in nb.dataset_info()
]
