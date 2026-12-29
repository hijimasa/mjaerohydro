import gzip
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mjaerohydro import NumpyBackend, TorchBackend  # noqa: E402

GOLDEN = os.path.join(os.path.dirname(__file__), "golden")


def golden(name):
    with gzip.open(os.path.join(GOLDEN, name + ".json.gz"), "rt") as f:
        return json.load(f)


def _backends():
    yield pytest.param("numpy", id="numpy")
    yield pytest.param("torch", id="torch")


@pytest.fixture(params=list(_backends()))
def backend(request):
    if request.param == "numpy":
        return NumpyBackend()
    torch = pytest.importorskip("torch")
    return TorchBackend(device="cpu", dtype=torch.float64)
