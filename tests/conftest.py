"""Shared fixtures. Live-database tests use the `runner` fixture and the `neo4j` marker."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


@pytest.fixture(scope="session")
def runner():
    """A connected GraphRunner, or skip the test when Neo4j is unreachable."""
    try:
        from retrieval.runner import GraphRunner
        r = GraphRunner()          # verify_connectivity() runs in the constructor
    except Exception as exc:  # noqa: BLE001
        pytest.skip("Neo4j unavailable: %s" % exc)
    yield r
    r.close()


@pytest.fixture(scope="session")
def predictor():
    """A loaded PodiumPredictor, or skip when the model files are missing."""
    from prediction import PodiumPredictor
    p = PodiumPredictor(os.path.join(ROOT, "model"))
    if not p.ready:
        pytest.skip("model files missing: %s" % p.error)
    return p


BASE_RECORD = dict(grid_filled=1, quali_pos=1, drv_pts_prev=100.0, drv_standing_prev=1,
                   con_pts_prev=150.0, con_standing_prev=1)


@pytest.fixture()
def record():
    return dict(BASE_RECORD)
