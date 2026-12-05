"""Item 1: GraphRunner verifies the connection; run_query reports auth vs unreachable."""
from __future__ import annotations

import os
import re

import pytest

pytest.importorskip("neo4j")
from neo4j.exceptions import AuthError, ServiceUnavailable   # noqa: E402

from retrieval import run_query                                # noqa: E402
from retrieval.runner import GraphRunner                       # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG = os.path.join(ROOT, "config.txt")


def _config_with(tmp_path, key, value):
    text = open(CONFIG, encoding="utf-8-sig").read()
    path = tmp_path / "config.txt"
    path.write_text(re.sub(r"(?im)^%s=.*$" % key, "%s=%s" % (key, value), text), encoding="utf-8")
    return str(path)


@pytest.mark.skipif(not os.path.exists(CONFIG), reason="config.txt missing")
def test_database_down_raises_from_the_constructor(tmp_path):
    cfg = _config_with(tmp_path, "URI", "neo4j://localhost:7999")      # nothing listens here
    with pytest.raises(ServiceUnavailable):
        GraphRunner(cfg)


@pytest.mark.neo4j
@pytest.mark.skipif(not os.path.exists(CONFIG), reason="config.txt missing")
def test_wrong_password_raises_auth_error(runner, tmp_path):          # `runner` => DB is up
    cfg = _config_with(tmp_path, "PASSWORD", "definitely-wrong")
    with pytest.raises(AuthError):
        GraphRunner(cfg)


@pytest.mark.neo4j
def test_running_database_connects(runner):
    assert runner.run("RETURN 1 AS ok", {}) == [{"ok": 1}]


class _Raises:
    def __init__(self, exc):
        self.exc = exc

    def run(self, cypher, params):
        raise self.exc


def test_run_query_messages_distinguish_the_failures():
    auth = run_query("driver_performance", {"driver": 1}, _Raises(AuthError("x")))
    down = run_query("driver_performance", {"driver": 1}, _Raises(ServiceUnavailable("x")))
    other = run_query("driver_performance", {"driver": 1}, _Raises(RuntimeError("x")))
    assert "config.txt" in auth["message"] and "USERNAME or PASSWORD" in auth["message"]
    assert "not reachable" in down["message"]
    assert "not reachable" not in other["message"] and "config.txt" not in other["message"]
    assert auth["error"] and down["error"] and other["error"]
