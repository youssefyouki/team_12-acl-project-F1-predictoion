"""
runner.py — Neo4j connection and query execution.

Usage:
    from retrieval.runner import GraphRunner

    runner = GraphRunner()           # reads config.txt in the project root
    rows   = runner.run(cypher, params)
    runner.close()

    # or as a context manager:
    with GraphRunner() as runner:
        rows = runner.run(cypher, params)

config.txt search order:
    1. The directory containing this file (retrieval/)
    2. The parent directory (project root)
    3. The grandparent directory
    If not found in any of those, FileNotFoundError is raised.

NOTE: config.txt must be in .gitignore — it contains the database password.
"""

from __future__ import annotations

import logging
import os



class _NeverRaised(Exception):
    """Placeholder so `except ServiceUnavailable` never swallows unrelated errors."""


try:
    from neo4j import GraphDatabase
    from neo4j.exceptions import AuthError, ServiceUnavailable  # re-exported for callers
except ImportError:
    GraphDatabase = None          # type: ignore[assignment]
    ServiceUnavailable = _NeverRaised  # type: ignore[assignment,misc]
    AuthError = _NeverRaised           # type: ignore[assignment,misc]

log = logging.getLogger(__name__)


def _read_config(path: str) -> dict:
    cfg: dict = {}
    with open(path, encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            cfg[k.strip().upper()] = v.strip()
    for key in ("URI", "USERNAME", "PASSWORD"):
        if key not in cfg:
            raise ValueError(f"config.txt is missing the key {key}")
    return cfg


class GraphRunner:
    """Thin wrapper around a Neo4j driver.  One instance per app session."""

    def __init__(self, config_path: str | None = None):
        if GraphDatabase is None:
            raise ImportError(
                "neo4j is required to use GraphRunner: pip install neo4j"
            )
        if config_path is None:
            # Walk up from this file's directory looking for config.txt
            here = os.path.dirname(os.path.abspath(__file__))
            candidates = [here, os.path.dirname(here), os.path.dirname(os.path.dirname(here))]
            for candidate in candidates:
                p = os.path.join(candidate, "config.txt")
                if os.path.exists(p):
                    config_path = p
                    break
            if config_path is None:
                raise FileNotFoundError(
                    "config.txt not found (searched retrieval/, project root, and parent). "
                    "Place it in the project root with URI=, USERNAME=, and PASSWORD= keys. "
                    "Add config.txt to .gitignore so the password is never committed."
                )
        cfg = _read_config(config_path)
        self._driver = GraphDatabase.driver(
            cfg["URI"], auth=(cfg["USERNAME"], cfg["PASSWORD"])
        )
        # The driver connects lazily; fail here, not on the first query.
        try:
            self._driver.verify_connectivity()
        except Exception:
            self._driver.close()
            raise
        log.debug("GraphRunner connected to %s", cfg["URI"])

    # ------------------------------------------------------------------
    def run(self, cypher: str, params: dict | None = None) -> list:
        """Execute a read-only Cypher query and return rows as plain dicts.

        Uses session.execute_read() to declare read-only intent, which allows
        routing to read replicas in a cluster and prevents accidental writes.

        Raises ServiceUnavailable when Neo4j is not reachable and AuthError when
        the credentials in config.txt are wrong.
        """
        params = params or {}

        def _work(tx):
            result = tx.run(cypher, params)
            return [dict(r) for r in result]

        with self._driver.session() as session:
            return session.execute_read(_work)

    # ------------------------------------------------------------------
    def close(self):
        self._driver.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
