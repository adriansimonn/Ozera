"""
What one request costs the server: the health check asks the database nothing.
Run from backend/: python -m pytest tests/test_request_costs.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from tests.test_runs import app  # noqa: E402, F401


@pytest.fixture()
def connections():
    """Every connection taken from a database pool while the test runs, whichever engine it belongs to."""
    from sqlalchemy import event
    from sqlalchemy.pool import Pool

    taken: list = []

    def note(dbapi_connection, record, proxy):
        taken.append(record)

    event.listen(Pool, "checkout", note)
    yield taken
    event.remove(Pool, "checkout", note)


def test_the_health_check_asks_the_database_nothing(app, connections):
    assert app.client.get("/runs").status_code == 200 and connections, "the count sees an ordinary route's connection"
    connections.clear()
    answer = app.client.get("/health")
    assert answer.status_code == 200 and answer.json()["status"] == "healthy"
    assert isinstance(answer.json()["available_models"], list) and not connections
