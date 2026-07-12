# Copyright (c) 2026 Aditya Gupta. All rights reserved.
# Shared for academic evaluation only - see LICENSE for terms.

"""End-to-end API test.

Runs the whole flow against the test database: ingest a folder, let the (stubbed)
worker process it, then check that categories, duplicates, people and search all
respond correctly.
"""

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.worker import runner


@pytest.fixture
def client(session_factory):
    # session_factory (from conftest) has already redirected the app at SQLite.
    with TestClient(app) as test_client:
        yield test_client


def _drain_worker(session_factory):
    """Process every pending image, the same way the real worker loop would."""
    session = session_factory()
    try:
        while runner.run_once(session) > 0:
            pass
    finally:
        session.close()


def test_full_ingest_and_query_flow(client, session_factory, sample_dir):
    # 1. Ingest the sample folder. The background scan runs before this returns.
    response = client.post("/ingest/local", json={"path": sample_dir})
    assert response.status_code == 200
    job_id = response.json()["id"]

    # The scan should have registered all five sample images.
    job = client.get(f"/jobs/{job_id}").json()
    assert job["total"] == 5

    # 2. Run the worker to process them.
    _drain_worker(session_factory)

    job = client.get(f"/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert job["processed"] == 5

    # 3. Categories: every processed image should be counted exactly once.
    categories = client.get("/categories").json()
    assert sum(c["count"] for c in categories) == 5

    # 4. Duplicates: base.png + base_copy.png (exact) and base_near.png (near)
    #    should form one group of three.
    groups = client.get("/duplicates").json()
    assert len(groups) == 1
    members = groups[0]["members"]
    assert len(members) == 3
    exact = [m for m in members if m["is_exact"]]
    assert len(exact) == 2  # base.png and its identical copy

    # 5. People: the identical images share a face and should form one person.
    people = client.get("/people").json()
    assert len(people) >= 1

    # 6. Search returns a well-formed, ranked response.
    search = client.get("/search", params={"q": "a photo"}).json()
    assert search["query"] == "a photo"
    assert isinstance(search["results"], list)


def test_ingest_rejects_missing_folder(client):
    response = client.post("/ingest/local", json={"path": "/does/not/exist"})
    assert response.status_code == 400


def test_unknown_job_returns_404(client):
    assert client.get("/jobs/999999").status_code == 404
