import argparse
import os
import time
from uuid import uuid4

import requests

from anomaly import registry
from anomaly.stream import EVENTS, producer, send

URL = os.getenv("API_URL", "http://localhost:8000")


def wait_for(check, seconds=60):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if result := check():
            return result
        time.sleep(0.5)
    raise TimeoutError(check.__name__)


def test_flow():
    session = requests.Session()
    run = "check-" + uuid4().hex[:12]
    body = registry.PROBE.model_dump(mode="json")
    body.update(run_id=run, event_id=run + "-1")
    assert session.get(URL + "/ready", timeout=10).ok
    assert "/score" in session.get(URL + "/openapi.json", timeout=5).json()["paths"]
    invalid = dict(body, metrics=dict(body["metrics"], rate=1.5))
    assert session.post(URL + "/score", json=invalid, timeout=10).status_code == 422
    reference = session.post(URL + "/score", json=body, timeout=10).json()
    send(producer(), EVENTS, run, "{}")
    for item in (body, body, dict(body, event_id=run + "-2")):
        assert session.post(URL + "/events", json=item, timeout=15).status_code == 202

    def stored():
        rows = session.get(URL + "/predictions", params={"run_id": run}, timeout=5).json()
        return rows if any(r["event_id"] == run + "-2" for r in rows) else None

    rows = wait_for(stored)
    assert len(rows) == 2
    first = next(r for r in rows if r["event_id"] == body["event_id"])
    for key in ["anomaly_score", "threshold", "model_version", "is_anomaly"]:
        assert first[key] == reference[key]
    assert (
        session.get(
            URL + "/predictions",
            params={"run_id": run, "is_anomaly": not first["is_anomaly"]},
            timeout=5,
        ).json()
        == []
    )
    print("API, validation, Kafka, PostgreSQL, deduplication OK", run, reference)


def test_reload():
    from mlflow import MlflowClient

    client = MlflowClient()
    previous = registry.active()
    copy = client.create_model_version(registry.NAME, previous.source, previous.run_id)
    try:
        registry.promote(copy.version)
        wait_for(
            lambda: requests.get(URL + "/ready", timeout=5).json()["model_version"]
            == str(copy.version)
        )
        wait_for(
            lambda: f'version="{copy.version}"'
            in requests.get(
                os.getenv("SCORER_URL", "http://scorer:9101") + "/metrics", timeout=5
            ).text
        )
        test_flow()
    finally:
        registry.promote(previous.version)
    wait_for(
        lambda: requests.get(URL + "/ready", timeout=5).json()["model_version"]
        == str(previous.version)
    )
    print("Reload and rollback OK", previous.version, copy.version, previous.version)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--reload", action="store_true")
    args = parser.parse_args()
    test_flow()
    if args.reload:
        test_reload()
