import sys
import time

import requests


def check_stack(run_id):
    deadline = time.monotonic() + 90
    expected = {"api", "scorer", "writer", "node"}
    while time.monotonic() < deadline:
        response = requests.get(
            "http://localhost:8000/predictions", params={"run_id": run_id, "limit": 200}, timeout=5
        )
        response.raise_for_status()
        rows = response.json()
        targets = requests.get("http://localhost:9090/api/v1/targets", timeout=5)
        targets.raise_for_status()
        healthy = {
            target["labels"]["job"]
            for target in targets.json()["data"]["activeTargets"]
            if target["health"] == "up"
        }
        status = requests.get("http://localhost:8081/health", timeout=5)
        status.raise_for_status()
        scheduler = status.json()["scheduler"]["status"]
        labeled = {row["event_id"] for row in rows if row["actual_anomaly"] is not None}
        print(f"events={len(rows)} labeled={len(labeled)} up={sorted(healthy)} scheduler={scheduler}")
        if len(rows) == len(labeled) == 120 and expected <= healthy and scheduler == "healthy":
            return
        time.sleep(3)
    raise RuntimeError("The demo stream or monitoring did not become ready")


if __name__ == "__main__":
    check_stack(sys.argv[1])
