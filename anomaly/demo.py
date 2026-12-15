import argparse
from datetime import datetime, timedelta, timezone
from uuid import uuid4

import numpy as np
import requests

from anomaly.contracts import Event, Metrics


def sample(start, run_id, seed, size=240):
    rng = np.random.default_rng(seed)
    for i in range(size):
        load = 1 + 0.18 * np.sin(i * np.pi / 60)
        count = int(rng.poisson(300 * load))
        rate = float(rng.beta(5, 245))
        delay = float(rng.normal(350 * load, 36))
        phase = i % 120
        if 24 <= phase < 29:
            count += 130
        spike = 55 <= phase < 59
        shift = 85 <= phase < 95
        if spike:
            rate += rng.uniform(0.08, 0.2)
            delay *= 2.5
        if shift:
            count = int(count * 0.48)
            delay *= 1.65
        event = Event(
            schema_version=1,
            event_id=f"{run_id}-{i}",
            run_id=run_id,
            entity_id="series-1",
            event_time=start + timedelta(minutes=i),
            metrics=Metrics(count=count, rate=round(rate, 5), p95_ms=round(max(0, delay), 2)),
        )
        yield event, spike or shift


def replay(url, size):
    run_id = "demo-" + uuid4().hex[:12]
    start = datetime.now(timezone.utc).replace(second=0, microsecond=0) - timedelta(minutes=size)
    labels = []
    with requests.Session() as session:
        for event, target in sample(start, run_id, int(run_id[-8:], 16), size):
            session.post(
                f"{url}/events", json=event.model_dump(mode="json"), timeout=15
            ).raise_for_status()
            labels.append({"event_id": event.event_id, "is_anomaly": target})
        session.post(f"{url}/labels", json=labels, timeout=15).raise_for_status()
    print(run_id)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--size", type=int, default=120, choices=range(1, 1001), metavar="1..1000")
    args = parser.parse_args()
    replay(args.url, args.size)
