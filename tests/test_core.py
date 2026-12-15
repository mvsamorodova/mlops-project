from datetime import datetime, timezone

import pandas as pd
import pytest
from pydantic import ValidationError

from anomaly.contracts import Event, Scored
from anomaly.demo import sample
from anomaly.model import baseline, fit, split
from anomaly.registry import LiveModel, PROBE
from anomaly.training import allowed, quality


@pytest.fixture(scope="module")
def data():
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    return pd.DataFrame(
        [
            {
                **event.model_dump(exclude={"metrics"}),
                **event.metrics.model_dump(),
                "target": target,
            }
            for event, target in sample(start, "test", 42, 1200)
        ]
    )


@pytest.mark.parametrize(
    "change", [{"rate": 1.1}, {"rate": -1}, {"count": True}, {"p95_ms": float("nan")}]
)
def test_bad_event(change):
    body = PROBE.model_dump()
    body["metrics"].update(change)
    with pytest.raises(ValidationError):
        Event.model_validate(body)


def test_time_split_and_inference(data):
    normal, validation, test = split(data)
    assert not normal.target.any()
    assert (
        normal.event_time.max()
        < validation.event_time.min()
        <= validation.event_time.max()
        < test.event_time.min()
    )
    model = fit(normal, validation)
    assert model.report(test)["detected"] > 0
    assert baseline(normal, validation, test)["incidents"] == 4
    result = model.predict(PROBE, "1")
    assert result.is_anomaly == (result.anomaly_score >= result.threshold)
    with pytest.raises(ValidationError):
        Scored(event=PROBE, prediction=result.model_copy(update={"event_id": "other"}))


def test_quality(data):
    assert quality(data)["intervals"]
    assert not quality(data.drop(index=5))["intervals"]
    assert not quality(pd.concat([data, data]))["unique_event_id"]


def test_gate():
    old = {"f1": 0.8, "false_alarms": 2}
    assert allowed(old, old)
    assert not allowed(dict(old, f1=0.7), old)
    assert not allowed(dict(old, false_alarms=3), old)


def test_failed_reload(monkeypatch):
    live = LiveModel()
    live.current = (object(), "1")
    monkeypatch.setattr("anomaly.registry.active", lambda: type("Version", (), {"version": 2}))

    def fail(_):
        raise ValueError("invalid candidate")

    monkeypatch.setattr("anomaly.registry.load", fail)
    with pytest.raises(ValueError):
        live.refresh()
    assert live.current[1] == "1"
