import argparse
import hashlib
import json
import logging
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import joblib
import mlflow
import pandas as pd
from mlflow import MlflowClient

from anomaly import db, registry
from anomaly.contracts import Event
from anomaly.demo import sample
from anomaly.model import FEATURES, baseline, drift, fit, split

ROOT = Path(os.getenv("WORK_DIR", ".local/work"))


def quality(frame):
    gaps = frame.groupby(["run_id", "entity_id"]).event_time.diff().dropna()
    return {
        "unique_event_id": frame.event_id.is_unique,
        "required_fields": not frame.isna().any().any(),
        "numeric_types": all(pd.api.types.is_numeric_dtype(frame[k]) for k in FEATURES),
        "domain": bool(
            (frame["count"] >= 0).all()
            and frame.rate.between(0, 1).all()
            and (frame.p95_ms >= 0).all()
        ),
        "intervals": bool((gaps == pd.Timedelta(minutes=1)).all()),
        "fresh": pd.Timedelta(0)
        <= pd.Timestamp.now(tz="UTC") - frame.event_time.max()
        < pd.Timedelta(days=2),
    }


def check(frame):
    checks = quality(frame)
    rows = "".join(
        f"<tr><td>{name}</td><td>{'OK' if ok else 'FAIL'}</td></tr>" for name, ok in checks.items()
    )
    with tempfile.NamedTemporaryFile(mode="w", dir=ROOT, delete=False) as report:
        report.write(
            f'<!doctype html><meta charset="utf-8"><title>Data quality</title>'
            f"<h1>Data quality</h1><p>{datetime.now(timezone.utc)}</p><table>{rows}</table>"
        )
    Path(report.name).replace(ROOT / "quality.html")
    if not all(checks.values()):
        raise ValueError(f"Data quality failed: {checks}")


def prepare():
    frame = db.training_frame()
    check(frame)
    frame.to_parquet(ROOT / "snapshot.parquet", index=False)


def train():
    data = pd.read_parquet(ROOT / "snapshot.parquet")
    normal, validation, control = split(data)
    start = perf_counter()
    model = fit(normal, validation)
    elapsed = perf_counter() - start
    joblib.dump(model, ROOT / "detector.joblib")
    metrics = model.report(control)
    base = baseline(normal, validation, control)
    params = dict(
        seed=42,
        trees=model.forest.n_estimators,
        threshold=model.threshold,
        start=str(data.event_time.min()),
        end=str(data.event_time.max()),
        validation_start=str(validation.event_time.min()),
        control_start=str(control.event_time.min()),
        train_rows=len(normal),
        data_hash=hashlib.sha256(data.to_csv(index=False).encode()).hexdigest(),
        code_hash=hashlib.sha256(
            b"".join(p.read_bytes() for p in sorted(Path(__file__).parent.glob("*.py")))
        ).hexdigest(),
    )
    mlflow.set_experiment("anomaly")
    with mlflow.start_run() as run:
        mlflow.log_params(params)
        mlflow.log_metric("fit_seconds", elapsed)
        for prefix, report in [("control", metrics), ("iqr", base), ("psi", drift(model, control))]:
            mlflow.log_metrics({f"{prefix}_{k}": v for k, v in report.items() if v is not None})
        mlflow.log_artifact(str(ROOT / "detector.joblib"))
        mlflow.log_dict(Event.model_json_schema(), "schema.json")
        mlflow.log_dict({"model": metrics, "iqr": base}, "control.json")
        (ROOT / "run_id").write_text(run.info.run_id)
    print(json.dumps({"control": metrics, "iqr": base}))


def allowed(candidate, current):
    return candidate["f1"] >= current["f1"] and candidate["false_alarms"] <= current["false_alarms"]


def publish():
    client = MlflowClient()
    run_id = (ROOT / "run_id").read_text().strip()
    run = client.get_run(run_id)
    current = registry.active()
    decision = "approved"
    if current:
        champion = client.get_run(current.run_id)
        keys = ["code_hash", "data_hash"]
        if all(run.data.params[k] == champion.data.params[k] for k in keys):
            decision = "unchanged"
        else:
            _, _, control = split(pd.read_parquet(ROOT / "snapshot.parquet"))
            previous = registry.load(current).report(control)
            candidate = joblib.load(ROOT / "detector.joblib").report(control)
            if not allowed(candidate, previous):
                decision = "rejected"
    client.set_tag(run_id, "decision", decision)
    print(decision)
    if decision != "approved":
        return
    versions = client.search_model_versions(f"run_id='{run_id}'")
    version = (
        versions[0]
        if versions
        else mlflow.register_model(f"runs:/{run_id}/detector.joblib", registry.NAME)
    )
    registry.promote(version.version)


def benchmark():
    rows = []
    for i in range(6):
        start = datetime(2026, 1, i + 1, tzinfo=timezone.utc)
        for event, target in sample(start, f"bench-{i}", 2000 + i, 600):
            rows.append(
                {
                    **event.model_dump(exclude={"metrics"}),
                    **event.metrics.model_dump(),
                    "target": target,
                }
            )
    frame = pd.DataFrame(rows)
    normal, validation, _ = split(frame[frame.run_id != "bench-5"])
    test = frame[frame.run_id == "bench-5"]
    model = fit(normal, validation)
    print(
        json.dumps(
            {
                "test_size": len(test),
                "model": model.report(test),
                "iqr": baseline(normal, validation, test),
            },
            indent=2,
        )
    )


def init():
    db.initialize()
    if not registry.active():
        prepare()
        train()
        publish()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "step", choices=["init", "prepare", "train", "publish", "check", "benchmark", "rollback"]
    )
    parser.add_argument("--version", type=int)
    args = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    if args.step == "rollback":
        if not args.version:
            parser.error("--version is required")
        registry.promote(args.version)
    elif args.step == "check":
        check(db.training_frame())
    else:
        {
            "init": init,
            "prepare": prepare,
            "train": train,
            "publish": publish,
            "benchmark": benchmark,
        }[args.step]()
