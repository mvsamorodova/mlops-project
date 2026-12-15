from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import precision_recall_curve, precision_recall_fscore_support

from anomaly.contracts import Prediction

FEATURES = ["count", "rate", "p95_ms"]


def features(frame):
    return frame[FEATURES].to_numpy(dtype=np.float64)


def split(frame):
    times = np.sort(frame.event_time.unique())
    if len(times) < 100:
        raise ValueError("Too few distinct windows")

    def boundary(fraction):
        for time in times[int(len(times) * fraction) :]:
            if not frame.loc[frame.event_time == time, "target"].any():
                return time
        raise ValueError("No normal window to separate incidents")

    val, control = boundary(0.6), boundary(0.8)
    sections = [
        frame[frame.event_time < val],
        frame[(frame.event_time >= val) & (frame.event_time < control)],
        frame[frame.event_time >= control],
    ]
    normal = sections[0][~sections[0].target]
    if len(normal) < 50 or any(x.target.nunique() != 2 for x in sections[1:]):
        raise ValueError("Need normal training windows and both classes in validation and control")
    return normal, sections[1], sections[2]


def best_threshold(y, scores):
    precision, recall, thresholds = precision_recall_curve(y, scores)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[f1[:-1].argmax()])


def evaluate(frame, flags):
    target = frame.target.to_numpy(dtype=bool)
    precision, recall, f1, _ = precision_recall_fscore_support(
        target, flags, average="binary", zero_division=0
    )
    ordered = frame.assign(flag=flags).sort_values(["run_id", "entity_id", "event_time"])
    delays = []
    incidents = 0
    for _, group in ordered.groupby(["run_id", "entity_id"]):
        gap = group.event_time.diff() > pd.Timedelta(minutes=1)
        starts = group.target & (~group.target.shift(fill_value=False) | gap)
        for _, incident in group[group.target].groupby(starts.cumsum()):
            incidents += 1
            hits = incident[incident.flag]
            if len(hits):
                delays.append(
                    (hits.event_time.iloc[0] - incident.event_time.iloc[0]).total_seconds()
                )
    false = int((~target & flags).sum())
    return dict(
        precision=float(precision),
        recall=float(recall),
        f1=float(f1),
        false_alarms=false,
        false_per_1440_windows=false * 1440 / len(frame),
        incidents=incidents,
        detected=len(delays),
        incident_recall=len(delays) / max(1, incidents),
        median_delay_s=float(np.median(delays)) if delays else None,
    )


@dataclass
class Detector:
    forest: IsolationForest
    threshold: float
    reference: dict

    def scores(self, frame):
        return -self.forest.score_samples(features(frame))

    def predict(self, event, version):
        x = features(pd.DataFrame([event.metrics.model_dump()]))
        score = float(-self.forest.score_samples(x)[0])
        return Prediction(
            event_id=event.event_id,
            run_id=event.run_id,
            anomaly_score=score,
            threshold=self.threshold,
            is_anomaly=score >= self.threshold,
            model_version=version,
        )

    def report(self, frame):
        return evaluate(frame, self.scores(frame) >= self.threshold)


def fit(train, validation):
    x = features(train)
    forest = IsolationForest(n_estimators=100, random_state=42, n_jobs=1).fit(x)
    threshold = best_threshold(validation.target, -forest.score_samples(features(validation)))
    reference = {}
    for name in FEATURES:
        edges = np.unique(train[name].quantile(np.arange(0.1, 1, 0.1)))
        reference[name] = (edges, distribution(train[name], edges))
    return Detector(forest, threshold, reference)


def baseline(train, validation, test):
    low, high = np.percentile(features(train), [25, 75], axis=0)
    width = np.maximum(high - low, 1e-9)

    def distance(frame):
        x = features(frame)
        return np.maximum((low - x) / width, (x - high) / width).max(axis=1)

    threshold = best_threshold(validation.target, distance(validation))
    return evaluate(test, distance(test) >= threshold)


def distribution(values, edges):
    counts = np.histogram(values, bins=np.r_[-np.inf, edges, np.inf])[0] + 0.5
    return counts / counts.sum()


def drift(detector, recent):
    result = {}
    for name, (edges, expected) in detector.reference.items():
        actual = distribution(recent[name], edges)
        result[name] = float(((actual - expected) * np.log(actual / expected)).sum())
    return result
