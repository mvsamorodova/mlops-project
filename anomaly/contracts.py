from datetime import timezone
from typing import Annotated, Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StrictBool, field_validator

Id = Annotated[str, Field(pattern=r"^[a-zA-Z0-9._:-]{1,100}$")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class Metrics(Contract):
    count: int = Field(strict=True, ge=0, le=2_147_483_647)
    rate: float = Field(strict=True, ge=0, le=1)
    p95_ms: float = Field(strict=True, ge=0)


class Event(Contract):
    schema_version: Literal[1]
    event_id: Id
    run_id: Id
    entity_id: Id
    event_time: AwareDatetime
    metrics: Metrics

    @field_validator("event_time")
    @classmethod
    def utc(cls, value):
        return value.astimezone(timezone.utc)


class Prediction(Contract):
    event_id: Id
    run_id: Id
    anomaly_score: float
    threshold: float
    is_anomaly: StrictBool
    model_version: str


class Scored(Contract):
    event: Event
    prediction: Prediction

    @field_validator("prediction")
    @classmethod
    def consistent(cls, prediction, info):
        event = info.data.get("event")
        if event and (event.event_id, event.run_id) != (prediction.event_id, prediction.run_id):
            raise ValueError("Mismatched event identity")
        if prediction.is_anomaly != (prediction.anomaly_score >= prediction.threshold):
            raise ValueError("Inconsistent anomaly flag")
        return prediction


class Label(Contract):
    event_id: Id
    is_anomaly: StrictBool
