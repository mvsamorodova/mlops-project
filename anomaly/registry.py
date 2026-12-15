import logging
import os
import tempfile
import threading
from pathlib import Path

import joblib
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException

from anomaly.contracts import Event

NAME = "anomaly_detector"
ALIAS = "champion"
PROBE = Event.model_validate_json((Path(__file__).parents[1] / "examples/event.json").read_text())
log = logging.getLogger(__name__)


def active():
    try:
        return MlflowClient().get_model_version_by_alias(NAME, ALIAS)
    except MlflowException as error:
        if error.error_code == "RESOURCE_DOES_NOT_EXIST" or (
            error.error_code == "INVALID_PARAMETER_VALUE"
            and "alias champion not found" in str(error)
        ):
            return None
        raise


def load(version):
    with tempfile.TemporaryDirectory() as folder:
        path = MlflowClient().download_artifacts(version.run_id, "detector.joblib", folder)
        model = joblib.load(path)
        model.predict(PROBE, str(version.version))
        return model


def promote(number):
    client = MlflowClient()
    version = client.get_model_version(NAME, str(number))
    load(version)
    client.set_registered_model_alias(NAME, ALIAS, str(number))
    log.info("model_published version=%s", number)


class LiveModel:
    def __init__(self):
        self.current = None
        self.stop = threading.Event()

    def refresh(self):
        version = active()
        if version is None:
            raise RuntimeError("Missing champion")
        number = str(version.version)
        if self.current is None or number != self.current[1]:
            self.current = (load(version), number)
            log.info("model_loaded version=%s", number)
            return True
        return False

    def start(self, on_load):
        def watch():
            while not self.stop.wait(int(os.getenv("MODEL_POLL_SECONDS", "10"))):
                try:
                    if self.refresh():
                        on_load(self.current[1])
                except Exception:
                    log.exception("model_refresh_failed")

        self.refresh()
        on_load(self.current[1])
        threading.Thread(target=watch, daemon=True).start()

    def predict(self, event):
        detector, number = self.current
        return detector.predict(event, number)
