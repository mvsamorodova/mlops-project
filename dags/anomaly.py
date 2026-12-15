import os
from datetime import datetime, timedelta, timezone

from airflow import DAG
from airflow.operators.bash import BashOperator

ROOT = os.getenv("PROJECT_ROOT", "/app")
PYTHON = os.getenv("MODEL_PYTHON", "/opt/model/bin/python")
DBT = os.getenv("DBT_BIN", "/opt/dbt/bin/dbt")


def workflow(name, schedule):
    return DAG(
        name,
        start_date=datetime(2025, 1, 1, tzinfo=timezone.utc),
        schedule=schedule,
        catchup=False,
        max_active_runs=1,
        default_args={"retries": 1, "retry_delay": timedelta(seconds=30)},
    )


def stage(step):
    return BashOperator(task_id=step, cwd=ROOT, bash_command=f"{PYTHON} -m anomaly.training {step}")


with workflow("data_quality", "*/5 * * * *") as data_quality:
    stage("check")

with workflow("retrain_model", "*/15 * * * *") as retrain_model:
    stage("prepare") >> stage("train") >> stage("publish")

with workflow("build_marts", "*/5 * * * *") as build_marts:
    BashOperator(
        task_id="dbt_build", cwd=f"{ROOT}/dbt", bash_command=f"{DBT} build --profiles-dir ."
    )
