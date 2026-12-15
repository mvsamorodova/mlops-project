FROM python:3.11-slim-bookworm AS deps
RUN python -m venv /opt/model
COPY requirements.txt /tmp/
RUN /opt/model/bin/pip install --no-cache-dir -r /tmp/requirements.txt

FROM deps AS backend
WORKDIR /app
ENV PATH="/opt/model/bin:$PATH" PYTHONUNBUFFERED=1
COPY anomaly anomaly
COPY examples examples
COPY scripts scripts

FROM python:3.11-slim-bookworm AS dbt
RUN python -m venv /opt/dbt
COPY dbt/requirements.txt /tmp/
RUN /opt/dbt/bin/pip install --no-cache-dir -r /tmp/requirements.txt

FROM apache/airflow:2.10.5-python3.11 AS airflow
COPY --from=deps /opt/model /opt/model
COPY --from=dbt /opt/dbt /opt/dbt
COPY --chown=airflow:root anomaly /app/anomaly
COPY --chown=airflow:root examples /app/examples
COPY --chown=airflow:root dbt /app/dbt
COPY --chown=airflow:root dags /opt/airflow/dags
USER airflow
RUN mkdir -p /opt/airflow/work
