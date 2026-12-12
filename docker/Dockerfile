# The operator console (/) and the presenter view (/present) in a container. Build and run with compose.yaml at
# the repo root: see docker/README.md.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /app

COPY docker/requirements-ui.txt /tmp/requirements-ui.txt
RUN pip install --no-cache-dir -r /tmp/requirements-ui.txt

COPY forgis/ forgis/
COPY scripts/ scripts/
# Defaults baked in; compose.yaml mounts the live config/ over them (touch_off.py's floor.json, gripper.json, poses).
COPY config/ config/

RUN useradd --create-home --uid 1000 forgis && mkdir -p data && chown forgis data
USER forgis

EXPOSE 8080
# Ctrl-C is what makes operator_ui.py trigger its E-STOP on the way out; Docker's default SIGTERM would skip it.
STOPSIGNAL SIGINT
HEALTHCHECK --interval=15s --timeout=3s --start-period=10s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/state', timeout=2)"

ENTRYPOINT ["python", "scripts/operator_ui.py", "--host", "0.0.0.0", "--port", "8080"]
CMD ["--dry-run"]
