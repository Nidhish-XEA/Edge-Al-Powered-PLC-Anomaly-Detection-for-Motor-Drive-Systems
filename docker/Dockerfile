# Dockerfile for Edge Anomaly Detection Emulation
FROM python:3.12-slim

# Install only pure numpy and psutil as required
RUN pip install --no-cache-dir numpy psutil pymodbus==3.7.4

WORKDIR /app
ENV PYTHONPATH=/app
ENV PYTHONUNBUFFERED=1

# Copy required modules maintaining src package layout
COPY src/__init__.py /app/src/
COPY src/data/__init__.py /app/src/data/
COPY src/data/preprocess.py /app/src/data/
COPY src/inference/edge_engine.py /app/src/inference/
COPY src/inference/context_signals.py /app/src/inference/
COPY results/models/anomaly_vib_v1.npz /app/results/models/
COPY results/models/anomaly_vib_v1.json /app/results/models/
COPY src/inference/__init__.py /app/src/inference/
COPY src/inference/bearing_roles.py /app/src/inference/
COPY docker/container_replay.py /app/docker/
COPY docker/edge_runner.py /app/docker/
RUN mkdir -p /app/docker/data /results/demo

# Default entrypoint runs the replay benchmark
CMD ["python", "docker/container_replay.py"]
