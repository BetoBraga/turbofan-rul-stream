FROM python:3.12-slim
# One OpenMP thread per process: see _single_threaded_inference in cli.py.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 RULSTREAM_DATA=/data MPLCONFIGDIR=/tmp/mpl \
    OMP_NUM_THREADS=1
WORKDIR /app
COPY pyproject.toml README.md ./
COPY src ./src
# The streaming image ships the tree and survival models only; the PyTorch model is trained
# and benchmarked offline (pip install ".[deep]"), which keeps this image around 400 MB.
RUN pip install --no-cache-dir ".[kafka]" \
    && useradd --create-home app && mkdir -p /data /artifacts && chown app /data /artifacts
USER app
VOLUME ["/data", "/artifacts"]
EXPOSE 9108
ENTRYPOINT ["rulstream"]
CMD ["--help"]
