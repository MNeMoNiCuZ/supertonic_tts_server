# Dockerfile for Supertonic TTS Service
FROM python:3.10-slim

# Set working directory
WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first for better caching
ARG SUPERTONIC_USE_GPU=0
COPY requirements-server.txt requirements-server-cuda.txt ./
RUN set -e; \
    pip install --no-cache-dir -r requirements-server.txt; \
    if [ "$SUPERTONIC_USE_GPU" = "1" ]; then \
        pip uninstall -y onnxruntime; \
        pip install --no-cache-dir --only-binary=:all: -r requirements-server-cuda.txt; \
        python -c "from pathlib import Path; import site; print(*sorted((Path(site.getsitepackages()[0]) / 'nvidia').glob('*/lib')), sep=chr(10))" > /etc/ld.so.conf.d/nvidia-python.conf; \
        ldconfig; \
        pip check; \
    fi

# Copy application files
COPY py/helper.py ./py/
COPY server.py .

# Copy assets (models and voice styles)
COPY assets ./assets

# Create results directory
RUN mkdir -p /app/results

# Create non-root user
RUN useradd -m -u 1000 ttsuser && \
    chown -R ttsuser:ttsuser /app && \
    install -d -o ttsuser -g ttsuser /home/ttsuser/.nv /home/ttsuser/.nv/ComputeCache
USER ttsuser
ENV SUPERTONIC_USE_GPU=${SUPERTONIC_USE_GPU}

# Expose port
EXPOSE 8765

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=40s --retries=3 \
    CMD ["python", "-c", "import json, sys; from urllib.request import urlopen; sys.exit(json.load(urlopen('http://127.0.0.1:8765/health', timeout=5)).get('model_loaded') is not True)"]

# Run the server
CMD ["uvicorn", "server:app", "--host", "0.0.0.0", "--port", "8765"]
