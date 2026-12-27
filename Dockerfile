# MLSys / NeurIPS Artifact-Functional Reproducible Container for Encodex ZeroLattice
# Builds cleanly on Linux x86_64 with NVIDIA Blackwell (sm_120 / sm_121) GPUs.
FROM nvidia/cuda:13.0.0-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRITON_CACHE_DIR=/tmp/zerolattice_triton_cache \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv git curl && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/zerolattice
COPY pyproject.toml README.md LICENSE COMMERCIAL_LICENSE.md PAPER_LICENSE CITATION.cff ./
COPY zerolattice/ ./zerolattice/
COPY recipes/ ./recipes/
COPY reproduce/ ./reproduce/
COPY tests/ ./tests/

RUN python3 -m pip install --no-cache-dir --break-system-packages -e ".[serve,dev]"

# Verify CPU-only unit tests at image build time (no GPU required to build!)
RUN zerolattice smoke-test --cpu-only

EXPOSE 8000
ENTRYPOINT ["zerolattice"]
CMD ["doctor"]
