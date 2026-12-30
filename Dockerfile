# Reproducible Container for Encodex ZeroLattice v1.0.0 (zero-PyTorch C++20 sm_120a + FastAPI/MCP gateway)
# Build CPU-verified image anywhere:        docker build -t zerolattice:v1.0.0 .
# Also compile C++20 sm_120a binary in-box: docker build --build-arg BUILD_CPP=1 -t zerolattice:v1.0.0 .
ARG CUDA_IMAGE=nvidia/cuda:13.0.0-devel-ubuntu24.04
FROM ${CUDA_IMAGE}

ARG BUILD_CPP=0
ARG CUDA_ARCH=120a

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TRITON_CACHE_DIR=/tmp/zerolattice_triton_cache \
    LAB_ROOT=/opt/zerolattice

RUN apt-get update && apt-get install -y --no-install-recommends \
      python3 python3-pip python3-venv git curl \
      build-essential cmake ninja-build pkg-config liburing-dev && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /opt/zerolattice
COPY pyproject.toml Makefile README.md LICENSE COMMERCIAL_LICENSE.md PAPER_LICENSE CITATION.cff llms.txt benchmarks.json RELEASE_MANIFEST.json ./
COPY zerolattice_cpp/ ./zerolattice_cpp/
COPY engine_v3/ ./engine_v3/
COPY zerolattice/ ./zerolattice/
COPY scripts/ ./scripts/
COPY recipes/ ./recipes/
COPY reproduce/ ./reproduce/
COPY tests/ ./tests/

RUN python3 -m pip install --no-cache-dir --break-system-packages -e ".[dev]"

# Optional compile of the standalone zero-PyTorch C++20 sm_120a server
RUN if [ "${BUILD_CPP}" = "1" ]; then \
      CMAKE_CUDA_ARCHITECTURES="${CUDA_ARCH}" bash reproduce/build_zerolattice.sh; \
    fi

# Verify zero-PyTorch CPU unit tests & codebook/SafeTensors parity at build time
RUN zerolattice smoke-test --cpu-only && pytest -q

EXPOSE 8000
ENTRYPOINT ["zerolattice"]
CMD ["doctor"]
