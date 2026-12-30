# Encodex ZeroLattice — Developer & Deployment Shortcuts
PYTHON ?= python3
CUDA_ARCH ?= 120a
HOST ?= 0.0.0.0
PORT ?= 8000
KV_MODE ?= fp8
MAX_CTX ?= 131072

.PHONY: help install install-triton build pack verify-zlbin serve test repro doctor clean

help:
	@echo "ZeroLattice v1.0.0 targets:"
	@echo "  make install                                 Install zero-PyTorch gateway, CLI & dev tools"
	@echo "  make install-triton                          Install optional PyTorch/Triton & export extras"
	@echo "  make build [CUDA_ARCH=120a]                  Compile standalone C++20 sm_120a runtime"
	@echo "  make pack SHARDS=<dir> OUT=<file.zlbin>      Pack SafeTensors shards (+ optional MTP=<file>) into ZLBN v1"
	@echo "  make verify-zlbin ZLBIN=<file.zlbin>         Verify ZLBN header and FNV-1a64 checksum"
	@echo "  make serve ZLBIN=<file.zlbin> MODEL_DIR=<d>  Launch C++20 engine + FastAPI/Responses/MCP gateway"
	@echo "  make test                                    Run CPU unit tests, smoke test & verify_all.sh"
	@echo "  make repro                                   Regenerate figures and run full verification suite"
	@echo "  make doctor                                  Inspect C++20 binary, CUDA, and Python environment"

install:
	$(PYTHON) -m pip install -e ".[dev]"

install-triton:
	$(PYTHON) -m pip install -e ".[triton,dev]"

build:
	CMAKE_CUDA_ARCHITECTURES=$(CUDA_ARCH) bash reproduce/build_zerolattice.sh

pack:
	@test -n "$(SHARDS)" || (echo "Usage: make pack SHARDS=/path/to/hf_shards OUT=/tmp/model.zlbin [MTP=/path/to/mtp_1bit.safetensors]" >&2; exit 2)
	@test -n "$(OUT)" || (echo "Usage: make pack SHARDS=/path/to/hf_shards OUT=/tmp/model.zlbin [MTP=/path/to/mtp_1bit.safetensors]" >&2; exit 2)
	$(PYTHON) scripts/pack_zlbin.py --safetensors-dir "$(SHARDS)" --out "$(OUT)" $(if $(MTP),--mtp "$(MTP)",) $(if $(SHORTLIST),--shortlist "$(SHORTLIST)",)

verify-zlbin:
	@test -n "$(ZLBIN)" || (echo "Usage: make verify-zlbin ZLBIN=/path/to/model.zlbin" >&2; exit 2)
	$(PYTHON) scripts/pack_zlbin.py --verify "$(ZLBIN)"

serve:
	@test -n "$(ZLBIN)" || (echo "Usage: make serve ZLBIN=/path/to/model.zlbin MODEL_DIR=/path/to/tokenizer_dir [API_KEY=...]" >&2; exit 2)
	zerolattice serve --backend cpp --zlbin "$(ZLBIN)" $(if $(MODEL_DIR),--model "$(MODEL_DIR)",) --host "$(HOST)" --port "$(PORT)" --kv-mode "$(KV_MODE)" --max-ctx "$(MAX_CTX)" $(if $(API_KEY),--api-key "$(API_KEY)",)

test:
	pytest -q
	zerolattice smoke-test --cpu-only
	bash reproduce/verify_all.sh

repro:
	bash reproduce/reproduce_all.sh

doctor:
	zerolattice doctor

clean:
	@echo "Use /usr/bin/trash or remove build artifacts manually if desired (keeping repo safe)."
