PY   := .venv/bin/python
CXX  ?= clang++
SRC  := cpp/capi.cpp
HDR  := $(wildcard cpp/*.hpp)
LIB  := build/libdeltahedge.so
# Apple and Arm compilers spell "use this CPU" differently from x86 ones.
ARCH := $(if $(filter arm64 aarch64,$(shell uname -m)),-mcpu=native,-march=native)
FLAGS := -std=c++20 -O3 -fno-math-errno -fno-trapping-math -ffp-contract=fast -Wall -Wextra

.PHONY: all setup test wasm research stress data lab clean
all: $(LIB)

setup:
	uv venv --python 3.12 .venv
	uv pip install --python $(PY) -r requirements.txt

$(LIB): $(SRC) $(HDR)
	@mkdir -p build
	$(CXX) $(FLAGS) $(ARCH) -shared -fPIC -fvisibility=hidden -pthread $(SRC) -o $@

# The page loads the engine as a base64 script so it also opens from disk.
wasm: web/engine.wasm.js
web/engine.wasm.js: $(SRC) $(HDR)
	@mkdir -p build
	$(PY) -m ziglang c++ -target wasm32-wasi -mexec-model=reactor -msimd128 $(FLAGS) \
	  -fno-exceptions -fno-rtti -Wl,--strip-all $(SRC) -o build/engine.wasm
	$(PY) -c "import base64; b = base64.b64encode(open('build/engine.wasm', 'rb').read()).decode(); open('$@', 'w').write(f'const WASM_BASE64 = \"{b}\";\n')"

test: $(LIB)
	$(PY) -m pytest -q tests

research: $(LIB)
	PYTHONPATH=python $(PY) python/research/run_all.py

stress: $(LIB)
	PYTHONPATH=python:tests $(PY) python/research/stress.py

# S&P's index levels are copyrighted, so they are downloaded rather than committed. FRED serves only
# the last ten years of them, so files already here are kept: a new download would have less of 2017.
data:
	@mkdir -p data
	for id in SP500 DGS3MO; do [ -s data/$$id.csv ] || { curl -sSf --http1.1 -o data/$$id.part \
	  "https://fred.stlouisfed.org/graph/fredgraph.csv?id=$$id&cosd=2016-12-01&coed=2020-12-31" \
	  && mv data/$$id.part data/$$id.csv; } || exit 1; done

lab: wasm
	$(PY) -m http.server 8765 --directory web

clean:
	rm -rf build
