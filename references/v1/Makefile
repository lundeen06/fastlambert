CXX ?= c++
CPPFLAGS := -Iinclude
CXXFLAGS ?= -O3 -march=native -std=c++17 -Wall -Wextra -Wpedantic
# Do not use -ffast-math: finite-input checks and residual guards require IEEE semantics.
ifeq ($(shell uname -s),Darwin)
SHARED_EXT := dylib
SHARED_FLAGS := -dynamiclib
RPATH := @loader_path
else
SHARED_EXT := so
SHARED_FLAGS := -shared
RPATH := $$ORIGIN
endif
LIBRARY := build/libfastlambert.$(SHARED_EXT)
HEADERS := $(wildcard include/fastlambert/*.hpp) include/fastlambert/c_api.h
.PHONY: all test validate clean
all: $(LIBRARY) build/test_native
build:
	mkdir -p build
$(LIBRARY): src/c_api.cpp $(HEADERS) | build
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fPIC $(SHARED_FLAGS) $< -o $@
build/test_native: tests/test_native.cpp $(LIBRARY) $(HEADERS)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -Lbuild -lfastlambert -Wl,-rpath,'$(RPATH)' -o $@
test: build/test_native
	./build/test_native
validate: $(LIBRARY)
	python3 tests/validate.py --lib $(LIBRARY) --json results/validation.json
clean:
	rm -rf build
