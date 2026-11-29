.PHONY: all portable references test clean
all:
	python3 tools/build.py
portable:
	python3 tools/build.py --portable
references:
	python3 tools/build_references.py
test: all
	python3 tests/test_api.py
clean:
	rm -rf build
