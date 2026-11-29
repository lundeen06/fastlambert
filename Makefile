.PHONY: all portable references test plots package clean
all:
	python3 tools/build.py
portable:
	python3 tools/build.py --portable
references:
	python3 tools/build_references.py
test: all
	python3 tests/test_api.py
plots:
	python3 tools/plot_results.py
package:
	python3 -m build
clean:
	rm -rf build dist python/*.egg-info
