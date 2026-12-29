PYTHON ?= python3
.PHONY: check test verify-infra smoke doctor
check: verify-infra test smoke

test:
	$(PYTHON) -B -m unittest discover -s tests -v

verify-infra:
	sha256sum -c docs/INFRA_CONGELADA.sha256

smoke:
	$(CXX) -std=c++17 -fsyntax-only core/sisr.cpp core/dec.cpp

doctor:
	@for tool in $(PYTHON) $(CXX) bwrap prlimit taskset; do command -v $$tool || echo "Missing: $$tool"; done
	@for path in .venv/bin/python research/cases research/recovery.json research/classic_sweep.json data/xtw data/xtw_bks data/xltw_test data/xtw_bks_table.json; do test -e $$path || echo "Missing: $$path"; done
