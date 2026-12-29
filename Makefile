PYTHON ?= python3
.PHONY: check test verify-infra verify-infra-v2 smoke doctor
check: verify-infra verify-infra-v2 test smoke

test:
	$(PYTHON) -B -m unittest discover -s tests -v

verify-infra:
	sha256sum -c docs/INFRA_CONGELADA.sha256

# V2 (docs/PROTOCOLO_V2.md): manifesto separado; não altera o da V1
verify-infra-v2:
	sha256sum -c docs/INFRA_V2.sha256

smoke:
	$(CXX) -std=c++17 -fsyntax-only core/sisr.cpp core/dec.cpp core/sisr_v2.cpp core/dec_v2.cpp

doctor:
	@for tool in $(PYTHON) $(CXX) bwrap prlimit taskset; do command -v $$tool || echo "Missing: $$tool"; done
	@for path in .venv/bin/python research/cases research/recovery.json research/classic_sweep.json data/xtw data/xtw_bks data/xltw_test data/xtw_bks_table.json; do test -e $$path || echo "Missing: $$path"; done
