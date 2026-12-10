# Build file for the MPI solver used by the Next.js app (and by the python tools)
#   make          build bin/advdiff   (needs an MPI C++ compiler: mpicxx)
#   make native   same, tuned for this CPU (-march=native)
#   make test     quick correctness check (python3 tools/validate.py --quick)
#   make clean
MPICXX   ?= mpicxx
# -ffp-contract=off keeps floating-point results identical for every process layout
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -ffp-contract=off

all: bin/advdiff

bin/advdiff: solver/advdiff.cpp
	@mkdir -p bin
	$(MPICXX) $(CXXFLAGS) $< -o $@

native: CXXFLAGS += -march=native
native: clean all

test: bin/advdiff
	python3 tools/validate.py --quick

clean:
	rm -rf bin

.PHONY: all native test clean
