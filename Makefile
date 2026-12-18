# The deposit's targets. Every target runs from this directory with nothing outside it.
#   make check      paper/links.tex with the three tables what paper/tables.json gives, every working's record
#                   current by the hashes of its sources and displays, paper/numbers.tex what the records give,
#                   then each step's routes, the report it ends on: never runs a working
#   make workings   run every working, all at once, each its own process on one thread (about two minutes), writing
#                   its record in workings/out/ and its displays in paper/displays/, then paper/numbers.tex and
#                   paper/links.tex with the tables
#   make numbers    write paper/numbers.tex from the records
#   make tables     write paper/links.tex, hypotheses.tex, map.tex and checks.tex from paper/tables.json, the claims
#                   graph's export: the names, totals and table rows the paper prints
#   make generate   every generated file the records and the export give: paper/numbers.tex, links.tex and the tables
#   make paper      build the manuscript into paper/build/ (LATEXFLAGS passes options to pdflatex): pdflatex, then
#                   BibTeX in paper/build/, where REVTeX writes its notes file, with references.bib copied beside
#                   it, then pdflatex twice
#   make lean-deps  fetch Mathlib's compiled files into lean/.lake (once, on a fresh checkout)
#   make lean       build the Lean proofs
#   make blueprint  build the blueprint from blueprint/, its source: BLUEPRINT.pdf by LuaLaTeX through latexmk
#                   (LATEXFLAGS passes options to lualatex), then its web version by plasTeX into build/blueprint/web/;
#                   REF=<commit> names that commit in every link out for the release tag and leaves BLUEPRINT.pdf as
#                   it is. It needs the packages requirements-blueprint.txt pins, with their hashes
#   make paper-copy  the site's copy of the paper into build/copy/main.pdf: built as make paper builds it, with
#                   DATE=YYYY-MM-DD, the paper record's publication date, under the author line, the title set larger
#                   and the references under their heading
#   make site       build the website into build/site/ from site/records.json, the blueprint's web version and
#                   BLUEPRINT.pdf: REF=<commit> names that commit in every link out; DATE=YYYY-MM-DD, the paper record's
#                   publication date, adds the paper's page and its copy, built first; WEB_BUILT=1 takes the web
#                   version already in build/blueprint/web/
#   make site-check  check build/site/: links, each page's head, the records' fields, the sitemap and the dates;
#                   DEPOSITED=paper/build/main.pdf, the paper make paper builds, checks the dated site's copy against it
# The interpreter: PYTHON if given, else this directory's .venv, else python on the path.
VENV_PYTHON := $(firstword $(wildcard $(CURDIR)/.venv/bin/python $(CURDIR)/.venv/Scripts/python.exe))
PYTHON ?= $(or $(VENV_PYTHON),python)
LATEXFLAGS ?=
WORKINGS := $(filter-out adm records tables,$(basename $(notdir $(wildcard workings/*.py))))
THREADS := OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1

.PHONY: check workings numbers tables generate paper lean-deps lean blueprint paper-copy site site-check install

install:
	$(PYTHON) -m pip install -e ".[dev]"

check:
	$(PYTHON) -X utf8 workings/tables.py --check
	$(PYTHON) -X utf8 workings/records.py --check

# Each working's output goes to build/workings/<name>.log; its last line, or the whole log if it fails, is printed.
workings:
	@mkdir -p build/workings
	@pids=""; for w in $(WORKINGS); do \
	  $(THREADS) $(PYTHON) -X utf8 workings/$$w.py > build/workings/$$w.log 2>&1 & pids="$$pids $$w:$$!"; \
	done; status=0; for entry in $$pids; do \
	  w=$${entry%%:*}; if wait $${entry##*:}; then tail -n 1 build/workings/$$w.log; \
	  else cat build/workings/$$w.log; status=1; fi; \
	done; exit $$status
	$(PYTHON) -X utf8 workings/records.py
	$(PYTHON) -X utf8 workings/tables.py

numbers:
	$(PYTHON) -X utf8 workings/records.py

tables:
	$(PYTHON) -X utf8 workings/tables.py

generate: numbers tables

paper:
	mkdir -p paper/build
	cd paper && pdflatex $(LATEXFLAGS) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex
	cp paper/references.bib paper/build/references.bib
	cd paper/build && bibtex main
	cd paper && pdflatex $(LATEXFLAGS) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex && pdflatex $(LATEXFLAGS) -interaction=nonstopmode -halt-on-error -output-directory=build main.tex

lean-deps:
	cd lean && lake exe cache get

lean:
	cd lean && lake build

blueprint:
	LATEXFLAGS="$(LATEXFLAGS)" $(PYTHON) -X utf8 blueprint/build.py $(if $(REF),--ref $(REF),)

paper-copy:
	@test -n "$(DATE)" || (echo "usage: make paper-copy DATE=<the paper record's publication date, YYYY-MM-DD>"; exit 2)
	LATEXFLAGS="$(LATEXFLAGS)" $(PYTHON) -X utf8 site/build.py copy $(DATE)

site:
	$(if $(DATE),LATEXFLAGS="$(LATEXFLAGS)" $(PYTHON) -X utf8 site/build.py copy $(DATE),)
	$(PYTHON) -X utf8 site/build.py $(if $(REF),--ref $(REF),) $(if $(DATE),--date $(DATE),) $(if $(WEB_BUILT),--web-built,)

site-check:
	$(PYTHON) -X utf8 site/check.py $(if $(REF),--ref $(REF),) $(if $(DATE),--date $(DATE),) $(if $(DEPOSITED),--deposited $(DEPOSITED),)
