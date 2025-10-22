# Makefile for Chita-32 NeuroISP Paper
# Compiles LaTeX to PDF with all figures and references

.PHONY: all clean view

PAPER = chita32_neuroisp_full
PDFLATEX = pdflatex
BIBTEX = bibtex

all: $(PAPER).pdf

$(PAPER).pdf: $(PAPER).tex
	@echo "Compiling LaTeX (pass 1/3)..."
	$(PDFLATEX) -interaction=nonstopmode $(PAPER).tex
	@echo "Running BibTeX..."
	-$(BIBTEX) $(PAPER)
	@echo "Compiling LaTeX (pass 2/3)..."
	$(PDFLATEX) -interaction=nonstopmode $(PAPER).tex
	@echo "Compiling LaTeX (pass 3/3)..."
	$(PDFLATEX) -interaction=nonstopmode $(PAPER).tex
	@echo ""
	@echo "======================================"
	@echo "PDF successfully generated:"
	@echo "  $(PAPER).pdf"
	@echo "======================================"

clean:
	rm -f *.aux *.log *.out *.toc *.bbl *.blg *.synctex.gz
	rm -f $(PAPER).pdf

view: $(PAPER).pdf
	@if [ "$(shell uname)" = "Darwin" ]; then \
		open $(PAPER).pdf; \
	elif [ "$(shell uname)" = "Linux" ]; then \
		xdg-open $(PAPER).pdf; \
	else \
		echo "Please open $(PAPER).pdf manually"; \
	fi

# Quick compile (single pass, no bibtex)
quick:
	$(PDFLATEX) -interaction=nonstopmode $(PAPER).tex

# Check for LaTeX errors
check:
	@echo "Checking LaTeX syntax..."
	$(PDFLATEX) -interaction=nonstopmode -halt-on-error $(PAPER).tex > /dev/null 2>&1 && \
		echo "✓ No errors found" || \
		echo "✗ Errors detected, check log file"
