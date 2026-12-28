# Build the manuscript with pdflatex and BibTeX.
#
#   make           manuscript.pdf
#   make words     approximate word count of the main text (detex)
#   make clean     remove build products

TEX := manuscript

$(TEX).pdf: $(TEX).tex refs.bib sysbio.cls sysbio.bst $(wildcard figures/*)
	pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape $(TEX).tex >/dev/null
	bibtex $(TEX) >/dev/null || true
	pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape $(TEX).tex >/dev/null
	pdflatex -interaction=nonstopmode -halt-on-error -no-shell-escape $(TEX).tex >/dev/null
	@grep -E "^LaTeX Warning: (Citation|Reference)" $(TEX).log | sort -u || true

words:
	@sed -n '/\\maketitle/,/\\section{Funding}/p' $(TEX).tex | detex | wc -w

clean:
	rm -f $(TEX).aux $(TEX).bbl $(TEX).blg $(TEX).log $(TEX).out $(TEX).pdf

.PHONY: words clean
