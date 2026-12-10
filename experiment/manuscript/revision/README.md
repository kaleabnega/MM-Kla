# Manuscript workspace

This directory contains the article source (`manuscript.tex`), bibliography
(`references.bib`), figures, and response-letter drafts. The figures and
result tables generated from saved model predictions are produced by
`../analysis/generate_results.py`. Figure 1 references
`figures_generated/mm-kla-architecture.png`; that image is not present in
this checkout, so a clean local TeX build requires supplying it.

The present TeX source describes the earlier two-predictor MM-Kla framework;
it is **not yet synchronized** with the selected SiteContext-Kla architecture
and its five-seed benchmark results. Use the repository's root README,
checkpoint catalog, and evaluation scripts for the current model. The
manuscript must be checked against those primary artifacts before submission.

Build from this directory with the available `natbib`/`unsrtnat` setup:

```bash
pdflatex manuscript.tex
bibtex manuscript
pdflatex manuscript.tex
pdflatex manuscript.tex
```

`manuscript.pdf` and the response-letter PDFs are generated documents; edits
belong in their source files. Journal-specific formatting and required
disclosures remain the authors' responsibility.
