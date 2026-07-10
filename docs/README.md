# Theory-Init project page (`docs/`)

This folder is the source for the project page at
<https://randomanass.github.io/theory-init/>.

It is a single-page static site built with vanilla HTML, Bulma 0.9.4 (CDN),
and MathJax 3. There is no build step.

## Layout

```
docs/
  index.html             # the whole page
  README.md              # this file
  static/
    css/style.css        # project-specific overrides on top of Bulma
    js/index.js          # 4x4 dataset/architecture gallery, BibTeX copy, mobile nav
    figures/             # all PNGs (220 dpi conversions of paper PDFs)
    pdfs/                # the workshop poster PDF (the paper lives on OpenReview only)
```

## Preview locally

```bash
cd docs/
python -m http.server 8000
# then open http://localhost:8000/ in a browser
```

Any static file server works (`npx serve`, `caddy file-server`, etc.).

## How GitHub Pages serves this

In the GitHub repo settings -> Pages, set:

- **Source:** Deploy from a branch
- **Branch:** `main`
- **Folder:** `/docs`

GitHub Pages will then serve `docs/index.html` as the site root at
`https://randomanass.github.io/theory-init/`. Pushing changes to
`main` updates the site automatically.

## Updating content

- **Figures:** drop a new PNG into `static/figures/` and update the
  reference inside `index.html` or in the `GALLERY` map in
  `static/js/index.js`.
- **Poster PDF:** replace `static/pdfs/seoul_2026_icml_poster.pdf` (keep the
  same name) to swap the poster without touching `index.html`. The paper is
  linked to OpenReview, not shipped in the repo.
- **Text:** edit `index.html` directly. All sections are clearly
  delimited by HTML comments.
- **Tables:** the two big tables (LMC and the UCI init comparison) are
  static HTML; update the numbers in place if a re-run changes them.

## Citing

The BibTeX block embedded in the page mirrors the one in `../README.md`
and `../CITATION.cff` — keep them in sync if the venue / URL changes.
