# Build the kinn manual

From the repository root, install the documentation dependencies and build the HTML locally.

```sh
python -m pip install -r docs/requirements-manual.txt
python -m sphinx -n -W -b html docs/manual build/manual
```

The public site serves the built HTML from `docs/1.0/` on the `gh-pages` branch. Its root links to the current manual. The interactive frames load the hosted playground from `www.gabrielgusmao.com`; use the published Pages origin when checking browser downloads across the two sites.
