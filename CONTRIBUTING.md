# Contributing

Contributions to **Rheology Constitutive Laws by Computing** should start from a concrete physical or constitutive question in stress, deformation or constitutive modelling, declare all assumptions and SI conventions explicitly (matching [docs/notation.md](docs/notation.md)), and verify every model against an independent analytical, numerical, or stochastic reference.

## Architecture rules

1. **Pure-NumPy core:** The physics modules in `rheoconst/` must depend on **NumPy and the Python standard library alone**. Independent numerical solvers belong in `rheoconst/reference.py` (with lazy SciPy imports where needed) and figure styling belongs in `rheoconst/plotting.py` (Matplotlib); both are imported lazily from `rheoconst/__init__.py`.
2. **Figures and animations:** Draw notebook figures through `rheoconst.plotting` (`use_style`, `figure`, `panel_label`, `slope_triangle`, `palette`, `COLORS`, `JOSEY_CMAP`), which implements the 14-stop colormap adapted from Josey et al. (*Nature* 636, 635–639, 2024) at 180 DPI.
3. **Synthetic data and math hygiene:** Keep synthetic datasets and random seeds (`np.random.default_rng(...)`) explicit in code and captions. Use `\mathrm{...}` instead of `\operatorname{...}` or legacy `\rm`, and `^{\ast}` instead of bare `^*` so GitHub Markdown and Jupyter Book 2 (MyST) render every equation identically.
4. **Notebook execution hygiene:** Store every notebook in `notebooks/` and `solutions/` freshly executed with globally unique cell IDs, zero stderr/error outputs, stripped `cell.metadata.execution` timing blocks, and no leaked `language_info.version`.

## Local development setup

```bash
pip install -e ".[dev,book]"
```

## Required verification suite

Run the full quality gate before opening a pull request:

```bash
ruff check .
pytest -W error -q
python scripts/make_gallery.py
python scripts/make_animations.py
BASE_URL=/rheology-constitutive-laws jupyter-book build --html
```
