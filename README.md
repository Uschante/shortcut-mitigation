# Shortcut mitigation

This repository contains the experiments conducted for the bachelor's thesis

## Project Organization

```
├── LICENSE            <- Open-source license if one is chosen
├── README.md          <- The top-level README for developers using this project.
├── data
│   ├── external       <- Data from third party sources.
│   ├── interim        <- Intermediate data that has been transformed.
│   ├── processed      <- The final, canonical data sets for modeling.
│   └── raw            <- The original, immutable data dump.
│
│
├── models             <- Trained and serialized models, model predictions, or model summaries
│
├── notebooks          <- Jupyter notebooks. Naming convention is a number (for ordering), a short `-` delimited description, e.g.
│                         `1.0-jqp-initial-data-exploration`.
│
├── pyproject.toml     <- Project configuration file with package metadata for 
│                         shortcut_mitigation and configuration for tools like black
│
│
├── scripts
├── src   <- Source code for use in this project.
│    │
│    └──  shortcut_mitigation
│         └──  __init__.py             <- Makes shortcut_mitigation a Python module
│
└── tests
```

---

## Setup

Create and activate a virtual environment, then install the project:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

Run tests
```
pytest
```

---

## Data workflow

1. Place original input files in `data/raw/`
2. Run preprocessing:

   ```bash
   python scripts/make_dataset.py
   ```
3. Run baseline models:

   ```bash
   python scripts/run_baselines.py
   ```

---

## Notebooks

To use notebooks in VS Code:

```bash
source .venv/bin/activate
pip install ipykernel
python -m ipykernel install --user --name ci-env --display-name "Python (shortcut-mitigation-env)"
```

Then select `Python (shortcut-mitigation-env)` as the notebook kernel.

Because notebooks run from the `notebooks/` directory, use paths such as:

```python
DATA_PATH = "../data/processed/cleaned.csv"
```

---

## Project conventions

* `data/raw/` is immutable
* preprocessing logic belongs in `src/shortcut_mitigation/preprocess.py`
* model-specific preprocessing stays in the sklearn pipeline
* notebooks are for exploration; reusable logic belongs in `src/shortcut_mitigation`

---

