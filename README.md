# Peaks and Pops: A Hierarchical Analysis of the GWTC-5 Binary Black Hole Population

This repo runs a Bayesian hierarchical inference pipeline for parameter distributions of the GWTC-5 binary black hole population. We reproduce the 

## Configuration
This Python project is configured with `uv` and detailed in `pyproject.toml` Run in the repo root:

```bash
uv sync
source .venv/bin/activate
```

## Data Preparation

- `scripts/download_pe_files.py`/`scripts/process_pe_files.py`: download the 259 BBH events' parameter estimation samples and recompute each sample's parameter estimation prior
- `scripts/prepare_injections.py`: save the 1.6 million found injections and their draw probabilities
- `scripts/download_boesky.py` and `compas_weights.py`: download COMPAS runs from https://gwlandscape.org.au/ and weight binaries by star formation and metallicity for mergers at z=0.2

## Model and likelihood
- `src/hierarchical_bbh/population.py`: the GWTC-5 Default BBH model in JAX (with an optional third peak, Appendix B.4 from population paper)
- `src/hierarchical_bbh/pop_likelihood.py`: the hierarchical log-likelihood, with selection term $\xi$ and Monte Carlo variance
- `src/hierarchical_bbh/compas_model.py`: COMPAS KDE smoothing on $\ln m_1$ and $q$ grid and a catch-all power-law mixture for higher masses

## Inference
- `src/hierarchical_bbh/validate_likelihood.py`: validate my log-likelihood with LVK's
- `run_nuts.py`: NUTS for the default, mid-peak, and high-peak mass models
- `fit_compas_models`: evidence for each COMPAS model over a grid of $\epsilon$, $\alpha_f$

