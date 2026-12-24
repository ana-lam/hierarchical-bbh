# Peaks and Pops: A Hierarchical Analysis of the GWTC-5 Binary Black Hole Population

This repo runs a Bayesian hierarchical inference pipeline for parameter distributions of the GWTC-5 binary black hole population. It reproduces the LVK GWTC-5 Default BBH model (broken power law + two Gaussian peaks), tests whether a third peak in the primary-mass distribution is supported, and compares the data to four COMPAS population-synthesis models (Boesky et al. 2024).

## Configuration
This Python project is configured with `uv` and detailed in `pyproject.toml` Run in the repo root:

```bash
uv sync
source .venv/bin/activate
```

Downloading the COMPAS runs requires a GW Landscape API token:

```bash
export GWLANDSCAPE_TOKEN=<your token>
```

## Data
All data are public:

| Data | Source |
|---|---|
| PE samples, GWTC-2.1 | Zenodo 6513631 |
| PE samples, GWTC-3 | Zenodo 8177023 |
| PE samples, GWTC-4.1 | Zenodo 20275769 |
| PE samples, GWTC-5.0 (parts 1 & 2) | Zenodo 20348005, 20348006 |
| Event list + LVK hyperposterior (popsummary) | Zenodo 20292639 |
| O1–O4 sensitivity injections | Zenodo 19500064, 16740117, 5546676, 5636816 |
| COMPAS runs (Boesky et al. 2024) | https://gwlandscape.org.au/ |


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

### 4. Figures and tables
- `notebooks/figure_factory.ipynb`: makes all figures and tables in the paper 

## References
- [LVK GWTC-5 population paper](https://arxiv.org/abs/2605.27226)
- [Boesky et al. 2024, COMPAS models](https://arxiv.org/abs/2405.01630)
- [Mandel, Farr & Gair 2019, hierarchical likelihood with selection effects](https://arxiv.org/abs/1809.02063)
