"""
Validate our likelihood pipeline for default BBH model
evaluate our ln L at LVK's hyperposterior samples
and compare with LVK's own log_likelihood column
"""
import numpy as np
import pandas as pd
import jax
from hierarchical_bbh.config import DATA_DIR
from hierarchical_bbh.data import load_pe_data, load_injection_data
from hierarchical_bbh.pop_likelihood import hierarchical_log_likelihood
from hierarchical_bbh.population import log_p_pop

pe, inj = load_pe_data(), load_injection_data()
hyperparams = pd.read_csv(DATA_DIR / "lvk/default_bbh_hyperposterior.csv")

# compile once; every later call is fast
ln_l = jax.jit(lambda p: hierarchical_log_likelihood(p, log_p_pop, pe, inj))

rows = np.random.default_rng(0).choice(len(hyperparams), 50, replace=False)
mine, theirs, variance = [], [], []
for s in rows:
    p = {k: float(v) for k, v in hyperparams.iloc[s].items()}
    out = ln_l(p)
    mine.append(float(out["log_likelihood"]))
    variance.append(float(out["variance"]))
    theirs.append(p["log_likelihood"])

diff = np.array(mine) - np.array(theirs)
print(f"offset: mean {diff.mean():.3f}, std {diff.std():.3f}, range [{diff.min():.3f}, {diff.max():.3f}]")
print(f"MC variance of ln L: max {max(variance):.3f}")
lvk_var = hyperparams["variance"].values[rows]
print("expected scatter from MC noise:", np.sqrt(np.mean(np.array(variance) + lvk_var)))
np.savez(DATA_DIR / "validation.npz", rows=rows, mine=mine, theirs=theirs, variance=variance)