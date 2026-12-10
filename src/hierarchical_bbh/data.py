"""
Load data for likelihood.
"""

import h5py
import numpy as np
import jax.numpy as jnp
from hierarchical_bbh.config import POSTERIORS_DIR, DATA_DIR

PARAMS = ["mass_1_source", "mass_ratio", "redshift", "a_1", "a_2", "cos_tilt_1", "cos_tilt_2"]

def load_pe_data(filename=POSTERIORS_DIR /  "pe_samples.h5"):
    """
    Load posterior samples and log prior from our HDF5 file.
    Returns: {"samples": samples, "log_prior": log_prior, "mask": mask}
    """
    with h5py.File(filename, "r") as f:
        samples = {p: jnp.asarray(f[p][:]) for p in PARAMS}
        log_prior = jnp.asarray(f["log_prior"][:])
        mask = jnp.asarray(f["mask"][:])
    return {"samples": samples, "log_prior": log_prior, "mask": mask}

INJ_NAMES = {"mass_1_source": "mass1_source", "mass_ratio": "mass_ratio", "redshift": "redshift",
             "a_1": "a1", "a_2": "a2", "cos_tilt_1": "cos_theta1", "cos_tilt_2": "cos_theta2"}

def load_injection_data(filename=DATA_DIR / "injections_found.npz"):
    """
    Load injection samples and log p_draw from our npz file.
    Returns: {"samples": samples, "log_pdraw": log_pdraw, "log_weights": log_weights, 
    "n_inj": n_inj}
    """
    with np.load(filename) as f:
        samples = {p: jnp.asarray(f[INJ_NAMES[p]]) for p in PARAMS}
        log_pdraw = jnp.asarray(f["logpdraw"])
        log_weights = jnp.log(jnp.asarray(f["weights"]))
        n_inj = f["n_generated"].item()
    return {"samples": samples, "log_pdraw": log_pdraw, "log_weights": log_weights, "n_inj": n_inj}

pe, inj = load_pe_data(), load_injection_data()
print({k: v.shape for k, v in pe["samples"].items()}, int(pe["mask"].sum()))
print({k: v.shape for k, v in inj["samples"].items()}, inj["n_inj"], sorted(inj))