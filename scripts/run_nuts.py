"""
Sample the GWTC-5 Default BBH hyperposterior with NumPyro NUTS, a gradient based MCMC sampler

uv run scripts/run_nuts.py --warmup 20 --samples 20 # quick timing test
uv run scripts/run_nuts.py --warmup 300 --samples 500 # real run

Returns all hyperparameter samples, ln L, its Monte Carlo variance and ln xi (for the rate) per sample.
"""
import argparse
import time

import jax
import jax.numpy as jnp
import numpy as np
import numpyro
import numpyro.distributions as dist
import pandas as pd
from numpyro.infer import MCMC, NUTS, init_to_value

from hierarchical_bbh.config import DATA_DIR
from hierarchical_bbh.data import load_pe_data, load_injection_data
from hierarchical_bbh.pop_likelihood import hierarchical_log_likelihood
from hierarchical_bbh.population import log_p_pop

# uniform priors, GWTC-5 Tables 5-6 made 0 for widths 0.01 to avoid numerical issues with NUTS
PRIORS = {
    "alpha_1": (-4.0, 12.0), "alpha_2": (-4.0, 12.0), "break_mass": (20.0, 50.0),
    "mpp_1": (5.0, 20.0), "sigpp_1": (0.01, 10.0), "mpp_2": (25.0, 60.0), "sigpp_2": (0.01, 10.0),
    "mlow_1": (3.0, 10.0), "delta_m_1": (0.0, 10.0),
    "beta": (-2.0, 7.0), "delta_m_2": (0.0, 10.0),
    "lamb": (-10.0, 10.0),
    "mu_chi": (0.0, 1.0), "sigma_chi": (0.005, 1.0),
    "xi_spin": (0.0, 1.0), "mu_spin": (-1.0, 1.0), "sigma_spin": (0.01, 4.0),
}
MAX_VARIANCE = 1.0

# posterior model for NUTS
def make_model(pe, inj):
    def model():
        # sample all hyperparameters from priors
        p = {k: numpyro.sample(k, dist.Uniform(lo, hi)) for k, (lo, hi) in PRIORS.items()}

        # sample mixture weights from a Dirichlet distribution
        lam = numpyro.sample("lam", dist.Dirichlet(jnp.ones(3)))
        p["lam_0"], p["lam_1"] = lam[0], lam[1]

        # sample mlow_2 from a uniform distribution between 3 and mlow_1
        u = numpyro.sample("u_mlow_2", dist.Uniform(0.0, 1.0))
        # record mlow_2
        p["mlow_2"] = numpyro.deterministic("mlow_2", 3.0 + u * (p["mlow_1"] - 3.0))

        # compute the hierarchical log likelihood and its variance
        out = hierarchical_log_likelihood(p, log_p_pop, pe, inj)

        # record the log likelihood, variance, and log xi as deterministic variables
        numpyro.deterministic("log_likelihood", out["log_likelihood"])
        numpyro.deterministic("variance", out["variance"])
        numpyro.deterministic("log_xi", out["log_xi"])

        # penalize the log likelihood if the variance exceeds MAX_VARIANCE with softplus function
        penalty = jax.nn.softplus((out["variance"] - MAX_VARIANCE) / 0.05)

        # record the penalized log likelihood as a factor in the model, using -inf for non-finite variance
        ll = jnp.where(jnp.isfinite(out["variance"]), out["log_likelihood"] - penalty, -jnp.inf)
        # record the penalized log likelihood as a factor in the posterior model
        numpyro.factor("ln_L", ll)
    return model


def init_values():
    # start our NUTS sampler at the LVK hyperposterior sample with the highest likelihood
    hp = pd.read_csv(DATA_DIR / "lvk/default_bbh_hyperposterior.csv")
    row = hp.loc[hp["log_likelihood"].idxmax()]
    v = {k: float(np.clip(row[k], lo + 1e-3, hi - 1e-3)) for k, (lo, hi) in PRIORS.items()}
    lam = np.array([row["lam_0"], row["lam_1"], 1 - row["lam_0"] - row["lam_1"]])
    lam = np.clip(lam, 1e-3, None)
    v["lam"] = jnp.asarray(lam / lam.sum())
    v["u_mlow_2"] = float(np.clip((row["mlow_2"] - 3) / (row["mlow_1"] - 3), 0.01, 0.99))
    return v


def main():
    parser = argparse.ArgumentParser()

    # warm up is akin to our burn-in
    parser.add_argument("--warmup", type=int, default=300)

    # number of samples to draw from the posterior, 
    # aka the number of steps our NUTS sampler will take
    parser.add_argument("--samples", type=int, default=500)

    # maximum tree depth for the NUTS sampler
    parser.add_argument("--max-tree-depth", type=int, default=7)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    pe, inj = load_pe_data(), load_injection_data()
    kernel = NUTS(make_model(pe, inj), dense_mass=True, max_tree_depth=args.max_tree_depth,
                  target_accept_prob=0.9, init_strategy=init_to_value(values=init_values()))
    mcmc = MCMC(kernel, num_warmup=args.warmup, num_samples=args.samples, num_chains=1)

    t0 = time.time()
    mcmc.run(jax.random.PRNGKey(args.seed), extra_fields=("num_steps", "diverging"))
    elapsed = time.time() - t0
    mcmc.print_summary()

    # print some statistics about the sampling
    extra = mcmc.get_extra_fields()
    steps = np.asarray(extra["num_steps"])
    print(f"\n{elapsed / 60:.1f} min total; mean leapfrog steps per sample {steps.mean():.1f}; "
          f"divergences {int(np.asarray(extra['diverging']).sum())}")
    print(f"=> about {elapsed / (args.warmup + args.samples):.1f} s per sample")

    samples = {k: np.asarray(v) for k, v in mcmc.get_samples().items()}
    samples["lam_0"], samples["lam_1"] = samples["lam"][:, 0], samples["lam"][:, 1]
    out = DATA_DIR / f"nuts_default_{args.warmup}_{args.samples}.npz"
    np.savez(out, **samples, num_steps=steps)
    print("saved ->", out)


if __name__ == "__main__":
    main()