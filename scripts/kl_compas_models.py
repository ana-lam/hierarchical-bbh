"""
Compute KL divergence (https://en.wikipedia.org/wiki/Kullback%E2%80%93Leibler_divergence)

D_KL(P || Q) = sum_x P(x) log(P(x) / Q(x))
Q - the distribution we are approximating, our COMPAS model + the eps power law for higher masses
P - the true distribution, p(m1 | Lambda) from posterior samples

We get eps and alpha_f from fit_compas_models.py
"""

import argparse
import numpy as np
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from hierarchical_bbh.config import DATA_DIR
from hierarchical_bbh.population import log_mass_1
from hierarchical_bbh.compas_model import make_compas_mass_model, marginal_m1, M_LOW, M_HIGH

MODELS = ["sigma_RMS_265_RMP_R", "sigma_RMS_265_RMP_D",
          "alpha_2_0_beta_0_5", "alpha_10_0_beta_0_75"]

M1_GRID = np.geomspace(M_LOW, M_HIGH, 4000)

def normalize(p, x):
    """
    Normalize a distribution p(x) over x
    """
    return p / np.trapezoid(p, x)

def kl_divergence(p, q, x):
    """
    Compute KL divergence D_KL(P || Q) = sum_x P(x) log(P(x) / Q(x))

    Error if P(x) > 0 and Q(x) = 0, so we only compute the KL divergence where Q(x) > 0
    """
    ok = q > 0
    p_in = np.where(ok, p, 0.0)
    missed = 1.0 - np.trapezoid(p_in, x)
    p_in = p_in / np.trapezoid(p_in, x)
    mask = ok & (p_in > 0)
    integrand = np.zeros_like(p)
    integrand[mask] = p_in[mask] * np.log(p_in[mask] / q[mask])
    return np.trapezoid(integrand, x), missed

def default_model_curves(ndraws=500, seed=0):
    """
    Get our p(m1 | Lambda) posterior samples from the default BBH population model 
    on M1_GRID  for n_draws posterior samples
    """

    run = np.load(DATA_DIR / "nuts_default_500_1000_seed1.npz")
    keys = [k for k in run.files if run[k].ndim == 1 and 
            len(run[k]) == len(run['log_likelihood'])]
    
    # draw random samples from the posterior samples of the default model
    idx = np.random.default_rng(seed).choice(len(run['log_likelihood']), 
                                             size=ndraws, replace=False)

    # get p(m1 | Lambda) for each draw
    p_m1 = jax.jit(lambda p: jnp.exp(log_mass_1(jnp.asarray(M1_GRID), p)))
    
    # evaluate the model for each draw
    curves = np.array([p_m1({k: float(run[k][i]) for k in keys}) for i in idx])
    return np.array([normalize(c, M1_GRID) for c in curves])

def compas_curves(name, zdist="tng100", bw=1.0):
    """
    Get our COMPAS model p(m1) and the fitted mixture on the M1_GRID
    """

    _, info = make_compas_mass_model(name, zdist=zdist, bw_factor=bw)
    m_c, p_c = marginal_m1(info)
    
    # m_c, p_c are the COMPAS model evaluated on a coarse grid, we interpolate to M1_GRID
    q_kde = normalize(np.interp(M1_GRID, m_c, p_c, left=0., right=0.), M1_GRID)

    fit = np.load(DATA_DIR / f"compas_grid_{name}_{zdist}_bw{bw:.2f}_mmin20.npz")
    eps = float(fit["eps_best"])
    alpha_f = float(fit["alpha_f_best"])

    q_pl = normalize(np.where(M1_GRID >= 20.0, M1_GRID ** (-alpha_f), 0.0), M1_GRID)    
    q_mix = (1-eps) * q_kde + eps * q_pl

    return q_kde, q_mix, eps

def summarize(x):
    lo, med, hi = np.percentile(x, [5, 50, 95])
    return f"{med:.3f} (+{hi-med:.3f}, -{med-lo:.3f})"

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS,
                         help="COMPAS models to compute KL divergence for")
    parser.add_argument("--n-draws", type=int, default=500)
    parser.add_argument("--floor", type=float, default=1e-3,
                        help="COMPAS support = where q_kde > floor * max(q_kde)")
    args = parser.parse_args()

    P = default_model_curves(ndraws=args.n_draws)
    results = {}
    rows = []

    for name in args.models:
        q_kde, q_mix, eps = compas_curves(name)

        # kl against the mixture model
        # and p(m1) that falls where mixture is zero
        kl_mix, missed_mix = np.array([kl_divergence(p, q_mix, M1_GRID) for p in P]).T

        # kl against the COMPAS model, but only where q_kde > floor * max(q_kde)
        support = q_kde > args.floor * q_kde.max()

        # how much of the posterior samples are outside the support of the COMPAS model
        outside = np.array([np.trapezoid(np.where(support, 0.0, p), M1_GRID) for p in P])

        q_in = normalize(np.where(support, q_kde, 0.0) , M1_GRID)
        kl_kde, _ = np.array([kl_divergence(normalize(np.where(support, p, 0.0), M1_GRID), q_in, M1_GRID)
                      for p in P]).T
        results[name] = dict(kl_mix=kl_mix, kl_kde=kl_kde, outside=outside, eps=eps, missed_mix=missed_mix)
        rows.append((name, kl_mix, missed_mix, kl_kde, outside))

    header = (f"{'model':24s} {'KL(data||mixture)':>24s} {'P where mixture = 0':>24s} "
                f"{'KL(data||COMPAS), support':>27s} {'P outside support':>24s}")
    print("\n" + header)
    print("-" * len(header))
    for name, kl_mix, missed_mix, kl_kde, outside in rows:
        print(f"{name:24s} {summarize(kl_mix):>24s} {summarize(missed_mix):>24s} "
                f"{summarize(kl_kde):>27s} {summarize(outside):>24s}")

    np.savez(DATA_DIR / "kl_compas_mmin20.npz", m1_grid=M1_GRID,
             **{f"{n}_{k}": v for n, r in results.items() for k, v in r.items()})

if __name__ == "__main__":
    main()
        