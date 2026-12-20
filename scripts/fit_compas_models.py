"""
Rank each COMPAS models against the GWTC-5.0 data with a grid
of eps and alpha_f values

eos = fraction of BBHs given to the extended power-law
alpha_f = slope of the extended/high mass power-law

p(m1, q) = (1-eps) p_COMPAS(m1, q) + eps p_high_mass(m1, q | alpha_f)

Take redshift and spin parameters from the best sample from the default 
BBH population model inference run

For each model calculate the log evidence and best fit parameters, and save the grid of ln L values
Z = int_{eps} int_{alpha_f} L(eps, alpha_f) * prior(eps, alpha_f) deps dalpha_f

Compare models with Bayes factors: ln B = lnZ_A - ln Z_B
Do this by computing the integral first over a coarse grid, then a fine grid around the likelihood max
"""

import argparse
import time
import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

from hierarchical_bbh.config import DATA_DIR, PROJECT_ROOT, COMPAS_DIR
from hierarchical_bbh.data import load_pe_data, load_injection_data
from hierarchical_bbh.pop_likelihood import hierarchical_log_likelihood
from hierarchical_bbh.compas_model import make_compas_mass_model_with_high_mass, M_MIN_PL

MODELS = ["alpha_2_0_beta_0_5", "alpha_10_0_beta_0_75", 
          "sigma_RMS_265_RMP_D", "sigma_RMS_265_RMP_R"]

eps_prior = (0.0, 1.0)
alpha_f_prior = (-2.0, 6.0)

log_prior_density = -np.log((eps_prior[1] - eps_prior[0]) * (alpha_f_prior[1] - alpha_f_prior[0]))

redshift_spin_keys = ["lamb", "mu_chi", "sigma_chi", "xi_spin", "mu_spin", "sigma_spin"]

def default_best_fit():
    """
    Get best fit parameters for redshift + spin parameters from the
    default BBH population model inference run
    """

    file = DATA_DIR / "nuts_default_500_1000_seed1.npz"
    run = np.load(file)
    lnl = run['log_likelihood']
    best = {k: run[k][np.argmax(lnl)] for k in redshift_spin_keys}

    print(f"redshift/spin params fixed at the default model's best fit (ln L = {lnl.max():.1f}, "
          f"from {len(lnl)} samples):\n   " + ", ".join(f"{k} = {float(v):.3f}" for k, v in best.items()))

    return {k: float(v) for k, v in best.items()}, float(lnl.max())

def scan_grid(f, eps_vals, alpha_vals):
    """
    ln L and variance from a grid of eps and alpha_f values
    """ 
    lnl = np.full((len(eps_vals), len(alpha_vals)), -np.inf)
    var = np.full_like(lnl, np.inf)

    for i, e in enumerate(eps_vals):
        for j, a in enumerate(alpha_vals):
            out = f(e, a)
            lnl[i, j] = out["log_likelihood"]
            var[i, j] = out["variance"]

    lnl[~np.isfinite(lnl)] = -np.inf
    return lnl, var

def log_weights(x):
    """
    Log weights for a grid of eps and alpha_f values, use trapezoidal rule
    """
    # compute log weights for a grid of eps and alpha_f values
    weights = np.full(len(x), x[1]-x[0])
    # weight on edge of the grid in half
    weights[[0, -1]] *= 0.5
    return np.log(weights)

def fit_model(name, zdist, bw_factor, fixed, pe, inj, m_min, n_fine=41):
    """
    Fit a COMPAS model with a high mass tail to the PE data
    """

    log_p_pop, info = make_compas_mass_model_with_high_mass(name, zdist=zdist, bw_factor=bw_factor, m_min=m_min)

    # likelihood function for eps and alpha_f, with redshift and spin parameters fixed
    @jax.jit
    def f(eps, alpha_f):
        p = dict(fixed, eps=eps, alpha_f=alpha_f)
        return hierarchical_log_likelihood(p, log_p_pop, pe, inj)

    t0 = time.time()

    # grid over the prior ranges for eps and alpha_f
    eps_vals = np.linspace(0.01, 0.99, 25) # avoid 0 and 1 to avoid log(0) issues
    alpha_vals = np.linspace(alpha_f_prior[0], alpha_f_prior[1], 33)

    lnl_vals, _ = scan_grid(f, eps_vals, alpha_vals)
    # replace any non-finite values with -inf, so they don't contribute to the evidence integral
    lnl_vals = np.where(np.isfinite(lnl_vals), lnl_vals, -np.inf)

    # now finer grid around the maximum ln l
    good = lnl_vals > lnl_vals.max() - 20.0
    idx_e, idx_a = np.where(good)

    delta_e = eps_vals[1]-eps_vals[0] 
    delta_a = alpha_vals[1]-alpha_vals[0]

    e_lo = max(eps_vals[idx_e.min()] - delta_e, 1e-4)
    e_hi = min(eps_vals[idx_e.max()] + delta_e, 1 - 1e-4)

    a_lo = max(alpha_vals[idx_a.min()] - delta_a, alpha_f_prior[0])
    a_hi = min(alpha_vals[idx_a.max()] + delta_a, alpha_f_prior[1])

    eps_vals_fine = np.linspace(e_lo, e_hi, n_fine)
    alpha_vals_fine = np.linspace(a_lo, a_hi, n_fine)

    lnl_vals_fine, var_vals_fine = scan_grid(f, eps_vals_fine, alpha_vals_fine)
    lnl_vals_fine = np.where(np.isfinite(lnl_vals_fine), lnl_vals_fine, -np.inf)

    # evidence of the fine grid, with log prior density
    # ln Z = ln sum_ij w_i w_j L_ij + ln prior density
    log_weights_fine = log_weights(eps_vals_fine)[:, None] + log_weights(alpha_vals_fine)[None, :]
    log_evidence = float(logsumexp(lnl_vals_fine + log_weights_fine)) + log_prior_density

    # best fit and marginalized posterior for eps and alpha_f
    i, j = np.unravel_index(np.argmax(lnl_vals_fine), lnl_vals_fine.shape)
    posterior = np.exp(lnl_vals_fine - lnl_vals_fine.max() + log_weights_fine)
    posterior /= posterior.sum()

    def interval(x, p_marg):
        vals = np.cumsum(p_marg)
        return [float(np.interp(q, vals, x)) for q in [0.05, 0.5, 0.95]]

    results = dict(
        name=name,
        zdist=zdist,
        bw_factor=bw_factor,
        ln_evidence=log_evidence,
        lnl_max = float(lnl_vals_fine[i, j]),
        eps_best = float(eps_vals_fine[i]),
        alpha_f_best = float(alpha_vals_fine[j]),
        var_at_best = float(var_vals_fine[i, j]),
        eps_marg = interval(eps_vals_fine, posterior.sum(axis=1)),
        alpha_f_marg = interval(alpha_vals_fine, posterior.sum(axis=0)),
        n_eff = info["n_eff"],
        time = (time.time() - t0) / 60
    )

    if results["eps_marg"][2] > 0.98 * e_hi or results["alpha_f_marg"][0] < a_lo + 0.02 * (a_hi - a_lo):
        print(f"WARNING: best fit or 90% interval is at the edge of the grid, "
              f"consider increasing the grid range for eps and/or alpha_f")

    output = DATA_DIR / f"compas_grid_{name}_{zdist}_bw{bw_factor:.2f}_mmin{m_min:.0f}.npz"
    np.savez(output, eps_course = eps_vals, alpha_course = alpha_vals, 
              lnl_course = lnl_vals, eps = eps_vals_fine, alpha = alpha_vals_fine,
              lnl = lnl_vals_fine, variance = var_vals_fine, **{k: v for k, v in results.items() 
                                                                if k not in ("name", "zdist")})


    print(f"{name}: ln Z = {log_evidence:.1f}, max ln L = {results['lnl_max']:.1f} at eps = {results['eps_best']:.3f}, "
          f"alpha_f = {results['alpha_f_best']:.2f} (variance {results['var_at_best']:.2f}); {results['time']:.1f} min -> {output.name}")

    return results

def main():

    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=MODELS, help="COMPAS model name(s) to fit")
    parser.add_argument("--zdist", default="tng100", help="COMPAS model redshift distribution")
    parser.add_argument("--bw", type=float, default=1.0, help="COMPAS model KDE bandwidth factor")
    parser.add_argument("--m-min", type=float, default=M_MIN_PL, help="minimum mass for the high mass tail")
    
    args = parser.parse_args()

    pe, inj = load_pe_data(), load_injection_data()
    fixed, lnl_default = default_best_fit()

    results = [fit_model(model, args.zdist, args.bw, fixed, pe, inj, args.m_min) for model in args.models]

    best = max(r["ln_evidence"] for r in results)

    best_r = max(results, key=lambda r: r["ln_evidence"])
    print(f"\nBest model: {best_r['name']} ({best_r['zdist']}, bw x{best_r['bw_factor']:.2f})")
    print(f"\n{'model':>24} {'ln Z':>9} {'ln B vs best':>13} {'max ln L':>9} {'eps (90%)':>22} {'alpha_f (90%)':>22}")

    for r in sorted(results, key=lambda r: -r["ln_evidence"]):
        e, a = r["eps_marg"], r["alpha_f_marg"]
        print(f"{r['name']:>24} {r['ln_evidence']:9.1f} {r['ln_evidence'] - best:13.1f} {r['lnl_max']:9.1f} "
              f"{e[1]:6.3f} [{e[0]:.3f}, {e[2]:.3f}] {a[1]:6.2f} [{a[0]:5.2f}, {a[2]:5.2f}]")
        
    print(f"\ndefault model (for reference): max ln L = {lnl_default:.1f} with 20 free parameters")

if __name__ == "__main__":
    main()

